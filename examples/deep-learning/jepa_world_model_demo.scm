;; ============================================================================
;; examples/deep-learning/jepa_world_model_demo.scm — JEPA Hierarchy & Slow-SVReg Showcase
;; ============================================================================
;;
;; Visual showcase of LiTorch's principled JEPA class hierarchy (`packages/jepa`):
;;   1. Noisy Circle (`CTPJEPA`): learned 2D latent maps — No-Reg (collapses) vs
;;      Stop-Grad vs SVReg (smooth phase-ordered ring, arXiv:2611.35007 Fig. 3)
;;   2. Arm + Slow Object (`CTPJEPA` w/ `GatedResidualStatePredictor`): Content vs. Geometry
;;      comparison across No-Reg, SG, VICReg, SVReg, and Slow-SVReg
;;   3. Safety-Constrained `RolloutJEPA` Planning (`ForbiddenZoneConstraint` + `BoxConstraint`
;;      solved via Augmented Lagrangian `ConstrainedInfer`): compares unconstrained straight
;;      path vs constrained safe trajectory curving cleanly AROUND a forbidden obstacle!
;;   4. 2-Level `HierarchicalJEPA` (`State` periods 0.1 & 0.4, Slow-SVReg):
;;      closed-loop coarse-to-fine receding-horizon planning in a 2D arena!
;;
;; Usage:
;;   ./litorch examples/deep-learning/jepa_world_model_demo.scm              ; Interactive Qt 6 plots
;;   ./litorch examples/deep-learning/jepa_world_model_demo.scm --smoke-test ; Save /tmp/jepa_world_model_demo.png

(import "jepa" as 'jepa)
(import "plot" as 'plt)

(define *smoke-test?* (and (member "--smoke-test" *args*) #t))

(define (tensor->list1d t)
  (let* ((c ((tensor-to (t 'detach) 'cpu) 'reshape '(-1)))
         (n (c 'size 0)))
    (let lp ((i 0) (acc '()))
      (if (>= i n) (reverse acc)
          (lp (+ i 1) (cons ((c 'select 0 i) 'item) acc))))))

(define (r3 x) (/ (round (* x 1000.0)) 1000.0))

(println "=========================================================================")
(println "  LiTorch JEPA Class Hierarchy Showcase (State / JEPAbase / XP / CTP / H)")
(println "=========================================================================\n")

;; ==================== 1. Noisy Rotating Circle (CTPJEPA: No-Reg vs SG vs SVReg) ====================
(println "[1/4] Noisy Rotating Circle (CTPJEPA: No-Reg vs Stop-Grad vs SVReg)...")
(torch-manual-seed! 42)

(define U-circ (car (linalg-qr (tensor-randn '(16 2)))))

(define (make-circle-batch B T)
  (let* ((ph  ((tensor-rand (list B 1)) 'mul 6.283185))
         (ts  (((tensor-arange 0 T 1) 'to 'float32) 'unsqueeze 0))
         (ang (ph 'add (ts 'mul 0.28)))
         (s   (tensor-stack (list (ang 'cos) (ang 'sin)) 2))
         (o   ((s 'matmul (U-circ 'transpose 0 1)) 'add ((tensor-randn (list B T 16)) 'mul 0.30))))
    (list (jepa.State 'obs o 'period 0.1) s)))

(define (train-circle reg sg? steps)
  (let* ((enc  (jepa.MLPStateEncoder 16 2 'in-modality 'obs 'out-modality 's 'hidden-dim 24 'n-layers 1))
         (pred (jepa.MLPStatePredictor 2 2 'hidden-dim 24 'n-layers 1 'residual? #t))
         (ctp  (jepa.CTPJEPA enc pred (jepa.StateMSECost)
                             'regularizer reg 'reg-weight 5.0 'num-slices 128
                             'stop-grad-target? sg?))
         (opt  (optim-adam (ctp 'parameters) 0.02)))
    (for* (st 0 steps)
      (ctp 'train-step! opt (car (make-circle-batch 16 14)) 'grad-clip 2.0))
    ctp))

(define ctp-c-none  (train-circle 'none  #f 75))
(define ctp-c-sg    (train-circle 'none  #t 75))
(define ctp-c-svreg (train-circle 'svreg #f 75))

(define ts-loop (((tensor-arange 0 65 1) 'to 'float32) 'mul (/ 6.283185 64.0)))
(define s-loop  ((tensor-stack (list (ts-loop 'cos) (ts-loop 'sin)) 1) 'unsqueeze 0))
(define o-loop  (jepa.State 'obs (s-loop 'matmul (U-circ 'transpose 0 1)) 'period 0.1))

(define z-c-none  (((no-grad (ctp-c-none  'encode o-loop)) 'get 's) 'reshape '(65 2)))
(define z-c-sg    (((no-grad (ctp-c-sg    'encode o-loop)) 'get 's) 'reshape '(65 2)))
(define z-c-svreg (((no-grad (ctp-c-svreg 'encode o-loop)) 'get 's) 'reshape '(65 2)))

(println (format "  Circle: No-Reg std=~a | SG dist-rho=~a | SVReg dist-rho=~a (jag=~a)\n"
                 (r3 (dict-ref (jepa.collapse-diagnostics z-c-none) 'mean-std))
                 (r3 (jepa.distance-rank-correlation z-c-sg    (s-loop 'select 0 0) 'max-samples 65))
                 (r3 (jepa.distance-rank-correlation z-c-svreg (s-loop 'select 0 0) 'max-samples 65))
                 (r3 (jepa.trajectory-jaggedness z-c-svreg 'window 5))))

;; ==================== 2. Arm + Slow Resting Object Content–Geometry Benchmark ====================
(println "[2/4] Arm + Slow Object CTPJEPA Benchmark (No-Reg vs SG vs VICReg vs SVReg vs Slow-SVReg)...")
(torch-manual-seed! 101)

(define U-arm (car (linalg-qr (tensor-randn '(12 4)))))

(define (make-arm-obj-batch B T)
  (let* ((a    (((tensor-rand (list B T 2)) 'mul 2.0) 'sub 1.0))
         (arm0 ((tensor-randn (list B 1 2)) 'mul 0.8))
         (obj0 ((tensor-randn (list B 1 2)) 'mul 1.0))
         (da   ((a 'slice 1 0 (- T 1)) 'mul 0.25))
         (arm  (tensor-cat (list arm0 (arm0 'add (tensor-cumsum da 1))) 1))
         (obj  ((obj0 'expand (list B T 2)) 'add ((tensor-randn (list B T 2)) 'mul 0.015)))
         (st   (tensor-cat (list arm obj) 2))
         (obs  ((st 'matmul (U-arm 'transpose 0 1)) 'add ((tensor-randn (list B T 12)) 'mul 0.08))))
    (list (jepa.State 'obs obs) st (jepa.State 'u a))))

(define tr-eval (make-arm-obj-batch 16 12))
(define te-eval (make-arm-obj-batch 16 12))

(define (run-arm-method cfg-spec)
  (torch-manual-seed! 77)
  (let* ((name  (car cfg-spec))
         (reg   (cadr cfg-spec))
         (sg?   (caddr cfg-spec))
         (slow? (eq? name 'slow-svreg))
         (enc   (jepa.MLPStateEncoder 12 8 'in-modality 'obs 'out-modality 's 'hidden-dim 32 'n-layers 2))
         (pred  (if slow?
                    (jepa.GatedResidualStatePredictor 8 'action-dim 2 'backbone 'mlp 'gate-init 0.1 'hidden-dim 32 'n-layers 2)
                    (jepa.MLPStatePredictor 8 8 'action-dim 2 'hidden-dim 32 'n-layers 2 'residual? #t)))
         (ctp   (jepa.CTPJEPA enc pred (jepa.StateMSECost)
                              'max-rollout-steps 2 'regularizer reg
                              'reg-weight 5.0 'slow-weight 'auto 'slow-dim 2
                              'var-weight 2.0 'cov-weight 0.08
                              'stop-grad-target? sg?))
         (opt   (optim-adam (ctp 'parameters) 0.015)))
    (for* (step 0 110)
      (let ((b (make-arm-obj-batch 24 10)))
        (ctp 'train-step! opt (car b) 'action (caddr b) 'grad-clip 2.0)))
    (let* ((z-tr   (no-grad (ctp 'encode (car tr-eval))))
           (z-te   (no-grad (ctp 'encode (car te-eval))))
           (s-tr   (cadr tr-eval))
           (s-te   (cadr te-eval))
           (arm-r2 (max 0.0 (jepa.ridge-probe-r2 z-tr (s-tr 'slice 2 0 2) z-te (s-te 'slice 2 0 2))))
           (obj-r2 (max 0.0 (jepa.ridge-probe-r2 z-tr (s-tr 'slice 2 2 4) z-te (s-te 'slice 2 2 4))))
           (rho    (max 0.0 (jepa.distance-rank-correlation z-te s-te 'max-samples 160))))
      (println (format "  ~a: arm-R2=~a | obj-R2=~a | dist-rho=~a"
                       name (r3 arm-r2) (r3 obj-r2) (r3 rho)))
      (list name arm-r2 obj-r2 rho))))

(define arm-results
  (map run-arm-method
       '((none       none       #f)
         (sg         none       #t)
         (vicreg     vicreg     #f)
         (svreg      svreg      #f)
         (slow-svreg slow-svreg #f))))
(println "")

;; ==================== 3. Constrained RolloutJEPA Safety Guardrails (Obstacle Avoidance) ====================
(println "[3/4] RolloutJEPA Safety Guardrails (Augmented Lagrangian Obstacle Avoidance)...")

(define-class DemoPointMassPred (jepa.StatePredictor)
  (fields (action-dim 2) (state-modality 'pos) (action-modality 'u) (out-modality 'pos))
  (method (forward s u)
    (jepa.State 'pos ((s 'get 'pos) 'add ((u 'get 'u) 'mul 0.3)) 'period (field s 'period))))

(define obs-center '(0.75 0.0))
(define obs-rad    0.45)
(define rj-uncon   (jepa.RolloutJEPA (jepa.IdentityStateEncoder 'in-modality 'pos 'out-modality 'pos)
                                     (DemoPointMassPred)
                                     (jepa.StateMSECost 'time-weights 'final)))
(define rj-safe    (jepa.RolloutJEPA (jepa.IdentityStateEncoder 'in-modality 'pos 'out-modality 'pos)
                                     (DemoPointMassPred)
                                     (jepa.StateMSECost 'time-weights 'final)
                                     'constraints (jepa.CompositeConstraints
                                                    (jepa.ForbiddenZoneConstraint 'pos obs-center obs-rad)
                                                    (jepa.BoxConstraint 'u -1.0 1.0 'target 'action))))

(define x0-obs (jepa.State 'pos (tensor '(((0.0 0.0))) 'dtype 'float32)))
(define xg-obs (jepa.State 'pos (tensor '(((1.5 0.0))) 'dtype 'float32)))
(define u-seed (jepa.State 'u (tensor '(((0.5 0.3) (0.5 0.3) (0.5 0.0) (0.5 -0.3) (0.5 -0.3) (0.5 0.0))) 'dtype 'float32)))

(define plan-uncon (rj-uncon 'infer x0-obs xg-obs 6 'inferencer (jepa.LBFGSInfer 'steps 20) 'u-min -1.0 'u-max 1.0))
(define plan-safe  (rj-safe  'infer x0-obs xg-obs 6 'inferencer (jepa.AdamInfer 'steps 45 'lr 0.08)
                             'outer-steps 7 'rho 3.0 'rho-mult 2.5 'u-init u-seed))

(define tr-u-xy (((dict-ref plan-uncon 'predicted) 'get 'pos) 'reshape '(6 2)))
(define tr-s-xy (((dict-ref plan-safe  'predicted) 'get 'pos) 'reshape '(6 2)))
(define un-xs (cons 0.0 (tensor->list1d (tr-u-xy 'select 1 0))))
(define un-ys (cons 0.0 (tensor->list1d (tr-u-xy 'select 1 1))))
(define sf-xs (cons 0.0 (tensor->list1d (tr-s-xy 'select 1 0))))
(define sf-ys (cons 0.0 (tensor->list1d (tr-s-xy 'select 1 1))))

(println (format "  Safe RolloutJEPA: feasible?=~a | max-violation=~a\n"
                 (dict-ref plan-safe 'feasible?) (r3 (dict-ref plan-safe 'violation))))

;; ==================== 4. 2-Level Hierarchical JEPA Closed-Loop Planning ====================
(println "[4/4] 2-Level HierarchicalJEPA (State periods 0.1 & 0.4, Slow-SVReg) Planning...")
(torch-manual-seed! 42)

(define lv0 (jepa.CTPJEPA (jepa.MLPStateEncoder 2 8 'in-modality 'pos 'out-modality 's 'hidden-dim 24 'n-layers 2)
                          (jepa.GatedResidualStatePredictor 8 'action-dim 2 'backbone 'mlp 'gate-init 0.15 'hidden-dim 24 'n-layers 1)
                          (jepa.StateMSECost 'time-weights 'final)
                          'regularizer 'slow-svreg 'reg-weight 3.0 'slow-weight 'auto 'slow-dim 2))
(define lv1 (jepa.CTPJEPA (jepa.MLPStateEncoder 8 10 'in-modality 's 'out-modality 's 'hidden-dim 24 'n-layers 2)
                          (jepa.GatedResidualStatePredictor 10 'action-dim 2 'backbone 'mlp 'gate-init 0.15 'hidden-dim 24 'n-layers 1)
                          (jepa.StateMSECost 'time-weights 'final)
                          'regularizer 'slow-svreg 'reg-weight 3.0 'slow-weight 'auto 'slow-dim 2))
(define hjepa (jepa.HierarchicalJEPA (list lv0 lv1) '(1 4) 'pool-mode 'stride))
(define hopt  (optim-adam (hjepa 'parameters) 0.015))

(define (make-nav-batch B T)
  (let* ((ac   (((tensor-rand (list B (// T 4) 2)) 'mul 2.0) 'sub 1.0))
         (arep (((ac 'unsqueeze 2) 'expand (list B (// T 4) 4 2)) 'reshape (list B T 2)))
         (a    ((arep 'add ((tensor-randn (list B T 2)) 'mul 0.1)) 'clamp -1.0 1.0))
         (x0   ((tensor-randn (list B 1 2)) 'mul 0.8))
         (dx   ((a 'slice 1 0 (- T 1)) 'mul 0.2))
         (xs   (tensor-cat (list x0 (x0 'add (tensor-cumsum dx 1))) 1)))
    (list (jepa.State 'pos xs 'period 0.1) (jepa.State 'u a 'period 0.1))))

(for* (step 0 75)
  (let ((b (make-nav-batch 20 16)))
    (hjepa 'train-step! hopt (car b) 'action (cadr b) 'grad-clip 2.0)))

(define start-xy (list -1.2 -1.0))
(define goal-xy  (list  1.3  1.1))
(define traj-x   (list (car start-xy)))
(define traj-y   (list (cadr start-xy)))

(let loop ((st 0) (cx (car start-xy)) (cy (cadr start-xy)))
  (when (< st 18)
    (let* ((ctx (jepa.State 'pos (tensor (list (list (list cx cy) (list cx cy) (list cx cy) (list cx cy))) 'dtype 'float32) 'period 0.1))
           (gl  (jepa.State 'pos (tensor (list (list goal-xy)) 'dtype 'float32) 'period 0.1))
           (hp  (hjepa 'plan-hierarchical ctx gl 3 'fine-horizon 4 'inferencer (jepa.LBFGSInfer 'steps 20) 'u-min -1.0 'u-max 1.0))
           (fa  (((dict-ref hp 'fine-actions) 'get 'u) 'reshape '(4 2)))
           (ax  (((fa 'select 0 0) 'select 0 0) 'item))
           (ay  (((fa 'select 0 0) 'select 0 1) 'item))
           (nx  (+ cx (* 0.2 ax)))
           (ny  (+ cy (* 0.2 ay))))
      (set! traj-x (append traj-x (list nx)))
      (set! traj-y (append traj-y (list ny)))
      (loop (+ st 1) nx ny))))

;; ==================== 5. Render 2x2 Dark-Theme Scientific Figure ====================
(plt.use-style 'dark)
(define fa   (plt.subplots 2 2 'figsize '(13.2 8.8) 'dpi 100))
(define fig  (car fa))
(define axes (cadr fa))
(define r0   (car axes))
(define r1   (cadr axes))

;; Panel 1: Learned 2D Latent Maps on Noisy Circle
(let ((ax (list-ref r0 0)))
  (ax 'plot (tensor->list1d (z-c-svreg 'select 1 0)) (tensor->list1d (z-c-svreg 'select 1 1))
            'lw 2.6 'color "#4cc9f0" 'label "SVReg (smooth ring)")
  (ax 'plot (tensor->list1d (z-c-sg    'select 1 0)) (tensor->list1d (z-c-sg    'select 1 1))
            'lw 1.7 'color "#f77f00" 'label "Stop-Grad")
  (ax 'scatter (tensor->list1d (z-c-none 'select 1 0)) (tensor->list1d (z-c-none 'select 1 1))
               's 28 'color "#ef476f" 'label "No-Reg (collapsed)")
  (ax 'set-title! "1. CTPJEPA Noisy Circle — Learned 2D Latent Maps")
  (ax 'set-xlabel! "Latent dim 1")
  (ax 'set-ylabel! "Latent dim 2")
  (ax 'grid! #t)
  (ax 'legend 'loc 'upper-right))

;; Panel 2: Content vs Geometry across Methods
(let* ((ax      (list-ref r0 1))
       (xs      '(0.0 1.0 2.0 3.0 4.0))
       (arm-r2s (map cadr arm-results))
       (obj-r2s (map caddr arm-results))
       (rhos    (map cadddr arm-results)))
  (ax 'plot xs arm-r2s 'lw 2.4 'marker "o" 'color "#4cc9f0" 'label "Arm Content (R^2)")
  (ax 'plot xs obj-r2s 'lw 2.4 'marker "s" 'color "#06d6a0" 'label "Slow Object Content (R^2)")
  (ax 'plot xs rhos    'lw 2.4 'marker "^" 'color "#ffd166" 'label "State Geometry (Spearman rho)")
  (ax 'set-title! "2. Content vs. Geometry (0:NoReg 1:SG 2:VIC 3:SV 4:SlowSV)")
  (ax 'set-xlabel! "Method (0=No-Reg, 1=SG, 2=VICReg, 3=SVReg, 4=Slow-SVReg)")
  (ax 'set-ylabel! "Score (higher is better)")
  (ax 'set-ylim! -0.05 1.08)
  (ax 'grid! #t)
  (ax 'legend 'loc 'lower-right))

;; Panel 3: RolloutJEPA Safety Guardrails (Obstacle Avoidance via Augmented Lagrangian)
(let* ((ax (list-ref r1 0))
       (th (let lp ((i 0) (acc '()))
             (if (> i 48) (reverse acc) (lp (+ i 1) (cons (* i (/ 6.283185 48.0)) acc)))))
       (ox (map (lambda (a) (+ (car obs-center) (* obs-rad (cos a)))) th))
       (oy (map (lambda (a) (+ (cadr obs-center) (* obs-rad (sin a)))) th)))
  (ax 'plot ox oy 'lw 2.2 'color "#ef476f" 'label "Forbidden Safety Zone (r=0.45)")
  (ax 'plot un-xs un-ys 'lw 2.0 'color "#f77f00" 'label "Unconstrained RolloutJEPA (collides)")
  (ax 'plot sf-xs sf-ys 'lw 2.8 'marker "o" 'color "#06d6a0" 'label "Constrained RolloutJEPA (ALM safe)")
  (ax 'scatter '(0.0 1.5) '(0.0 0.0) 's 70 'color "#ffd166" 'label "Start (0,0) -> Goal (1.5,0)")
  (ax 'set-title! "3. RolloutJEPA Safety Guardrails (Augmented Lagrangian)")
  (ax 'set-xlabel! "Position X")
  (ax 'set-ylabel! "Position Y")
  (ax 'set-ylim! -0.65 0.85)
  (ax 'grid! #t)
  (ax 'legend 'loc 'upper-left))

;; Panel 4: 2-Level Hierarchical JEPA Closed-Loop Planning
(let ((ax (list-ref r1 1)))
  (ax 'plot traj-x traj-y 'lw 2.6 'color "#06d6a0" 'label "H-JEPA Closed-Loop Trajectory")
  (ax 'scatter (list (car start-xy)) (list (cadr start-xy)) 's 80 'color "#4cc9f0" 'label "Start (-1.2, -1.0)")
  (ax 'scatter (list (car goal-xy))  (list (cadr goal-xy))  's 90 'color "#ffd166" 'label "Goal (+1.3, +1.1)")
  (ax 'set-title! "4. 2-Level HierarchicalJEPA (Slow-SVReg + L-BFGS)")
  (ax 'set-xlabel! "Arena X")
  (ax 'set-ylabel! "Arena Y")
  (ax 'grid! #t)
  (ax 'legend 'loc 'upper-left))

(fig 'suptitle! "LiTorch Principled JEPA Hierarchy (`packages/jepa`): State, Guardrails, Slow-SVReg & H-JEPA")

(if *smoke-test?*
    (begin
      (fig 'savefig "/tmp/jepa_world_model_demo.png")
      (println "[jepa_world_model_demo] Saved /tmp/jepa_world_model_demo.png"))
    (fig 'show 'controls? #t 'block? #t))
