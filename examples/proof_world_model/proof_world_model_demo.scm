;; examples/proof_world_model/proof_world_model_demo.scm — Lean 4 Proof World Model (JEPA) Demo
;;
;; End-to-end pipeline demonstrating:
;;   1. Live persistent Lean 4.37.0 kernel interaction (`lib/lean.scm`)
;;   2. Collecting kernel-verified `(state_t, tactic, state_{t+1}, valid, solved)` transitions
;;      across arithmetic, propositional logic, Nat algebra, & list theorems -> JSONL dataset
;;   3. Training a JEPA-style Action-Conditioned `ProofWorldModel` (`lib/proof_world_model.scm`)
;;      with EMA target encoder, VICReg anti-collapse regularizer, and energy/validity/QED heads
;;   4. Evaluating **latent-space planning** on UNSEEN held-out Lean 4 theorems, comparing
;;      Lean kernel expansions WITH vs. WITHOUT the trained Proof World Model!
;;
;; Run:
;;   ./litorch examples/proof_world_model/proof_world_model_demo.scm

(import "proof_world_model")

(println "=====================================================================")
(println "  LiTorch + Lean 4 Action-Conditioned Proof World Model (JEPA) Demo")
(println "=====================================================================\n")

(torch-manual-seed! 42)
(define L (LeanServer))
(println "Connected to persistent Lean" (L 'ping) "kernel server!")

;; Shared tactic action space (atomic tactics for single- & multi-step Lean 4 proofs)
(define *tactics*
  '("intro a"
    "intro a b"
    "intro a b c"
    "intro p q hp hq"
    "intro p q hp"
    "intro h"
    "constructor"
    "left"
    "right"
    "assumption"
    "rfl"
    "omega"
    "simp"
    "exact trivial"))

;; Training theorem corpus (arithmetic, inequalities, propositional logic, lists)
(define *train-theorems*
  '((cons "t_rfl1"    "∀ a : Nat, a + 0 = a")
    (cons "t_comm1"   "∀ a b : Nat, a + b = b + a")
    (cons "t_assoc1"  "∀ a b c : Nat, (a + b) + c = a + (b + c)")
    (cons "t_ineq1"   "∀ a b : Nat, a ≤ a + b")
    (cons "t_ineq2"   "∀ a : Nat, a < a + 1")
    (cons "t_imp1"    "∀ p : Prop, p → p")
    (cons "t_and1"    "∀ p q : Prop, p → q → p ∧ q")
    (cons "t_or_l"    "∀ p q : Prop, p → p ∨ q")
    (cons "t_or_r"    "∀ p q : Prop, q → p ∨ q")
    (cons "t_true"    "True")
    (cons "t_list1"   "∀ xs : List Nat, xs ++ [] = xs")
    (cons "t_list2"   "∀ xs ys : List Nat, (xs ++ ys).length = xs.length + ys.length")))

;; Multi-step expert trajectories (replayed & kernel-verified directly in Lean 4!)
(define *expert-proofs*
  '(("exp_and1" "∀ p q : Prop, p → q → p ∧ q" ("intro p q hp hq" "constructor" "assumption" "assumption"))
    ("exp_and2" "∀ a b : Prop, a → b → b ∧ a" ("intro p q hp hq" "constructor" "assumption" "assumption"))
    ("exp_or_l" "∀ p q : Prop, p → p ∨ q"     ("intro p q hp" "left" "assumption"))
    ("exp_or_r" "∀ p q : Prop, q → p ∨ q"     ("intro p q hp" "right" "assumption"))))

;; Held-out UNSEEN test theorems (never seen during Proof World Model training!)
(define *test-theorems*
  '((cons "test_add_cancel" "∀ a b : Nat, a + b + 1 = b + a + 1")
    (cons "test_le_trans"   "∀ a b c : Nat, a + b ≤ a + b + c")
    (cons "test_and_comm"   "∀ p q : Prop, q → p → p ∧ q")
    (cons "test_or_sym"     "∀ x y : Prop, x → x ∨ y")
    (cons "test_list_nil"   "∀ xs : List Nat, ([] ++ xs).length = xs.length")))

;; ---- 1. Collect Kernel-Verified Proof Transitions from Lean 4 ----
(println "\n--- 1. Exploring Training Theorems in Lean 4 Kernel -> JSONL Dataset ---")
(define *transitions* '())
(define *jsonl-lines* '())
(define *step-idx* 0)

(for-each
  (lambda (pair-expr)
    (let* ((name (cadr pair-expr))
           (goal (caddr pair-expr))
           ;; Explore with an unguided baseline scorer during collection to gather both positive & negative transitions!
           (res  (lean-best-first-search L goal *tactics*
                   (lambda (st tac) (- 0.0 (st 'depth)))
                   'max-expansions 40 'max-depth 4
                   'on-transition
                   (lambda (s0 tac s1)
                     (let ((d (make-dict)))
                       (dict-set! d 'state-t (s0 'goal-text))
                       (dict-set! d 'tactic tac)
                       (dict-set! d 'state-t1 (if (s1 'valid?) (s1 'goal-text) (s0 'goal-text)))
                       (dict-set! d 'valid? (s1 'valid?))
                       (dict-set! d 'solved? (s1 'solved?))
                       (dict-set! d 'num-goals-t1 (s1 'num-goals))
                       (setq *transitions* (cons d *transitions*)
                             *jsonl-lines* (cons (lean-transition->jsonl name *step-idx* s0 tac s1) *jsonl-lines*)
                             *step-idx* (+ *step-idx* 1)))))))
      (L 'clear!)
      (println (format "  ~a : solved=~a (expansions=~a) proof=~a"
                       name (dict-ref res 'solved?) (dict-ref res 'expansions) (dict-ref res 'proof)))))
  *train-theorems*)

;; Replay multi-step expert proofs through Lean 4 kernel to enrich multi-step dynamics
(for-each
  (lambda (ep)
    (let* ((name (list-ref ep 0))
           (goal (list-ref ep 1))
           (tacs (list-ref ep 2))
           (cur  (L 'start goal)))
      (for-each
        (lambda (tac)
          (let ((nxt (cur 'step tac)))
            (let ((d (make-dict)))
              (dict-set! d 'state-t (cur 'goal-text))
              (dict-set! d 'tactic tac)
              (dict-set! d 'state-t1 (if (nxt 'valid?) (nxt 'goal-text) (cur 'goal-text)))
              (dict-set! d 'valid? (nxt 'valid?))
              (dict-set! d 'solved? (nxt 'solved?))
              (dict-set! d 'num-goals-t1 (nxt 'num-goals))
              (setq *transitions* (cons d *transitions*)
                    *jsonl-lines* (cons (lean-transition->jsonl name *step-idx* cur tac nxt) *jsonl-lines*)
                    *step-idx* (+ *step-idx* 1)))
            (setq cur nxt)))
        tacs)
      (L 'clear!)))
  *expert-proofs*)

(setq *transitions* (reverse *transitions*)
      *jsonl-lines* (reverse *jsonl-lines*))
(define *dataset-path* "/tmp/lean_proof_world_model.jsonl")
(write-file *dataset-path* (string-append (string-join *jsonl-lines* "\n") "\n"))

(define n-valid  (length (filter (lambda (tr) (dict-ref tr 'valid?)) *transitions*)))
(define n-solved (length (filter (lambda (tr) (dict-ref tr 'solved?)) *transitions*)))
(println (format "\nCollected ~a Lean 4 kernel transitions (~a valid, ~a QED) -> ~a"
                 (length *transitions*) n-valid n-solved *dataset-path*))

;; ---- 2. Train the JEPA Proof World Model ----
(println "\n--- 2. Training JEPA Action-Conditioned ProofWorldModel ---")
(define pwm (ProofWorldModel 48 36 10 0.95))
(define t0 (time-ms))
(define losses (pwm 'train-transitions! *transitions* 'epochs 90 'lr 0.01))
(define t1 (time-ms))
(println (format "Trained ProofWorldModel (~a params) in ~a ms | Loss: ~a -> ~a"
                 (pwm 'num-parameters)
                 (inexact->exact (round (- t1 t0)))
                 (/ (round (* (car losses) 1000.0)) 1000.0)
                 (/ (round (* (cadr losses) 1000.0)) 1000.0)))

;; ---- 3. Evaluate Latent-Space Planning on UNSEEN Held-Out Lean 4 Theorems ----
(println "\n--- 3. Evaluating on UNSEEN Held-Out Lean 4 Theorems (Unguided vs. Proof World Model) ---")
(define total-base-exp 0)
(define total-pwm-exp  0)
(define pwm-solved-cnt 0)

(for-each
  (lambda (pair-expr)
    (let* ((name (cadr pair-expr))
           (goal (caddr pair-expr))
           ;; Baseline unguided BFS-like scorer
           (r-base (lean-best-first-search L goal *tactics*
                     (lambda (st tac) (- 0.0 (st 'depth)))
                     'max-expansions 60 'max-depth 6))
           (_      (L 'clear!))
           ;; Proof World Model latent-planning scorer!
           (r-pwm  (lean-best-first-search L goal *tactics*
                     (lambda (st tac)
                       (- (pwm 'score-action (st 'goal-text) tac)
                          (* 0.15 (st 'depth))))
                     'max-expansions 60 'max-depth 6)))
      (L 'clear!)
      (setq total-base-exp (+ total-base-exp (dict-ref r-base 'expansions))
            total-pwm-exp  (+ total-pwm-exp  (dict-ref r-pwm  'expansions)))
      (when (dict-ref r-pwm 'solved?) (setq pwm-solved-cnt (+ pwm-solved-cnt 1)))
      (println (format "  ~a :" name))
      (println (format "    Unguided    : solved=~a | expansions=~a | proof=~a"
                       (dict-ref r-base 'solved?) (dict-ref r-base 'expansions) (dict-ref r-base 'proof)))
      (println (format "    Proof WM    : solved=~a | expansions=~a | proof=~a"
                       (dict-ref r-pwm 'solved?) (dict-ref r-pwm 'expansions) (dict-ref r-pwm 'proof)))))
  *test-theorems*)

(println (format "\nHeld-Out Summary: Proof World Model solved ~a/~a unseen theorems | Total Lean kernel expansions: ~a (unguided) -> ~a (Proof WM)!"
                 pwm-solved-cnt (length *test-theorems*) total-base-exp total-pwm-exp))
(L 'close!)
