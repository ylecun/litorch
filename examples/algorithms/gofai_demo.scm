;; examples/algorithms/gofai_demo.scm — Good Old-Fashioned AI (GOFAI) Showcase
;;
;; Demonstrates all 6 engines in `lib/gofai.scm`:
;;   1. Prolog-style Backward Chaining + Proof Tree Explanation
;;   2. Forward-Chaining MYCIN Medical Expert System with Certainty Factors
;;   3. Neuro-Symbolic Differentiable Soft-Logic (Autograd through Horn Rules!)
;;   4. Constraint Satisfaction (AC-3 + MRV) — Australia Map Coloring & 8-Queens
;;   5. Classical STRIPS A* Planning — Blocks World Sussman Anomaly
;;   6. Minsky Frame-Based Semantic Network with `if-needed` Demons
;;
;; Run:
;;   ./litorch examples/algorithms/gofai_demo.scm

(import "gofai")
(import "nnlib")

(println "================================================================")
(println "  LiTorch GOFAI Inference Engine Showcase (`lib/gofai.scm`)")
(println "================================================================\n")

;; ---- 1. Prolog Backward Chaining & Proof Explanation ----
(println "--- 1. Prolog Backward Chaining + Derivation Proof Tree ---")
(define kb (KnowledgeBase))
(for-each (lambda (f) (kb 'fact! f))
  '((parent ada charles) (parent charles alan) (parent alan grace)
    (parent charles marvin) (language lisp) (language prolog)
    (created john lisp) (created alain prolog)))
(kb 'rule! '(ancestor ?x ?y) '(parent ?x ?y) 'name "direct-parent")
(kb 'rule! '(ancestor ?x ?z) '(parent ?x ?y) '(ancestor ?y ?z) 'name "transitive-ancestor")

(println "Ancestors of grace:" (kb 'query '(ancestor ?who grace)))
(println "Proof of (ancestor ada grace):")
(println " " (car (kb 'explain '(ancestor ada grace))))

;; ---- 2. MYCIN Forward-Chaining Expert System ----
(println "\n--- 2. MYCIN-Style Forward-Chaining Expert System ---")
(define expert (KnowledgeBase))
(expert 'fact! '(has-feathers opus) 0.98)
(expert 'fact! '(swims opus) 0.95)
(expert 'fact! '(black-and-white opus) 0.90)
(expert 'rule! '(is-bird ?x) '(has-feathers ?x) 'name "feathers->bird" 'cf 0.99)
(expert 'rule! '(is-penguin ?x) '(is-bird ?x) '(swims ?x) '(black-and-white ?x) 'name "penguin-id" 'cf 0.92)
(expert 'forward-chain! 't-norm 'product)
(println "P(is-penguin opus) =" (expert 'fact-cf '(is-penguin opus)))
(println "Why:" (expert 'why '(is-penguin opus)))

;; ---- 3. Neuro-Symbolic Differentiable Logic ----
(println "\n--- 3. Neuro-Symbolic Differentiable Soft-Logic (PyTorch + Horn Rules) ---")
(torch-manual-seed! 7)
(define encoder (Linear 4 2))
(define opt (optim-adam (encoder 'parameters) 0.15))
(define feat (tensor '((1.0 0.5 -0.8 1.2))))

(for* (step 0 25)
  (optim-zero-grad! opt)
  (let* ((probs (nn-sigmoid (encoder feat)))
         (p1 ((probs 'select 0 0) 'select 0 0))
         (p2 ((probs 'select 0 0) 'select 0 1))
         (ns (KnowledgeBase)))
    (ns 'fact! '(premise-a obj) p1)
    (ns 'fact! '(premise-b obj) p2)
    (ns 'rule! '(target-class ?o) '(premise-a ?o) '(premise-b ?o) 'cf 0.98)
    (ns 'forward-chain! 't-norm 'product)
    (let* ((p-tgt (ns 'fact-cf '(target-class obj)))
           (loss  (** (- 0.95 p-tgt) 2.0)))
      (when (or (= step 0) (= step 24))
        (println (format "  Step ~a: P(target-class)=~a  loss=~a"
                         step
                         (/ (round (* (p-tgt 'item) 1000.0)) 1000.0)
                         (/ (round (* (loss 'item) 10000.0)) 10000.0))))
      (loss 'backward!)
      (optim-step! opt))))

;; ---- 4. CSP Solver: 8-Queens ----
(println "\n--- 4. Constraint Satisfaction (AC-3 + MRV): 8-Queens ---")
(define q8 (CSPSolver))
(define qvars '(q0 q1 q2 q3 q4 q5 q6 q7))
(for-each (lambda (v) (q8 'add-var! v '(0 1 2 3 4 5 6 7))) qvars)
(for* (i 0 8)
  (for* (j (+ i 1) 8)
    (let ((d (- j i)))
      (q8 'add-constraint! (list (list-ref qvars i) (list-ref qvars j))
          (lambda (r1 r2) (and (not (= r1 r2)) (not (= (abs (- r1 r2)) d))))))))
(define sol (q8 'solve-one))
(for* (r 0 8)
  (let ((row-str ""))
    (for* (c 0 8)
      (setq row-str (string-append row-str
                      (if (= (dict-ref sol (list-ref qvars c)) r) " Q" " ."))))
    (println " " row-str)))

;; ---- 5. STRIPS A* Planner: Sussman Anomaly ----
(println "\n--- 5. Classical STRIPS A* Planner: Blocks World (Sussman Anomaly) ---")
(define bw (STRIPSPlanner))
(bw 'add-action! 'pick-up '(?x)
    '((ontable ?x) (clear ?x) (handempty)) '((holding ?x)) '((ontable ?x) (clear ?x) (handempty)))
(bw 'add-action! 'put-down '(?x)
    '((holding ?x)) '((ontable ?x) (clear ?x) (handempty)) '((holding ?x)))
(bw 'add-action! 'stack '(?x ?y)
    '((holding ?x) (clear ?y)) '((on ?x ?y) (clear ?x) (handempty)) '((holding ?x) (clear ?y)) 'neq '((?x ?y)))
(bw 'add-action! 'unstack '(?x ?y)
    '((on ?x ?y) (clear ?x) (handempty)) '((holding ?x) (clear ?y)) '((on ?x ?y) (clear ?x) (handempty)) 'neq '((?x ?y)))

(define plan-res
  (bw 'plan '((on c a) (ontable a) (ontable b) (clear c) (clear b) (handempty))
            '((on a b) (on b c))
            'strategy 'astar))
(println (format "Optimal plan (~a steps, ~a A* expansions):"
                 (dict-ref plan-res 'length) (dict-ref plan-res 'expansions)))
(let loop ((i 1) (ps (dict-ref plan-res 'plan)))
  (when (pair? ps)
    (println (format "  ~a. ~a" i (car ps)))
    (loop (+ i 1) (cdr ps))))

;; ---- 6. Minsky Frame-Based Semantic Network ----
(println "\n--- 6. Minsky Frame-Based Semantic Network ---")
(define fkb (FrameKB))
(fkb 'define-frame! 'vehicle '() 'power-source 'engine 'wheels 4)
(fkb 'define-frame! 'bicycle '(vehicle) 'power-source 'human 'wheels 2)
(fkb 'define-frame! 'e-bike '(bicycle) 'power-source 'battery+human)
(println "e-bike is-a vehicle? " (fkb 'is-a? 'e-bike 'vehicle)
         "| wheels =" (fkb 'slot-get 'e-bike 'wheels)
         "| power =" (fkb 'slot-get 'e-bike 'power-source))
