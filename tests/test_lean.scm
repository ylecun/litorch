;; tests/test_lean.scm — Automated Test Suite for Lean 4 Bridge & Proof World Model

(import "proof_world_model")

(println "=== Running test_lean.scm ===")

;; ---- 1. Persistent Lean 4 Server & Kernel-Verified Proofs ----
(define L (LeanServer))
(define ver (L 'ping))
(assert (and (string? ver) (> (string-length ver) 2)) "Lean ping returns version")
(println "  [PASS] Connected to Lean" ver)

(define s0 (L 'start "∀ a b : Nat, a + b = b + a"))
(assert (and (s0 'valid?) (not (s0 'solved?)) (= (s0 'num-goals) 1)) "start goal state")

;; Anti-sorry kernel verification
(define s-sorry (s0 'step "sorry"))
(assert (not (s-sorry 'valid?)) "sorry must be rejected by kernel check")

;; Multi-step proof + O(1) branching from the same state_id
(define s1 (s0 'step "intro a b"))
(assert (and (s1 'valid?) (not (s1 'solved?))) "intro a b valid")
(define s-bad (s1 'step "rfl"))
(assert (not (s-bad 'valid?)) "rfl fails on a+b = b+a")
(define s2a (s1 'step "exact Nat.add_comm a b"))
(define s2b (s1 'step "omega"))
(assert (and (s2a 'valid?) (s2a 'solved?)) "branch 1 solved via Nat.add_comm")
(assert (and (s2b 'valid?) (s2b 'solved?)) "branch 2 solved from same s1 via omega")
(assert (equal? (s2a 'tactic-history) '("intro a b" "exact Nat.add_comm a b")) "tactic history")
(println "  [PASS] Interactive tactics, branching/backtracking, and anti-sorry kernel check")

;; ---- 2. JSONL Proof-Transition Serialization ----
(define line1 (lean-transition->jsonl "comm" 0 s0 "intro a b" s1))
(define line2 (lean-transition->jsonl "comm" 1 s1 "omega" s2b))
(write-file "/tmp/test_lean_transitions.jsonl" (string-append line1 "\n" line2 "\n"))
(define py-ok
  (shell-exec
    "python3 -c 'import json; rows=[json.loads(l) for l in open(\"/tmp/test_lean_transitions.jsonl\")]; assert len(rows)==2 and rows[0][\"valid\"] and rows[1][\"solved\"] and rows[1][\"state_t1\"]==\"QED\"'"))
(assert (= (car py-ok) 0) (format "JSONL validation failed: ~a" py-ok))
(println "  [PASS] CWM-compatible JSONL proof transition serialization")

;; ---- 3. JEPA ProofWorldModel Training & Guided Search ----
(torch-manual-seed! 7)
(define tacs '("intro a b" "intro p q hp hq" "constructor" "assumption" "rfl" "omega" "simp"))
(define trans '())

(for-each
  (lambda (g)
    (lean-best-first-search L g tacs
      (lambda (st t) (- 0.0 (st 'depth)))
      'max-expansions 20 'max-depth 3
      'on-transition
      (lambda (a tac b)
        (let ((d (make-dict)))
          (dict-set! d 'state-t (a 'goal-text))
          (dict-set! d 'tactic tac)
          (dict-set! d 'state-t1 (if (b 'valid?) (b 'goal-text) (a 'goal-text)))
          (dict-set! d 'valid? (b 'valid?))
          (dict-set! d 'solved? (b 'solved?))
          (dict-set! d 'num-goals-t1 (b 'num-goals))
          (setq trans (cons d trans)))))
    (L 'clear!))
  '("∀ a : Nat, a + 0 = a"
    "∀ a b : Nat, a + b = b + a"
    "∀ a b : Nat, a ≤ a + b"
    "∀ xs : List Nat, xs ++ [] = xs"))

(define pwm (ProofWorldModel 32 28 8 0.95))
(define ls (pwm 'train-transitions! (reverse trans) 'epochs 45 'lr 0.012))
(assert (< (cadr ls) (* 0.45 (car ls)))
        (format "ProofWorldModel loss should drop sharply: ~a -> ~a" (car ls) (cadr ls)))

;; Solve an UNSEEN theorem guided by the trained ProofWorldModel
(define r-unseen
  (lean-best-first-search L "∀ a b : Nat, a + b + 2 = b + a + 2" tacs
    (lambda (st tac) (pwm 'score-action (st 'goal-text) tac))
    'max-expansions 15 'max-depth 4))
(assert (dict-ref r-unseen 'solved?) "ProofWorldModel solved unseen Lean 4 theorem")
(assert (<= (dict-ref r-unseen 'expansions) 3)
        (format "expected <= 3 expansions with ProofWorldModel, got ~a" (dict-ref r-unseen 'expansions)))
(println (format "  [PASS] ProofWorldModel training (loss ~a -> ~a) & unseen theorem solved in ~a expansion(s)!"
                 (/ (round (* (car ls) 1000.0)) 1000.0)
                 (/ (round (* (cadr ls) 1000.0)) 1000.0)
                 (dict-ref r-unseen 'expansions)))

(L 'close!)
(println "=== test_lean.scm PASSED ===")
