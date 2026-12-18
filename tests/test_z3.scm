;; Automated test suite for lib/z3.scm (Microsoft Z3 SMT Solver Bridge via dynamic C FFI)

(import "z3")

(define *p* 0)
(define *f* 0)
(define (chk name c)
  (if c (setq *p* (+ *p* 1))
        (begin (setq *f* (+ *f* 1)) (println "  FAIL:" name))))

(println "=== Running test_z3.scm ===")
(println "  Z3 version:" (z3-version))
(chk "z3-version non-empty" (> (string-length (z3-version)) 0))

;; 1. Linear integer arithmetic + incremental push/pop
(define s (Z3Solver))
(s.int 'x)
(s.int 'y)
(s.assert! '(= (+ (* 2 x) y) 10))
(s.assert! '(> x 2))
(s.assert! '(> y 0))
(chk "LIA problem is SAT" (eq? (s.check) 'sat))
(define m (s.model))
(chk "LIA model satisfies 2x + y = 10" (= (+ (* 2 (dict-ref m 'x)) (dict-ref m 'y)) 10))
(chk "LIA model satisfies x > 2 and y > 0" (and (> (dict-ref m 'x) 2) (> (dict-ref m 'y) 0)))

;; Incremental scope: assert contradiction, check UNSAT, pop, back to SAT!
(s.push!)
(s.assert! '(> x 10))
(chk "contradiction under push! is UNSAT" (eq? (s.check) 'unsat))
(s.pop!)
(chk "after pop! returns to SAT" (eq? (s.check) 'sat))
(s.close!)

;; 2. Real arithmetic solver (`z3-solve`)
(define rm (z3-solve '((= (+ x y) 7.5) (= (- x y) 2.5)) '((x Real) (y Real))))
(chk "Real solve x=5.0, y=2.5"
     (and (dict? rm)
          (< (abs (- (dict-ref rm 'x) 5.0)) 1e-9)
          (< (abs (- (dict-ref rm 'y) 2.5)) 1e-9)))

;; 3. Formal theorem proving (`z3-prove`)
;; De Morgan's Law: (not (and p q)) <=> (or (not p) (not q))
(chk "Z3 proved De Morgan's law (QED)"
     (eq? (z3-prove '(= (not (and p q)) (or (not p) (not q)))
                    '((p Bool) (q Bool)))
          #t))

;; Algebraic inequality: x^2 + y^2 >= 2xy for all Reals
(chk "Z3 proved x^2 + y^2 >= 2xy for all Reals (QED)"
     (eq? (z3-prove '(>= (+ (* x x) (* y y)) (* 2 x y))
                    '((x Real) (y Real)))
          #t))

;; False conjecture returns a real counterexample dict!
(define cex (z3-prove '(> (* x x) x) '((x Int))))
(chk "Z3 disproved x^2 > x with valid counterexample"
     (and (dict? cex) (<= (* (dict-ref cex 'x) (dict-ref cex 'x)) (dict-ref cex 'x))))

;; 4. 4-Queens via Z3 SMT
(define qm (z3-solve
             '((and (>= q0 0) (< q0 4)) (and (>= q1 0) (< q1 4))
               (and (>= q2 0) (< q2 4)) (and (>= q3 0) (< q3 4))
               (distinct q0 q1 q2 q3)
               (distinct (+ q0 0) (+ q1 1) (+ q2 2) (+ q3 3))
               (distinct (- q0 0) (- q1 1) (- q2 2) (- q3 3)))
             '((q0 Int) (q1 Int) (q2 Int) (q3 Int))))
(chk "Z3 solved 4-Queens" (dict? qm))

(println (format "test_z3.scm: ~a passed, ~a failed" *p* *f*))
(when (> *f* 0) (error "test_z3.scm failed"))
