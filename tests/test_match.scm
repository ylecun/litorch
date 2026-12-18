;; Automated test suite for lib/match.scm (Algebraic Pattern Matching)

(import "match")

(define *p* 0)
(define *f* 0)
(define (chk name c)
  (if c (setq *p* (+ *p* 1))
        (begin (setq *f* (+ *f* 1)) (println "  FAIL:" name))))

(println "=== Running test_match.scm ===")

;; 1. Literals, wildcards, quoted symbols
(chk "literal int"    (= (match 42 (0 'zero) (42 100) (_ -1)) 100))
(chk "literal string" (eq? (match "hi" ("bye" 'no) ("hi" 'yes)) 'yes))
(chk "literal bool"   (eq? (match #f (#t 't) (#f 'f)) 'f))
(chk "quoted sym"     (= (match 'add ('sub 1) ('add 2) (_ 3)) 2))
(chk "wildcard"       (= (match 'other ('a 1) (_ 99)) 99))

;; 2. Lists & dotted pairs (AST destructuring!)
(define (eval-mini expr)
  (match expr
    ((? number? n) n)
    (('+ a b) (+ (eval-mini a) (eval-mini b)))
    (('* a b) (* (eval-mini a) (eval-mini b)))
    (('neg a) (- (eval-mini a)))
    (('sum . xs) (apply + (map eval-mini xs)))))

(chk "AST +/*"    (= (eval-mini '(+ 3 (* 4 5))) 23))
(chk "AST neg"    (= (eval-mini '(neg 7)) -7))
(chk "AST dotted" (= (eval-mini '(sum 1 2 3 4)) 10))

;; 3. Predicates, guards (when), and/or/not
(define classify
  (match-lambda
    ((? number? n) (when (< n 0)) 'neg)
    ((? number? n) (when (= n 0)) 'zero)
    ((? number? n) (when (> n 0)) 'pos)
    ((or 'yes 'ok "true") 'affirmative)
    ((and pair-val (a b)) (list 'pair pair-val (+ a b)))
    ((not (? string?)) 'non-string)
    (_ 'string)))

(chk "guard neg"   (eq? (classify -5) 'neg))
(chk "guard zero"  (eq? (classify 0) 'zero))
(chk "guard pos"   (eq? (classify 9) 'pos))
(chk "or pattern"  (and (eq? (classify 'ok) 'affirmative) (eq? (classify "true") 'affirmative)))
(chk "and as-pat"  (equal? (classify '(3 4)) '(pair (3 4) 7)))
(chk "not pattern" (eq? (classify 'foo) 'non-string))
(chk "fallthrough" (eq? (classify "hello") 'string))

;; 4. Vectors & Dicts
(chk "vector match" (= (match '#(10 20 30) (#(a b c) (+ a b c))) 60))
(let ((d (make-dict)))
  (dict-set! d 'lr 0.01)
  (dict-set! d 'epochs 50)
  (chk "dict match"
       (= (match d
            ((dict ('lr lr) ('epochs ep)) (* lr ep))
            (_ -1))
          0.5)))

;; 5. OOP Class / Instance destructuring
(define-class Pt ()
  (fields x y)
  (constructor (a b) (setq x a y b)))

(chk "OOP obj match"
     (= (match (Pt 3 4)
          ((obj Pt (x px) (y py)) (+ (* px px) (* py py)))
          (_ -1))
        25))

;; 6. PyTorch Tensor shape & dtype destructuring
(define img (tensor-zeros '(2 3 32 32)))
(chk "tensor 4D NCHW shape match"
     (equal? (match img
               ((tensor (B 3 H W)) (list B H W))
               (_ 'no))
             '(2 32 32)))
(chk "tensor shape+dtype match"
     (eq? (match (tensor '(1 2 3))
            ((tensor (3) 'int64) 'int64-vec3)
            (_ 'other))
          'int64-vec3))

;; 7. match-let destructuring
(chk "match-let"
     (= (match-let (((a b) '(10 20))
                    ((tensor (R C)) (tensor-zeros '(4 5))))
          (+ a b R C))
        39))

(println (format "test_match.scm: ~a passed, ~a failed" *p* *f*))
(when (> *f* 0) (error "test_match.scm failed"))
