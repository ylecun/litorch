;; ============================================================================
;; packages/sat/cdcl.scm — Industrial-Style CDCL SAT Solver
;; ============================================================================
;;
;; Features:
;;   - 2-Watched Literals with zero-allocation in-place watch list compaction
;;   - 1-UIP Conflict-Driven Clause Learning (CDCL) + local clause minimization
;;   - VSIDS variable activity heuristic with O(log n) binary max-heap
;;   - Phase saving (reuses last polarity on backtrack)
;;   - Luby restart schedule (preserves learned clauses, activities & phases)
;;   - Incremental solving: assumptions, UNSAT core extraction, push! / pop!
;;   - Model enumeration (all-models) & counting (count-models)
;;
;; Convention:
;;   - Variables are positive integers 1..N.
;;   - Positive literal for var v is +v; negative literal is -v.
;;   - Clauses are lists (or vectors) of non-zero integers.

;; ==================== Internal Utilities ====================

(define *sat-rng-state* 135792468)

(define (sat-seed! s)
  "Seed the SAT package PRNG for reproducible restarts, random k-SAT, and WalkSAT."
  (setq *sat-rng-state* (max 1 (modulo (inexact->exact (abs (round s))) 2147483647)))
  *sat-rng-state*)

(define (%sat-rand)
  (setq *sat-rng-state* (modulo (* *sat-rng-state* 48271) 2147483647))
  (/ (* 1.0 *sat-rng-state*) 2147483647.0))

(define (%sat-randint n)
  (if (<= n 1) 0 (min (- n 1) (inexact->exact (floor (* (%sat-rand) n))))))

(define (%sat-parse-kw opts)
  (let ((d (make-dict)))
    (let lp ((xs opts))
      (when (and (pair? xs) (pair? (cdr xs)))
        (dict-set! d (car xs) (cadr xs))
        (lp (cddr xs))))
    d))

;; Literal -> watch array index: +v -> 2*v, -v -> 2*v + 1
(define (%sat-lit-idx lit)
  (if (> lit 0) (* 2 lit) (+ (* 2 (- lit)) 1)))

;; Dynamic growable array: #(buf len)
(define (%dvec-make cap)
  (vector (make-vector (max 4 cap) 0) 0))

(define (%dvec-len dv) (vector-ref dv 1))
(define (%dvec-set-len! dv n) (vector-set! dv 1 n))
(define (%dvec-ref dv i) (vector-ref (vector-ref dv 0) i))
(define (%dvec-set! dv i val) (vector-set! (vector-ref dv 0) i val))

(define (%dvec-push! dv val)
  (let* ((buf (vector-ref dv 0))
         (len (vector-ref dv 1))
         (cap (vector-length buf)))
    (when (>= len cap)
      (let* ((ncap (* 2 cap))
             (nbuf (make-vector ncap 0)))
        (for* (i 0 len) (vector-set! nbuf i (vector-ref buf i)))
        (vector-set! dv 0 nbuf)
        (setq buf nbuf)))
    (vector-set! buf len val)
    (vector-set! dv 1 (+ len 1))
    len))

;; Resize a flat vector preserving existing entries and filling new slots with `fill`.
(define (%sat-grow-vec v new-len fill)
  (let ((old-len (vector-length v)))
    (if (<= new-len old-len)
        v
        (let ((nv (make-vector new-len fill)))
          (for* (i 0 old-len) (vector-set! nv i (vector-ref v i)))
          nv))))

;; Luby restart sequence: luby(1)=1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8, ...
(define (%sat-luby i)
  (let lp ((size 1) (seq 0))
    (if (< size (+ i 1))
        (lp (+ (* 2 size) 1) (+ seq 1))
        (let lp2 ((sz size) (s seq) (idx i))
          (if (= (- sz 1) idx)
              (let p ((k s) (acc 1)) (if (<= k 0) acc (p (- k 1) (* acc 2))))
              (let ((half (quotient (- sz 1) 2)))
                (if (>= idx half)
                    (lp2 half (- s 1) (- idx half))
                    (lp2 half (- s 1) idx))))))))

;; ==================== CDCLSolver Class ====================

(define-class CDCLSolver ()
  "Industrial-style Conflict-Driven Clause Learning (CDCL) SAT Solver.
Supports 2-watched literals, 1-UIP clause learning with local minimization,
VSIDS binary max-heap, phase saving, Luby restarts, incremental solving
with assumptions, UNSAT core extraction, and scoped `push!` / `pop!`.

Usage:
  (define s (CDCLSolver))
  (s 'add-clause! '(1 2))
  (s 'add-clause! '(-1 2))
  (s 'add-clause! '(-2))
  (s 'solve)                ; => #f (UNSAT) or #dict(1 -> #t, ...)"
  (fields
    (ok? #t)                  ; #f if root-level contradiction detected
    (num-vars 0)              ; highest variable ID allocated (1..num-vars)
    (cap 0)                   ; allocated variable capacity
    (assign #f)               ; vector[cap+1]: 0=unassigned, 1=true, -1=false
    (level #f)                ; vector[cap+1]: decision level
    (reason #f)               ; vector[cap+1]: propagating clause id (-1 if decision/root)
    (activity #f)             ; vector[cap+1]: VSIDS activity score (float)
    (saved-phase #f)          ; vector[cap+1]: last polarity (1 or -1)
    (seen #f)                 ; vector[cap+1]: conflict analysis mark (#t/#f)
    (watches #f)              ; vector[2*(cap+1)]: each slot is a %dvec of clause IDs
    (clauses #f)              ; %dvec of clause vectors
    (num-orig-clauses 0)      ; count of non-learned clauses
    (trail #f)                ; vector[cap+2]: assigned signed literals
    (trail-len 0)
    (trail-lim #f)            ; vector[cap+2]: start index of each decision level
    (dl 0)                    ; current decision level
    (qhead 0)                 ; propagation queue head into trail
    ;; VSIDS Binary Max-Heap over variables 1..num-vars
    (heap #f)                 ; vector[cap+1]: heap[0..heap-len-1] holds var IDs
    (heap-pos #f)             ; vector[cap+1]: var -> index in heap (-1 if absent)
    (heap-len 0)
    (var-inc 1.0)
    (var-decay 0.95)
    ;; Incremental push!/pop! scope selector literals
    (scope-selectors '())
    ;; Last UNSAT core (list of assumption literals)
    (last-core '())
    ;; Search statistics
    (stat-conflicts 0)
    (stat-decisions 0)
    (stat-propagations 0)
    (stat-restarts 0)
    (stat-learned 0))

  (constructor args
    (let ((init-cap (if (and (pair? args) (integer? (car args))) (max 16 (car args)) 32)))
      (setq ok? #t
            num-vars 0
            cap 0
            clauses (%dvec-make 64)
            num-orig-clauses 0
            trail-len 0
            dl 0
            qhead 0
            heap-len 0
            var-inc 1.0
            var-decay 0.95
            scope-selectors '()
            last-core '()
            stat-conflicts 0
            stat-decisions 0
            stat-propagations 0
            stat-restarts 0
            stat-learned 0)
      (self '%ensure-cap! init-cap)))

  ;; ---- Capacity & Variable Management ----

  (method (%ensure-cap! needed)
    (when (> needed cap)
      (let* ((old-cap cap)
             (new-cap (max needed (if (= cap 0) 32 (* 2 cap))))
             (n1 (+ new-cap 1))
             (wlen (* 2 n1)))
        (if (= old-cap 0)
            (begin
              (setq assign      (make-vector n1 0)
                    level       (make-vector n1 0)
                    reason      (make-vector n1 -1)
                    activity    (make-vector n1 0.0)
                    saved-phase (make-vector n1 -1)
                    seen        (make-vector n1 #f)
                    trail       (make-vector (+ new-cap 4) 0)
                    trail-lim   (make-vector (+ new-cap 4) 0)
                    heap        (make-vector n1 0)
                    heap-pos    (make-vector n1 -1)
                    watches     (make-vector wlen #f))
              (for* (i 0 wlen) (vector-set! watches i (%dvec-make 4))))
            (begin
              (setq assign      (%sat-grow-vec assign n1 0)
                    level       (%sat-grow-vec level n1 0)
                    reason      (%sat-grow-vec reason n1 -1)
                    activity    (%sat-grow-vec activity n1 0.0)
                    saved-phase (%sat-grow-vec saved-phase n1 -1)
                    seen        (%sat-grow-vec seen n1 #f)
                    trail       (%sat-grow-vec trail (+ new-cap 4) 0)
                    trail-lim   (%sat-grow-vec trail-lim (+ new-cap 4) 0)
                    heap        (%sat-grow-vec heap n1 0)
                    heap-pos    (%sat-grow-vec heap-pos n1 -1))
              (let ((old-wlen (vector-length watches))
                    (nw       (make-vector wlen #f)))
                (for* (i 0 old-wlen) (vector-set! nw i (vector-ref watches i)))
                (for* (i old-wlen wlen) (vector-set! nw i (%dvec-make 4)))
                (setq watches nw))))
        (setq cap new-cap))))

  (method (%ensure-var! v)
    (when (> v num-vars)
      (self '%ensure-cap! v)
      (let ((old num-vars))
        (setq num-vars v)
        (for* (u (+ old 1) (+ v 1))
          (self '%heap-insert! u)))))

  (method (new-var!)
    "Allocate and return a fresh variable integer ID."
    (let ((v (+ num-vars 1)))
      (self '%ensure-var! v)
      v))

  (method (reserve-vars! n)
    "Ensure variables `1..n` are allocated before any auxiliary `new-var!` calls."
    (when (> n 0) (self '%ensure-var! n))
    num-vars)

  (method (num-vars) num-vars)
  (method (num-clauses) (%dvec-len clauses))
  (method (unsat-core) last-core)

  (method (export-clauses)
    "Return all current clauses (plus root-level unit assignments) as a list of integer-literal lists."
    (self '%cancel-until! 0)
    (if (not ok?)
        '(())
        (let ((out '()))
          (for* (i 0 trail-len)
            (setq out (cons (list (vector-ref trail i)) out)))
          (let ((ncl (%dvec-len clauses)))
            (for* (i 0 ncl)
              (setq out (cons (vector->list (%dvec-ref clauses i)) out))))
          (reverse out))))

  (method (stats)
    (make-dict
      'vars num-vars
      'clauses num-orig-clauses
      'total-clauses (%dvec-len clauses)
      'learned-clauses stat-learned
      'conflicts stat-conflicts
      'decisions stat-decisions
      'propagations stat-propagations
      'restarts stat-restarts))

  ;; ---- Literal Value Helper ----

  (method (%lit-val lit)
    (let ((a (vector-ref assign (abs lit))))
      (if (> lit 0) a (- a))))

  ;; ---- VSIDS Binary Max-Heap ----

  (method (%heap-sift-up! idx)
    (let* ((v (vector-ref heap idx))
           (av (vector-ref activity v)))
      (let lp ((i idx))
        (if (= i 0)
            (begin
              (vector-set! heap 0 v)
              (vector-set! heap-pos v 0))
            (let* ((p (quotient (- i 1) 2))
                   (pv (vector-ref heap p)))
              (if (> av (vector-ref activity pv))
                  (begin
                    (vector-set! heap i pv)
                    (vector-set! heap-pos pv i)
                    (lp p))
                  (begin
                    (vector-set! heap i v)
                    (vector-set! heap-pos v i))))))))

  (method (%heap-sift-down! idx)
    (let* ((v (vector-ref heap idx))
           (av (vector-ref activity v))
           (n heap-len))
      (let lp ((i idx))
        (let ((left (+ (* 2 i) 1)))
          (if (>= left n)
              (begin
                (vector-set! heap i v)
                (vector-set! heap-pos v i))
              (let* ((right (+ left 1))
                     (best (if (and (< right n)
                                    (> (vector-ref activity (vector-ref heap right))
                                       (vector-ref activity (vector-ref heap left))))
                               right left))
                     (bv (vector-ref heap best)))
                (if (> (vector-ref activity bv) av)
                    (begin
                      (vector-set! heap i bv)
                      (vector-set! heap-pos bv i)
                      (lp best))
                    (begin
                      (vector-set! heap i v)
                      (vector-set! heap-pos v i)))))))))

  (method (%heap-insert! v)
    (when (= (vector-ref heap-pos v) -1)
      (let ((i heap-len))
        (vector-set! heap i v)
        (vector-set! heap-pos v i)
        (setq heap-len (+ heap-len 1))
        (self '%heap-sift-up! i))))

  (method (%heap-pop!)
    (let ((top (vector-ref heap 0)))
      (setq heap-len (- heap-len 1))
      (vector-set! heap-pos top -1)
      (when (> heap-len 0)
        (let ((last (vector-ref heap heap-len)))
          (vector-set! heap 0 last)
          (vector-set! heap-pos last 0)
          (self '%heap-sift-down! 0)))
      top))

  (method (%bump-var! v)
    (let ((na (+ (vector-ref activity v) var-inc)))
      (vector-set! activity v na)
      (when (> na 1e100)
        (for* (u 1 (+ num-vars 1))
          (vector-set! activity u (* (vector-ref activity u) 1e-100)))
        (setq var-inc (* var-inc 1e-100)))
      (let ((pos (vector-ref heap-pos v)))
        (when (>= pos 0)
          (self '%heap-sift-up! pos)))))

  (method (%decay-vars!)
    (setq var-inc (/ var-inc var-decay)))

  ;; ---- Trail & Backtracking ----

  (method (%enqueue! lit rsn)
    (let* ((v (abs lit))
           (val (if (> lit 0) 1 -1)))
      (vector-set! assign v val)
      (vector-set! level v dl)
      (vector-set! reason v rsn)
      (vector-set! saved-phase v val)
      (vector-set! trail trail-len lit)
      (setq trail-len (+ trail-len 1))))

  (method (%new-decision-level!)
    (vector-set! trail-lim dl trail-len)
    (setq dl (+ dl 1)))

  (method (%cancel-until! target-dl)
    (when (> dl target-dl)
      (let ((lim (vector-ref trail-lim target-dl)))
        (let lp ((i (- trail-len 1)))
          (when (>= i lim)
            (let* ((lit (vector-ref trail i))
                   (v (abs lit)))
              (vector-set! assign v 0)
              (vector-set! reason v -1)
              (self '%heap-insert! v))
            (lp (- i 1))))
        (setq trail-len lim
              qhead lim
              dl target-dl))))

  ;; ---- 2-Watched Literal Unit Propagation ----

  (method (%attach-clause! cid)
    (let ((c (%dvec-ref clauses cid)))
      (%dvec-push! (vector-ref watches (%sat-lit-idx (vector-ref c 0))) cid)
      (%dvec-push! (vector-ref watches (%sat-lit-idx (vector-ref c 1))) cid)))

  (method (%propagate!)
    (let ((confl -1))
      (while (and (= confl -1) (< qhead trail-len))
        (let* ((p (vector-ref trail qhead))
               (false-lit (- p))
               (ws (vector-ref watches (%sat-lit-idx false-lit)))
               (wlen (%dvec-len ws))
               (wbuf (vector-ref ws 0))
               (i 0)
               (j 0))
          (setq qhead (+ qhead 1)
                stat-propagations (+ stat-propagations 1))
          (while (< i wlen)
            (let* ((cid (vector-ref wbuf i))
                   (c (%dvec-ref clauses cid))
                   (clen (vector-length c)))
              (setq i (+ i 1))
              ;; Ensure c[1] is false-lit
              (when (= (vector-ref c 0) false-lit)
                (vector-set! c 0 (vector-ref c 1))
                (vector-set! c 1 false-lit))
              (let* ((first (vector-ref c 0))
                     (vfirst (self '%lit-val first)))
                (if (= vfirst 1)
                    ;; Already satisfied by c[0]: keep watch
                    (begin
                      (vector-set! wbuf j cid)
                      (setq j (+ j 1)))
                    ;; Search c[2..clen-1] for non-false replacement watch
                    (let ((found #f))
                      (let lp ((k 2))
                        (when (and (not found) (< k clen))
                          (let ((lk (vector-ref c k)))
                            (if (not (= (self '%lit-val lk) -1))
                                (begin
                                  (vector-set! c 1 lk)
                                  (vector-set! c k false-lit)
                                  (%dvec-push! (vector-ref watches (%sat-lit-idx lk)) cid)
                                  (setq found #t))
                                (lp (+ k 1))))))
                      (unless found
                        ;; Keep watch on false-lit
                        (vector-set! wbuf j cid)
                        (setq j (+ j 1))
                        (if (= vfirst -1)
                            ;; CONFLICT! Copy remaining watches and break
                            (begin
                              (setq confl cid
                                    qhead trail-len)
                              (while (< i wlen)
                                (vector-set! wbuf j (vector-ref wbuf i))
                                (setq i (+ i 1) j (+ j 1))))
                            ;; UNIT PROPAGATION!
                            (self '%enqueue! first cid))))))))
          (%dvec-set-len! ws j)))
      confl))

  ;; ---- 1-UIP Conflict Analysis + Local Clause Minimization ----

  (method (%analyze! confl-cid)
    (let ((learnt-tail '())
          (to-clear '())
          (pathC 0)
          (p 0)
          (idx (- trail-len 1))
          (cur confl-cid))
      ;; Resolution loop until pathC == 0 (i.e. 1-UIP reached)
      (let outer ()
        (let* ((c (%dvec-ref clauses cur))
               (clen (vector-length c))
               (start (if (= p 0) 0 1)))
          (for* (j start clen)
            (let* ((q (vector-ref c j))
                   (qv (abs q))
                   (ql (vector-ref level qv)))
              (when (and (not (vector-ref seen qv)) (> ql 0))
                (vector-set! seen qv #t)
                (setq to-clear (cons qv to-clear))
                (self '%bump-var! qv)
                (if (>= ql dl)
                    (setq pathC (+ pathC 1))
                    (setq learnt-tail (cons q learnt-tail))))))
          ;; Find next seen literal on trail
          (while (not (vector-ref seen (abs (vector-ref trail idx))))
            (setq idx (- idx 1)))
          (setq p (vector-ref trail idx)
                cur (vector-ref reason (abs p))
                pathC (- pathC 1)
                idx (- idx 1))
          (vector-set! seen (abs p) #f)
          (when (> pathC 0) (outer))))
      ;; Local self-subsuming clause minimization
      (let ((kept '()))
        (for-each
          (lambda (q)
            (let* ((qv (abs q))
                   (rc (vector-ref reason qv)))
              (if (= rc -1)
                  (setq kept (cons q kept))
                  (let* ((c (%dvec-ref clauses rc))
                         (clen (vector-length c))
                         (redundant #t))
                    (let lp ((k 1))
                      (when (and redundant (< k clen))
                        (let ((lv (abs (vector-ref c k))))
                          (when (and (> (vector-ref level lv) 0)
                                     (not (vector-ref seen lv)))
                            (setq redundant #f)))
                        (lp (+ k 1))))
                    (unless redundant
                      (setq kept (cons q kept)))))))
          learnt-tail)
        ;; Clear seen marks
        (for-each (lambda (v) (vector-set! seen v #f)) to-clear)
        ;; Assemble learned clause vector: [(- p), kept...]
        (let* ((klen (length kept))
               (lvec (make-vector (+ 1 klen) 0)))
          (vector-set! lvec 0 (- p))
          (let lp ((xs kept) (i 1))
            (when (pair? xs)
              (vector-set! lvec i (car xs))
              (lp (cdr xs) (+ i 1))))
          ;; Find backtrack level & place highest-level literal at lvec[1]
          (let ((btlevel 0))
            (when (> klen 0)
              (let ((max-i 1)
                    (max-l (vector-ref level (abs (vector-ref lvec 1)))))
                (for* (i 2 (+ 1 klen))
                  (let ((li (vector-ref level (abs (vector-ref lvec i)))))
                    (when (> li max-l)
                      (setq max-l li max-i i))))
                (when (> max-i 1)
                  (let ((tmp (vector-ref lvec 1)))
                    (vector-set! lvec 1 (vector-ref lvec max-i))
                    (vector-set! lvec max-i tmp)))
                (setq btlevel max-l)))
            (cons lvec btlevel))))))

  ;; ---- UNSAT Core Extraction for Failed Assumption `p` ----

  (method (%analyze-final! p)
    (let ((core (list p))
          (to-clear '())
          (pv (abs p)))
      (when (> (vector-ref level pv) 0)
        (vector-set! seen pv #t)
        (setq to-clear (cons pv to-clear))
        (let ((lim0 (vector-ref trail-lim 0)))
          (let lp ((i (- trail-len 1)))
            (when (>= i lim0)
              (let* ((lit (vector-ref trail i))
                     (v (abs lit)))
                (when (vector-ref seen v)
                  (let ((rc (vector-ref reason v)))
                    (if (= rc -1)
                        ;; Decision literal (an earlier assumption!) -> part of UNSAT core
                        (setq core (cons lit core))
                        ;; Propagated literal -> mark antecedents
                        (let* ((c (%dvec-ref clauses rc))
                               (clen (vector-length c)))
                          (for* (j 1 clen)
                            (let ((qv (abs (vector-ref c j))))
                              (when (and (> (vector-ref level qv) 0)
                                         (not (vector-ref seen qv)))
                                (vector-set! seen qv #t)
                                (setq to-clear (cons qv to-clear))))))))
                  (vector-set! seen v #f)))
              (lp (- i 1)))))
        (for-each (lambda (v) (vector-set! seen v #f)) to-clear))
      ;; Filter out internal push!/pop! scope selectors
      (if (null? scope-selectors)
          core
          (filter (lambda (l) (not (memq l scope-selectors))) core))))

  ;; ---- Incremental Clause Addition & Scoped push!/pop! ----

  (method (push!)
    "Start a new incremental assertion scope (clauses added after `push!` are retracted by `pop!`)."
    (let ((sel (self 'new-var!)))
      (setq scope-selectors (cons sel scope-selectors))
      sel))

  (method (pop!)
    "Retract all clauses added since the matching `push!`."
    (when (null? scope-selectors)
      (error "CDCLSolver.pop!: no active push! scope"))
    (let ((sel (car scope-selectors)))
      (setq scope-selectors (cdr scope-selectors))
      ;; Backtrack to root and permanently disable `sel` by asserting (- sel)
      (self '%cancel-until! 0)
      (self '%add-clause-raw! (list (- sel)) #f)
      sel))

  (method (%add-clause-raw! lits is-orig?)
    (self '%cancel-until! 0)
    (if (not ok?)
        #f
        (let ((cleaned '())
              (taut #f)
              (lset (make-dict)))
          ;; Ensure vars exist, deduplicate, detect tautology & level-0 simplification
          (let lp ((xs (if (vector? lits) (vector->list lits) lits)))
            (when (and (not taut) (pair? xs))
              (let* ((l (car xs))
                     (v (abs l)))
                (when (= l 0) (error "CDCLSolver.add-clause!: literal 0 is invalid"))
                (self '%ensure-var! v)
                (let ((lv (self '%lit-val l)))
                  (cond
                    ((= lv 1) (setq taut #t))        ; already satisfied at level 0
                    ((= lv -1) #f)                   ; false at level 0 -> drop
                    (else
                     (let ((kpos (format "~a" l))
                           (kneg (format "~a" (- l))))
                       (cond
                         ((dict-has? lset kneg) (setq taut #t))
                         ((not (dict-has? lset kpos))
                          (dict-set! lset kpos #t)
                          (setq cleaned (cons l cleaned))))))))
                (lp (cdr xs)))))
          (cond
            (taut #t)
            ((null? cleaned)
             (setq ok? #f)
             #f)
            ((null? (cdr cleaned))
             (let ((u (car cleaned)))
               (when is-orig? (setq num-orig-clauses (+ num-orig-clauses 1)))
               (self '%enqueue! u -1)
               (let ((confl (self '%propagate!)))
                 (when (>= confl 0) (setq ok? #f))
                 ok?)))
            (else
             (let* ((cvec (list->vector (reverse cleaned)))
                    (cid (%dvec-push! clauses cvec)))
               (when is-orig? (setq num-orig-clauses (+ num-orig-clauses 1)))
               (self '%attach-clause! cid)
               #t))))))

  (method (add-clause! lits)
    "Add a clause (list or vector of non-zero integer literals) to the solver."
    (let ((raw (if (vector? lits) (vector->list lits) lits)))
      (if (null? scope-selectors)
          (self '%add-clause-raw! raw #t)
          (self '%add-clause-raw! (cons (- (car scope-selectors)) raw) #t))))

  (method (add-clauses! cls-list)
    "Add a list of clauses."
    (for-each (lambda (c) (self 'add-clause! c)) cls-list)
    self)

  ;; ---- Decision Heuristic (VSIDS + Phase Saving) ----

  (method (%pick-branch-lit)
    (let lp ()
      (if (= heap-len 0)
          0
          (let ((v (self '%heap-pop!)))
            (if (= (vector-ref assign v) 0)
                (let ((ph (vector-ref saved-phase v)))
                  (if (= ph 1) v (- v)))
                (lp))))))

  ;; ---- Main CDCL Search ----

  (method (%extract-model)
    (let ((m (make-dict)))
      (for* (v 1 (+ num-vars 1))
        (dict-set! m (format "~a" v) (= (vector-ref assign v) 1)))
      m))

  (method (model-vector)
    "Return 1-indexed vector of booleans (#t/#f) for variables 1..num-vars after a SAT `solve`."
    (let ((mv (make-vector (+ num-vars 1) #f)))
      (for* (v 1 (+ num-vars 1))
        (vector-set! mv v (= (vector-ref assign v) 1)))
      mv))

  (method (model-value v)
    "Return boolean value (#t/#f) of variable `v` in the current model."
    (= (vector-ref assign v) 1))

  (method (solve . opts)
    "Solve the CNF formula using CDCL.
Optional keywords:
  'assumptions   '(l1 l2 ...)   ; temporary unit assumptions (enables UNSAT core)
  'max-conflicts N              ; conflict budget (default #f = unlimited; returns 'unknown if hit)
  'restart-base  N              ; Luby restart base conflicts (default 64)
  'return-vector? #t/#f         ; if #t return 1-indexed bool vector instead of dict
Returns:
  - model (dict \"1\"->#t ... or vector) if SAT
  - #f if UNSAT
  - 'unknown if conflict budget exceeded"
    (let* ((cfg           (%sat-parse-kw opts))
           (user-assumps  (dict-ref cfg 'assumptions '()))
           (max-conflicts (dict-ref cfg 'max-conflicts #f))
           (restart-base  (dict-ref cfg 'restart-base 64))
           (ret-vec?      (dict-ref cfg 'return-vector? #f))
           ;; Active scope selectors are always prepended to assumptions
           (all-assumps   (append (reverse scope-selectors) user-assumps))
           (assump-vec    (list->vector all-assumps))
           (n-assumps     (vector-length assump-vec)))
      ;; Ensure any variable mentioned only in assumptions is registered
      (for* (i 0 n-assumps)
        (self '%ensure-var! (abs (vector-ref assump-vec i))))
      (setq last-core '())
      (self '%cancel-until! 0)
      (if (not ok?)
          #f
          (let ((result 'running)
                (luby-idx 1)
                (conf-since-restart 0)
                (restart-limit restart-base)
                (start-conflicts stat-conflicts))
            (while (eq? result 'running)
              (let ((confl (self '%propagate!)))
                (if (>= confl 0)
                    ;; ---- CONFLICT ----
                    (begin
                      (setq stat-conflicts (+ stat-conflicts 1)
                            conf-since-restart (+ conf-since-restart 1))
                      (if (= dl 0)
                          (begin
                            (setq ok? #f result #f))
                          (let* ((res     (self '%analyze! confl))
                                 (lvec    (car res))
                                 (btlevel (cdr res)))
                            (self '%cancel-until! btlevel)
                            (if (= (vector-length lvec) 1)
                                (self '%enqueue! (vector-ref lvec 0) -1)
                                (let ((cid (%dvec-push! clauses lvec)))
                                  (setq stat-learned (+ stat-learned 1))
                                  (self '%attach-clause! cid)
                                  (self '%enqueue! (vector-ref lvec 0) cid)))
                            (self '%decay-vars!)
                            (when (and max-conflicts
                                       (>= (- stat-conflicts start-conflicts) max-conflicts))
                              (setq result 'unknown)))))
                    ;; ---- NO CONFLICT: check restart, assumptions, or branch ----
                    (cond
                      ((>= conf-since-restart restart-limit)
                       (setq conf-since-restart 0
                             luby-idx (+ luby-idx 1)
                             stat-restarts (+ stat-restarts 1)
                             restart-limit (* restart-base (%sat-luby luby-idx)))
                       ;; Backtrack to assumption level (or 0)
                       (self '%cancel-until! 0))
                      (else
                       ;; First satisfy assumptions at levels 1..n-assumps
                       (let ((next-lit 0)
                             (assump-fail #f))
                         (while (and (< dl n-assumps) (= next-lit 0) (not assump-fail))
                           (let* ((p (vector-ref assump-vec dl))
                                  (pv (self '%lit-val p)))
                             (cond
                               ((= pv 1)
                                ;; Already true: dummy decision level to keep dl aligned
                                (self '%new-decision-level!))
                               ((= pv -1)
                                ;; Assumption conflicts with root/earlier assumptions!
                                (setq last-core (self '%analyze-final! p)
                                      assump-fail #t))
                               (else
                                (setq next-lit p)))))
                         (cond
                           (assump-fail
                            (setq result #f))
                           ((not (= next-lit 0))
                            (self '%new-decision-level!)
                            (self '%enqueue! next-lit -1))
                           (else
                            ;; Pick next VSIDS decision literal
                            (let ((dec (self '%pick-branch-lit)))
                              (if (= dec 0)
                                  ;; All variables assigned -> SAT!
                                  (setq result (if ret-vec? (self 'model-vector) (self '%extract-model)))
                                  (begin
                                    (setq stat-decisions (+ stat-decisions 1))
                                    (self '%new-decision-level!)
                                    (self '%enqueue! dec -1))))))))))))
            result))))

  ;; ---- Model Enumeration & Counting ----

  (method (all-models . opts)
    "Enumerate all satisfying models (up to `'limit`, default 100) over `'vars` (default 1..num-vars)."
    (let* ((cfg   (%sat-parse-kw opts))
           (limit (dict-ref cfg 'limit 100))
           (proj  (dict-ref cfg 'vars #f))
           (pvars (or proj (let lp ((v 1) (acc '()))
                             (if (> v num-vars) (reverse acc) (lp (+ v 1) (cons v acc)))))))
      (self 'push!)
      (let ((models '()))
        (let lp ((count 0))
          (when (< count limit)
            (let ((m (self 'solve 'return-vector? #t)))
              (when (vector? m)
                (let ((md (make-dict))
                      (block '()))
                  (for-each
                    (lambda (v)
                      (let ((val (vector-ref m v)))
                        (dict-set! md (format "~a" v) val)
                        (setq block (cons (if val (- v) v) block))))
                    pvars)
                  (setq models (cons md models))
                  (self 'add-clause! block)
                  (lp (+ count 1)))))))
        (self 'pop!)
        (reverse models))))

  (method (count-models . opts)
    "Count satisfying assignments (up to `'limit`, default 10000)."
    (let* ((cfg   (%sat-parse-kw opts))
           (limit (dict-ref cfg 'limit 10000)))
      (length (apply self 'all-models 'limit limit opts)))))

;; ==================== One-Line SAT Helpers ====================

(define (sat-solve clauses . opts)
  "One-line CDCL SAT solver on a list of integer-literal clauses `((1 -2) (2 3) ...)`.
Returns a dict mapping variable string IDs -> `#t`/`#f` if SAT, `#f` if UNSAT."
  (let* ((cfg (%sat-parse-kw opts))
         (nv  (dict-ref cfg 'num-vars 0))
         (s   (CDCLSolver (max 16 nv))))
    (when (> nv 0) (s '%ensure-var! nv))
    (s 'add-clauses! clauses)
    (apply s 'solve opts)))

(define (sat-verify clauses model)
  "Verify that `model` (dict or 1-indexed bool vector) satisfies every clause in `clauses`."
  (let ((get-val (if (vector? model)
                     (lambda (v) (vector-ref model v))
                     (lambda (v) (dict-ref model (format "~a" v) #f)))))
    (every
      (lambda (cl)
        (any (lambda (lit)
               (let ((val (get-val (abs lit))))
                 (if (> lit 0) val (not val))))
             (if (vector? cl) (vector->list cl) cl)))
      clauses)))
