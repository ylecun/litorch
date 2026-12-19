;; ============================================================================
;; packages/rl/envs.scm — Gymnasium-Style Environments & Replay/Rollout Buffers
;; ============================================================================
;;
;; Environments (all follow `(env 'reset)` -> obs, `(env 'step act)` -> `(list obs' rew done? info)`):
;;   - `GridWorldEnv`   : configurable tabular GridWorld & CliffWalking
;;   - `FrozenLakeEnv`  : classic 4x4 deterministic/slippery FrozenLake
;;   - `CartPoleEnv`    : exact OpenAI Gym CartPole-v1 nonlinear ODE physics
;;   - `PendulumEnv`    : exact OpenAI Gym Pendulum-v1 continuous torque control
;;   - `MountainCarEnv` : classic under-actuated MountainCar-v0
;;   - `BanditEnv`      : K-armed Gaussian multi-armed bandit
;;
;; Buffers:
;;   - `ReplayBuffer`            : uniform circular experience replay -> batched PyTorch Tensors
;;   - `PrioritizedReplayBuffer` : proportional PER with importance-sampling weights
;;   - `RolloutBuffer`           : on-policy trajectory buffer with exact GAE(lambda) & MC returns

(import "nnlib")

;; ==================== Seeded PRNG & Shared Utilities ====================

(define *rl-rng-state* 135792468)

(define (rl-seed! s)
  "Seed both the RL Scheme PRNG and PyTorch (`torch-manual-seed!`) for reproducible runs."
  (let ((si (max 1 (modulo (inexact->exact (abs (round s))) 2147483647))))
    (setq *rl-rng-state* si)
    (try (torch-manual-seed! si) (catch _ #f))
    si))

(define (%rl-rand)
  (setq *rl-rng-state* (modulo (* *rl-rng-state* 48271) 2147483647))
  (/ (* 1.0 *rl-rng-state*) 2147483647.0))

(define (%rl-randint n)
  (if (<= n 1) 0 (min (- n 1) (inexact->exact (floor (* (%rl-rand) n))))))

(define (%rl-uniform lo hi)
  (+ lo (* (%rl-rand) (- hi lo))))

(define (%rl-randn)
  (let ((u1 (max 1e-12 (%rl-rand)))
        (u2 (%rl-rand)))
    (* (sqrt (* -2.0 (log u1))) (cos (* 6.283185307179586 u2)))))

(define (%rl-parse-kw opts)
  (let ((d (make-dict)))
    (let lp ((xs opts))
      (when (and (pair? xs) (pair? (cdr xs)))
        (dict-set! d (car xs) (cadr xs))
        (lp (cddr xs))))
    d))

(define (%rl-sample-categorical probs-list)
  "Sample integer index `0..K-1` according to probability list `probs-list`."
  (let ((u (%rl-rand)))
    (let lp ((ps probs-list) (i 0) (acc 0.0))
      (if (null? (cdr ps))
          i
          (let ((nxt (+ acc (car ps))))
            (if (<= u nxt) i (lp (cdr ps) (+ i 1) nxt)))))))

(define (%rl-polyak-update! target-net source-net tau)
  "Soft Polyak target network update: `theta_target <- (1 - tau)*theta_target + tau*theta_source`."
  (with-no-grad
    (lambda ()
      (for-each
        (lambda (pt ps)
          (pt 'copy! (+ (* (- 1.0 tau) pt) (* tau ps))))
        (target-net 'parameters)
        (source-net 'parameters)))))

(define (%rl-hard-copy! target-net source-net)
  (%rl-polyak-update! target-net source-net 1.0))

(define (%rl-obs->f32-list obs)
  (cond ((tensor? obs) ((tensor-to ((obs 'detach) 'reshape (list (obs 'numel))) 'float32) '->list))
        ((list? obs)   (map (lambda (v) (* 1.0 v)) obs))
        (else          (list (* 1.0 obs)))))

;; ==================== 1. Built-In Classic Environments ====================

(define-class GridWorldEnv ()
  "Configurable tabular GridWorld / CliffWalking environment (actions: 0=Up, 1=Right, 2=Down, 3=Left).
Options: `'rows 4`, `'cols 5`, `'start '(3 0)`, `'goal '(3 4)`, `'walls '()`, `'cliff '()`, `'max-steps 100`."
  (fields
    (rows 4) (cols 5)
    (start '(3 0)) (goal '(3 4))
    (walls '()) (cliff '())
    (max-steps 100)
    (r 3) (c 0) (steps 0))

  (constructor opts
    (let ((cfg (%rl-parse-kw opts)))
      (setq rows      (dict-ref cfg 'rows 4)
            cols      (dict-ref cfg 'cols 5)
            start     (dict-ref cfg 'start (list (- rows 1) 0))
            goal      (dict-ref cfg 'goal  (list (- rows 1) (- cols 1)))
            walls     (dict-ref cfg 'walls '())
            cliff     (dict-ref cfg 'cliff '())
            max-steps (dict-ref cfg 'max-steps 100)
            r (car start) c (cadr start) steps 0)))

  (method (num-states) (* rows cols))
  (method (obs-dim) 1)
  (method (act-dim) 4)
  (method (discrete-actions?) #t)
  (method (state-id) (+ (* r cols) c))

  (method (reset . _rest)
    (setq r (car start) c (cadr start) steps 0)
    (self 'state-id))

  (method (step act)
    (setq steps (+ steps 1))
    (let* ((dr (cond ((= act 0) -1) ((= act 2) 1) (else 0)))
           (dc (cond ((= act 1)  1) ((= act 3) -1) (else 0)))
           (nr (max 0 (min (- rows 1) (+ r dr))))
           (nc (max 0 (min (- cols 1) (+ c dc))))
           (pos (list nr nc)))
      (unless (member pos walls)
        (setq r nr c nc))
      (let ((cur (list r c)))
        (cond
          ((equal? cur goal)
           (list (self 'state-id) 10.0 #t (make-dict)))
          ((member cur cliff)
           (setq r (car start) c (cadr start))
           (list (self 'state-id) -100.0 #f (make-dict)))
          (else
           (list (self 'state-id) -1.0 (>= steps max-steps) (make-dict))))))))

(define-class FrozenLakeEnv ()
  "Classic 4x4 FrozenLake (S=0, G=15, Holes at 5, 7, 11, 12; actions 0=Left, 1=Down, 2=Right, 3=Up).
Options: `'slippery? #f`, `'max-steps 100`."
  (fields (slippery? #f) (max-steps 100) (r 0) (c 0) (steps 0) (holes '(5 7 11 12)))
  (constructor opts
    (let ((cfg (%rl-parse-kw opts)))
      (setq slippery? (dict-ref cfg 'slippery? #f)
            max-steps (dict-ref cfg 'max-steps 100)
            r 0 c 0 steps 0)))
  (method (num-states) 16)
  (method (obs-dim) 1)
  (method (act-dim) 4)
  (method (discrete-actions?) #t)
  (method (reset . _rest) (setq r 0 c 0 steps 0) 0)
  (method (step act)
    (setq steps (+ steps 1))
    (let* ((a (if (not slippery?) act
                  (let ((u (%rl-rand)))
                    (cond ((< u 0.333333) (modulo (+ act 3) 4))
                          ((< u 0.666667) act)
                          (else           (modulo (+ act 1) 4))))))
           (nr (max 0 (min 3 (+ r (cond ((= a 1) 1) ((= a 3) -1) (else 0))))))
           (nc (max 0 (min 3 (+ c (cond ((= a 2) 1) ((= a 0) -1) (else 0))))))
           (sid (+ (* nr 4) nc)))
      (setq r nr c nc)
      (cond ((= sid 15)         (list sid 1.0 #t (make-dict)))
            ((member sid holes) (list sid 0.0 #t (make-dict)))
            (else               (list sid 0.0 (>= steps max-steps) (make-dict)))))))

(define-class CartPoleEnv ()
  "Exact OpenAI Gym / Barto-Sutton-Anderson CartPole-v1 environment!
Observation: `[x, x_dot, theta, theta_dot]` float32 Tensor (`obs-dim = 4`).
Actions: `0` (push left -10N) or `1` (push right +10N) (`act-dim = 2`).
Reward: `+1.0` every step pole stays within `|theta| <= 12 deg` and `|x| <= 2.4` (max 500 steps)."
  (fields
    (x 0.0) (xd 0.0) (th 0.0) (thd 0.0)
    (steps 0) (max-steps 500))

  (constructor opts
    (let ((cfg (%rl-parse-kw opts)))
      (setq max-steps (dict-ref cfg 'max-steps 500))
      (self 'reset)))

  (method (obs-dim) 4)
  (method (act-dim) 2)
  (method (discrete-actions?) #t)

  (method (%obs) (tensor (list x xd th thd) 'dtype 'float32))

  (method (reset . _rest)
    (setq x   (%rl-uniform -0.05 0.05)
          xd  (%rl-uniform -0.05 0.05)
          th  (%rl-uniform -0.05 0.05)
          thd (%rl-uniform -0.05 0.05)
          steps 0)
    (self '%obs))

  (method (step act)
    (let* ((g 9.8) (mc 1.0) (mp 0.1) (mt (+ mc mp))
           (l 0.5) (mpl (* mp l)) (dt 0.02)
           (force (if (= act 1) 10.0 -10.0))
           (cth (cos th)) (sth (sin th))
           (tmp (/ (+ force (* mpl thd thd sth)) mt))
           (thacc (/ (- (* g sth) (* cth tmp))
                     (* l (- (/ 4.0 3.0) (/ (* mp cth cth) mt)))))
           (xacc  (- tmp (/ (* mpl thacc cth) mt))))
      (setq x   (+ x   (* dt xd))
            xd  (+ xd  (* dt xacc))
            th  (+ th  (* dt thd))
            thd (+ thd (* dt thacc))
            steps (+ steps 1))
      (let ((done? (or (< x -2.4) (> x 2.4)
                       (< th -0.20943951) (> th 0.20943951)
                       (>= steps max-steps))))
        (list (self '%obs) 1.0 done? (make-dict))))))

(define-class PendulumEnv ()
  "Exact OpenAI Gym Pendulum-v1 continuous control environment!
Observation: `[cos(theta), sin(theta), theta_dot]` float32 Tensor (`obs-dim = 3`).
Action: continuous torque `u in [-2.0, 2.0]` (`act-dim = 1`).
Reward: `-(theta^2 + 0.1*theta_dot^2 + 0.001*u^2)` (0 when upright and still!)."
  (fields
    (th 0.0) (thd 0.0) (steps 0) (max-steps 200))

  (constructor opts
    (let ((cfg (%rl-parse-kw opts)))
      (setq max-steps (dict-ref cfg 'max-steps 200))
      (self 'reset)))

  (method (obs-dim) 3)
  (method (act-dim) 1)
  (method (discrete-actions?) #f)
  (method (action-low)  -2.0)
  (method (action-high)  2.0)

  (method (%obs) (tensor (list (cos th) (sin th) thd) 'dtype 'float32))

  (method (%wrap-pi a)
    (let ((pi 3.141592653589793) (twopi 6.283185307179586))
      (let lp ((v a))
        (cond ((> v pi)    (lp (- v twopi)))
              ((< v (- pi)) (lp (+ v twopi)))
              (else v)))))

  (method (reset . _rest)
    (setq th    (%rl-uniform -3.14159265 3.14159265)
          thd   (%rl-uniform -1.0 1.0)
          steps 0)
    (self '%obs))

  (method (step act)
    (let* ((u0   (cond ((tensor? act) ((act 'detach) 'item))
                       ((list? act)   (car act))
                       (else          (* 1.0 act))))
           (u    (max -2.0 (min 2.0 u0)))
           (g 10.0) (m 1.0) (l 1.0) (dt 0.05)
           (thw  (self '%wrap-pi th))
           (cost (+ (* thw thw) (* 0.1 thd thd) (* 0.001 u u)))
           (nthd (max -8.0 (min 8.0 (+ thd (* (+ (* (/ (* 3.0 g) (* 2.0 l)) (sin th))
                                                 (* (/ 3.0 (* m l l)) u))
                                              dt)))))
           (nth  (+ th (* nthd dt))))
      (setq th nth thd nthd steps (+ steps 1))
      (list (self '%obs) (- cost) (>= steps max-steps) (make-dict)))))

(define-class MountainCarEnv ()
  "Classic MountainCar-v0 (`obs-dim = 2`, `act-dim = 3`: 0=left, 1=coast, 2=right)."
  (fields (pos -0.5) (vel 0.0) (steps 0) (max-steps 200))
  (constructor opts
    (let ((cfg (%rl-parse-kw opts)))
      (setq max-steps (dict-ref cfg 'max-steps 200))
      (self 'reset)))
  (method (obs-dim) 2)
  (method (act-dim) 3)
  (method (discrete-actions?) #t)
  (method (reset . _rest)
    (setq pos (%rl-uniform -0.6 -0.4) vel 0.0 steps 0)
    (tensor (list pos vel) 'dtype 'float32))
  (method (step act)
    (let* ((nv (max -0.07 (min 0.07 (+ vel (* (- act 1.0) 0.001) (* -0.0025 (cos (* 3.0 pos)))))))
           (np (max -1.2 (min 0.6 (+ pos nv)))))
      (when (and (<= np -1.2) (< nv 0.0)) (setq nv 0.0))
      (setq pos np vel nv steps (+ steps 1))
      (list (tensor (list pos vel) 'dtype 'float32) -1.0 (or (>= pos 0.5) (>= steps max-steps)) (make-dict)))))

(define-class BanditEnv ()
  "K-armed Gaussian Multi-Armed Bandit with true arm means `means` and reward std `noise-std`."
  (fields (means '()) (noise-std 1.0))
  (constructor (arm-means . rest)
    (setq means (map (lambda (v) (* 1.0 v)) arm-means)
          noise-std (if (pair? rest) (* 1.0 (car rest)) 1.0)))
  (method (num-arms) (length means))
  (method (means) means)
  (method (optimal-arm)
    (let ((bi 0) (bm -1e300))
      (for* (i 0 (length means))
        (when (> (list-ref means i) bm) (setq bm (list-ref means i) bi i)))
      bi))
  (method (pull arm)
    (+ (list-ref means arm) (* noise-std (%rl-randn)))))

;; ==================== 2. Experience Replay & Rollout Buffers ====================

(define-class ReplayBuffer ()
  "Circular Experience Replay Buffer returning batched float32/int64 PyTorch Tensors `(list S A R S2 D)`."
  (fields (cap 20000) (buf #f) (pos 0) (sz 0))

  (constructor (capacity)
    (setq cap capacity buf (make-vector capacity #f) pos 0 sz 0))

  (method (size) sz)
  (method (clear!) (setq pos 0 sz 0) self)

  (method (push! s a r s2 done?)
    (let ((s-l  (%rl-obs->f32-list s))
          (s2-l (%rl-obs->f32-list s2))
          (a-v  (cond ((tensor? a) ((tensor-to (a 'detach) 'float32) '->list))
                      ((list? a)   (map (lambda (v) (* 1.0 v)) a))
                      (else        a)))
          (d-v  (if done? 1.0 0.0)))
      (vector-set! buf pos (list s-l a-v (* 1.0 r) s2-l d-v))
      (setq pos (modulo (+ pos 1) cap)
            sz  (min cap (+ sz 1))))
    self)

  (method (sample batch-size . rest)
    "Sample `batch-size` transitions uniformly -> `(list S A R S2 D)` PyTorch Tensors!
Optional 2nd arg `discrete-act?` (default `#t` -> int64 `[B]` actions, `#f` -> float32 `[B, A]` actions)."
    (let* ((disc? (if (pair? rest) (car rest) #t))
           (ss '()) (as '()) (rs '()) (s2s '()) (ds '()))
      (for* (_ 0 batch-size)
        (let ((tr (vector-ref buf (%rl-randint sz))))
          (setq ss  (cons (list-ref tr 0) ss)
                as  (cons (list-ref tr 1) as)
                rs  (cons (list-ref tr 2) rs)
                s2s (cons (list-ref tr 3) s2s)
                ds  (cons (list-ref tr 4) ds))))
      (list (tensor ss  'dtype 'float32)
            (if disc? (tensor as 'dtype 'int64) (tensor as 'dtype 'float32))
            (tensor rs  'dtype 'float32)
            (tensor s2s 'dtype 'float32)
            (tensor ds  'dtype 'float32)))))

(define-class PrioritizedReplayBuffer ()
  "Proportional Prioritized Experience Replay (Schaul et al. 2016) with importance-sampling weights!"
  (fields (cap 10000) (alpha 0.6) (buf #f) (prios #f) (pos 0) (sz 0) (max-p 1.0))

  (constructor (capacity . rest)
    (setq cap capacity
          alpha (if (pair? rest) (* 1.0 (car rest)) 0.6)
          buf   (make-vector capacity #f)
          prios (make-vector capacity 0.0)
          pos 0 sz 0 max-p 1.0))

  (method (size) sz)

  (method (push! s a r s2 done?)
    (let ((s-l  (%rl-obs->f32-list s))
          (s2-l (%rl-obs->f32-list s2))
          (a-v  (cond ((tensor? a) ((tensor-to (a 'detach) 'float32) '->list))
                      ((list? a)   (map (lambda (v) (* 1.0 v)) a))
                      (else        a))))
      (vector-set! buf   pos (list s-l a-v (* 1.0 r) s2-l (if done? 1.0 0.0)))
      (vector-set! prios pos (expt max-p alpha))
      (setq pos (modulo (+ pos 1) cap)
            sz  (min cap (+ sz 1))))
    self)

  (method (update-priorities! idxs td-errors)
    (for-each
      (lambda (idx err)
        (let ((p (+ (abs (* 1.0 err)) 1e-5)))
          (when (> p max-p) (setq max-p p))
          (vector-set! prios idx (expt p alpha))))
      idxs td-errors)
    self)

  (method (sample batch-size beta . rest)
    "Sample prioritized batch -> `(list S A R S2 D is-weights-tensor idxs-list)`."
    (let* ((disc? (if (pair? rest) (car rest) #t))
           (tot   (let lp ((i 0) (acc 0.0)) (if (>= i sz) (max 1e-12 acc) (lp (+ i 1) (+ acc (vector-ref prios i))))))
           (seg   (/ tot (* 1.0 batch-size)))
           (ss '()) (as '()) (rs '()) (s2s '()) (ds '()) (ws '()) (idxs '()))
      (for* (b 0 batch-size)
        (let* ((target (* (+ b (%rl-rand)) seg))
               (idx    (let lp ((i 0) (acc 0.0))
                         (if (or (>= i (- sz 1)) (>= (+ acc (vector-ref prios i)) target))
                             i
                             (lp (+ i 1) (+ acc (vector-ref prios i))))))
               (tr     (vector-ref buf idx))
               (prob   (/ (vector-ref prios idx) tot))
               (w      (expt (max 1e-12 (* sz prob)) (- (* 1.0 beta)))))
          (setq idxs (cons idx idxs)
                ws   (cons w ws)
                ss   (cons (list-ref tr 0) ss)
                as   (cons (list-ref tr 1) as)
                rs   (cons (list-ref tr 2) rs)
                s2s  (cons (list-ref tr 3) s2s)
                ds   (cons (list-ref tr 4) ds))))
      (let* ((max-w (max 1e-12 (fold-left max 0.0 ws)))
             (nw    (map (lambda (w) (/ w max-w)) ws)))
        (list (tensor ss  'dtype 'float32)
              (if disc? (tensor as 'dtype 'int64) (tensor as 'dtype 'float32))
              (tensor rs  'dtype 'float32)
              (tensor s2s 'dtype 'float32)
              (tensor ds  'dtype 'float32)
              (tensor nw  'dtype 'float32)
              idxs)))))

(define-class RolloutBuffer ()
  "On-policy rollout buffer computing Generalized Advantage Estimation `GAE(lambda)` and discounted returns!"
  (fields (states '()) (actions '()) (logps '()) (rewards '()) (values '()) (dones '()))

  (constructor () (self 'clear!))

  (method (clear!)
    (setq states '() actions '() logps '() rewards '() values '() dones '())
    self)

  (method (size) (length rewards))

  (method (push! s a logp r v done?)
    (setq states  (cons (%rl-obs->f32-list s) states)
          actions (cons a actions)
          logps   (cons (* 1.0 logp) logps)
          rewards (cons (* 1.0 r) rewards)
          values  (cons (* 1.0 v) values)
          dones   (cons (if done? 1.0 0.0) dones))
    self)

  (method (compute-gae last-value gamma gae-lambda . rest)
    "Compute GAE(lambda) advantages & returns -> dict `'states`, `'actions`, `'logps`, `'returns`, `'advantages`, `'values`."
    (let* ((disc? (if (pair? rest) (car rest) #t))
           (T     (length rewards))
           (rs    (list->vector (reverse rewards)))
           (vs    (list->vector (reverse values)))
           (ds    (list->vector (reverse dones)))
           (advs  (make-vector T 0.0))
           (rets  (make-vector T 0.0))
           (gae   0.0))
      (let lp ((t (- T 1)))
        (when (>= t 0)
          (let* ((nxt-v (if (= t (- T 1)) (* 1.0 last-value) (vector-ref vs (+ t 1))))
                 (mask  (- 1.0 (vector-ref ds t)))
                 (delta (- (+ (vector-ref rs t) (* gamma nxt-v mask)) (vector-ref vs t))))
            (setq gae (+ delta (* gamma gae-lambda mask gae)))
            (vector-set! advs t gae)
            (vector-set! rets t (+ gae (vector-ref vs t))))
          (lp (- t 1))))
      (let* ((adv-t (tensor (vector->list advs) 'dtype 'float32))
             (am    ((tensor-mean adv-t) 'item))
             (as    (if (> T 1) (max 1e-6 (sqrt (max 0.0 ((tensor-var adv-t) 'item)))) 1.0))
             (adv-n (/ (- adv-t am) as))
             (out   (make-dict)))
        (dict-set! out 'states     (tensor (reverse states) 'dtype 'float32))
        (dict-set! out 'actions    (if disc? (tensor (reverse actions) 'dtype 'int64)
                                             (tensor (reverse actions) 'dtype 'float32)))
        (dict-set! out 'logps      (tensor (reverse logps) 'dtype 'float32))
        (dict-set! out 'returns    (tensor (vector->list rets) 'dtype 'float32))
        (dict-set! out 'values     (tensor (vector->list vs) 'dtype 'float32))
        (dict-set! out 'advantages adv-n)
        out))))
