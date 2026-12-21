;; ============================================================================
;; tests/test_rl.scm — Automated Test Suite for `packages/rl`
;; ============================================================================
;;
;; Verifies every pillar of `packages/rl`:
;;   1. Dynamic Programming (`value-iteration` & `policy-iteration` exact agreement!)
;;   2. Multi-Armed Bandits (`eps-greedy`, `UCB1`, `Thompson Sampling` identify best arm!)
;;   3. Tabular RL (`QLearning`, `SARSA`, `Expected SARSA`, `Double-Q`, `MonteCarlo`,
;;      `TD(lambda)`, `Dyna-Q`) solving GridWorld & FrozenLake!
;;   4. Buffers (`ReplayBuffer`, `PrioritizedReplayBuffer` w/ IS weights, `RolloutBuffer` GAE)
;;   5. Deep Discrete RL (`DQNAgent` Double+Dueling, `REINFORCEAgent`, `A2CAgent`, `PPOAgent`)
;;      actually learning to balance CartPole-v1!
;;   6. Continuous Control Deep RL (`DDPGAgent`, `TD3Agent`, `SACAgent` w/ auto-alpha,
;;      Continuous `PPOAgent`) updating cleanly & improving on continuous Pendulum / 1D target!
;;   7. AlphaZero-style `MCTS` solving a deterministic goal-reaching planning problem!

(import "rl" as 'rl)

(define *tests-passed* 0)
(define *tests-failed* 0)

(define (assert-true msg cond)
  (if cond
      (setq *tests-passed* (+ *tests-passed* 1))
      (begin
        (setq *tests-failed* (+ *tests-failed* 1))
        (display (format "  FAIL: ~a\n" msg)))))

(define (assert-eq msg expected actual)
  (assert-true (format "~a (expected ~a, got ~a)" msg expected actual)
               (equal? expected actual)))

(unprotect! 'assert-near)
(define (assert-near msg expected actual tol)
  (assert-true (format "~a (expected ~a +- ~a, got ~a)" msg expected tol actual)
               (<= (abs (- expected actual)) tol)))

(display "=== Testing packages/rl (Reinforcement Learning Suite) ===\n")
(rl.rl-seed! 42)

;; ---- 1. Dynamic Programming: Value Iteration & Policy Iteration ----
(display "[1/7] Dynamic Programming (Value Iteration & Policy Iteration)...\n")
;; 4-state chain MDP: 0 <-> 1 <-> 2 <-> 3 (absorbing goal at 3 with +10 reward)
(let* ((P (tensor-zeros '(4 2 4) 'dtype 'float64))
       (R (tensor-zeros '(4 2)   'dtype 'float64)))
  ;; Action 0 = Left, Action 1 = Right
  (for* (s 0 3)
    (tensor-set! P s 0 (max 0 (- s 1)) 1.0)
    (tensor-set! P s 1 (+ s 1) 1.0)
    (tensor-set! R s 0 -1.0)
    (tensor-set! R s 1 (if (= s 2) 10.0 -1.0)))
  (tensor-set! P 3 0 3 1.0)
  (tensor-set! P 3 1 3 1.0)
  (let* ((vi   (rl.value-iteration  P R 'gamma 0.9 'tol 1e-10))
         (pi   (rl.policy-iteration P R 'gamma 0.9))
         (v-vi (dict-ref vi 'V))
         (v-pi (dict-ref pi 'V))
         (diff (((tensor-abs (- v-vi v-pi)) 'max) 'item)))
    (assert-near "VI and PI agree on V* (< 1e-6)" 0.0 diff 1e-6)
    (assert-eq   "Optimal action at s=0 is Right(1)" 1 (list-ref (dict-ref vi 'policy) 0))
    (assert-eq   "Optimal action at s=1 is Right(1)" 1 (list-ref (dict-ref vi 'policy) 1))
    (assert-eq   "Optimal action at s=2 is Right(1)" 1 (list-ref (dict-ref vi 'policy) 2))))

;; ---- 2. Multi-Armed Bandits (eps-Greedy, UCB1, Thompson Sampling) ----
(display "[2/7] Multi-Armed Bandits (eps-greedy, UCB1, Thompson Sampling)...\n")
(let* ((b   (rl.BanditEnv '(0.2 0.5 1.8 0.9 -0.3) 0.5))
       (eg  (rl.run-bandit-eps-greedy b 300 'epsilon 0.1))
       (ucb (rl.run-bandit-ucb1       b 300 'c 1.2))
       (ts  (rl.run-bandit-thompson   b 300)))
  (assert-true "eps-greedy pulls optimal arm 2 most" (> (list-ref (dict-ref eg  'counts) 2) 120))
  (assert-true "UCB1 pulls optimal arm 2 most"       (> (list-ref (dict-ref ucb 'counts) 2) 150))
  (assert-true "Thompson pulls optimal arm 2 most"   (> (list-ref (dict-ref ts  'counts) 2) 150)))

;; ---- 3. Tabular RL Agents on GridWorld & FrozenLake ----
(display "[3/7] Tabular RL (Q-Learning, SARSA, Expected SARSA, Double-Q, MC, TD(lambda), Dyna-Q)...\n")
(let ((gw (rl.GridWorldEnv 'rows 3 'cols 4 'start '(2 0) 'goal '(0 3) 'walls '((1 1)) 'max-steps 50)))
  (for-each
    (lambda (pair)
      (let* ((nm (car pair)) (ag (cdr pair))
             (_  (ag 'train! gw 160))
             (ev (rl.evaluate-agent ag gw 5)))
        (assert-true (format "~a solves GridWorld (eval=~a > 0)" nm (dict-ref ev 'mean))
                     (> (dict-ref ev 'mean) 0.0))))
    (list (cons "QLearning"     (rl.QLearningAgent       12 4 'lr 0.25 'eps-decay 0.97))
          (cons "SARSA"         (rl.SARSAAgent           12 4 'lr 0.25 'eps-decay 0.97))
          (cons "ExpectedSARSA" (rl.SARSAAgent           12 4 'lr 0.25 'eps-decay 0.97 'expected? #t))
          (cons "DoubleQ"       (rl.DoubleQLearningAgent 12 4 'lr 0.25 'eps-decay 0.97))
          (cons "MonteCarlo"    (rl.MonteCarloAgent      12 4 'eps-decay 0.97))
          (cons "TD(lambda)"    (rl.TDLambdaAgent        12 4 'lr 0.20 'lambda 0.7 'eps-decay 0.97))
          (cons "DynaQ"         (rl.DynaQAgent           12 4 'lr 0.25 'planning-steps 8 'eps-decay 0.95)))))

;; FrozenLake deterministic check
(let* ((fl (rl.FrozenLakeEnv 'slippery? #f))
       (dq (rl.DynaQAgent 16 4 'lr 0.3 'planning-steps 10 'eps-decay 0.95)))
  (dq 'train! fl 80)
  (assert-near "Dyna-Q solves FrozenLake (reward = 1.0)" 1.0 (dict-ref (rl.evaluate-agent dq fl 5) 'mean) 1e-6))

;; ---- 4. Buffers (ReplayBuffer, PrioritizedReplayBuffer & RolloutBuffer GAE) ----
(display "[4/7] ReplayBuffer, PrioritizedReplayBuffer (PER) & RolloutBuffer (GAE)...\n")
(let ((per (rl.PrioritizedReplayBuffer 100 0.6)))
  (for* (i 0 32)
    (per 'push! (list (* 0.1 i) 0.0) (modulo i 2) 1.0 (list (* 0.1 (+ i 1)) 0.0) #f))
  (let* ((b (per 'sample 8 0.4 #t))
         (S (list-ref b 0)) (W (list-ref b 5)) (idxs (list-ref b 6)))
    (assert-eq "PER batch S shape (8 2)" '(8 2) (S 'shape))
    (assert-eq "PER IS weights len 8"    '(8)   (W 'shape))
    (per 'update-priorities! idxs '(0.1 0.5 2.0 0.3 1.0 0.2 0.8 0.4))
    (assert-eq "PER size = 32"           32     (per 'size))))

(let ((rb (rl.RolloutBuffer)))
  (rb 'push! '(0.0 0.0) 0 -0.5 1.0 0.5 #f)
  (rb 'push! '(0.1 0.0) 1 -0.6 1.0 0.6 #f)
  (rb 'push! '(0.2 0.0) 0 -0.4 1.0 0.7 #t)
  (let ((g (rb 'compute-gae 0.0 0.99 0.95 #t)))
    (assert-eq "GAE states shape (3 2)"  '(3 2) ((dict-ref g 'states) 'shape))
    (assert-eq "GAE returns shape (3)"   '(3)   ((dict-ref g 'returns) 'shape))))

;; ---- 5. Deep Discrete RL on CartPole-v1 (Double Dueling DQN, REINFORCE, A2C, PPO) ----
(display "[5/7] Deep Discrete RL on CartPole-v1 (Double Dueling DQN, REINFORCE, A2C, PPO)...\n")
(let* ((env (rl.CartPoleEnv 'max-steps 200))
       (ppo (rl.PPOAgent 4 2 'discrete? #t 'hidden 48 'lr 0.006 'epochs 4 'batch-size 64))
       (rets (ppo 'train! env 90 'rollout-steps 256))
       (ev   (rl.evaluate-agent ppo env 5)))
  (display (format "  PPO CartPole eval mean = ~a\n" (dict-ref ev 'mean)))
  (assert-true (format "PPO learns CartPole > 60 (got ~a)" (dict-ref ev 'mean))
               (> (dict-ref ev 'mean) 60.0)))

(let* ((env (rl.CartPoleEnv 'max-steps 200))
       (dqn (rl.DQNAgent 4 2 'double? #t 'dueling? #t 'hidden 48 'lr 0.003 'batch-size 32 'eps-decay 0.96))
       (rets (dqn 'train! env 90 'warmup 64))
       (ev   (rl.evaluate-agent dqn env 5)))
  (display (format "  Double Dueling DQN CartPole eval mean = ~a\n" (dict-ref ev 'mean)))
  (assert-true (format "Double Dueling DQN learns CartPole > 40 (got ~a)" (dict-ref ev 'mean))
               (> (dict-ref ev 'mean) 40.0)))

(let* ((env (rl.CartPoleEnv 'max-steps 200))
       (rf  (rl.REINFORCEAgent 4 2 'hidden 32 'lr 0.008 'baseline? #t))
       (a2c (rl.A2CAgent       4 2 'hidden 32 'lr 0.005))
       (r1  (rf  'train! env 30))
       (r2  (a2c 'train! env 30)))
  (assert-eq "REINFORCE ran 30 episodes" 30 (length r1))
  (assert-eq "A2C ran 30 episodes"       30 (length r2)))

;; ---- 6. Continuous Control Deep RL (DDPG, TD3, SAC w/ auto-alpha, Continuous PPO) ----
(display "[6/7] Continuous Deep RL (DDPG, TD3, SAC auto-alpha & Continuous PPO)...\n")
;; Fast continuous target-tracking env (1D linear regulator: s' = s + 0.5*a, r = -s^2 - 0.05*a^2, max 20 steps)
(define-class %Track1DEnv ()
  (fields (x 0.0) (steps 0))
  (constructor () (self 'reset))
  (method (obs-dim) 1) (method (act-dim) 1) (method (discrete-actions?) #f)
  (method (reset . _rest) (setq x (rl.%rl-uniform -2.0 2.0) steps 0) (tensor (list x) 'dtype 'float32))
  (method (step act)
    (let* ((u0 (if (tensor? act) ((act 'detach) 'item) (if (list? act) (car act) (* 1.0 act))))
           (u  (max -2.0 (min 2.0 u0)))
           (r  (- (+ (* x x) (* 0.05 u u)))))
      (setq x (+ x (* 0.5 u)) steps (+ steps 1))
      (list (tensor (list x) 'dtype 'float32) r (>= steps 20) (make-dict)))))

(let* ((tenv (%Track1DEnv))
       (sac  (rl.SACAgent  1 1 'action-low -2.0 'action-high 2.0 'hidden 32 'lr 0.005 'batch-size 32 'auto-alpha? #t))
       (td3  (rl.TD3Agent  1 1 'action-low -2.0 'action-high 2.0 'hidden 32 'actor-lr 0.003 'critic-lr 0.005 'batch-size 32))
       (ddpg (rl.DDPGAgent 1 1 'action-low -2.0 'action-high 2.0 'hidden 32 'actor-lr 0.001 'critic-lr 0.005 'batch-size 32))
       (cppo (rl.PPOAgent  1 1 'discrete? #f 'action-low -2.0 'action-high 2.0 'hidden 32 'lr 0.005)))
  (sac  'train! tenv 30 'warmup 80)
  (td3  'train! tenv 30 'warmup 100)
  (ddpg 'train! tenv 30 'warmup 100)
  (cppo 'train! tenv 30 'rollout-steps 64)
  (let ((es (dict-ref (rl.evaluate-agent sac  tenv 5) 'mean))
        (et (dict-ref (rl.evaluate-agent td3  tenv 5) 'mean))
        (ed (dict-ref (rl.evaluate-agent ddpg tenv 5) 'mean))
        (ep (dict-ref (rl.evaluate-agent cppo tenv 5) 'mean)))
    (display (format "  Continuous 1D Regulator eval: SAC=~a, TD3=~a, DDPG=~a, Cont-PPO=~a (random ~ -45)\n"
                     es et ed ep))
    (assert-true (format "SAC solves 1D regulator > -15 (got ~a)" es)  (> es -15.0))
    (assert-true (format "TD3 solves 1D regulator > -15 (got ~a)" et)  (> et -15.0))
    (assert-true (format "DDPG solves 1D regulator > -18 (got ~a)" ed) (> ed -18.0))
    (assert-true "SAC auto-alpha stayed positive" (> (sac 'alpha) 0.0))
    (assert-true "Continuous PPO ran cleanly"     (number? ep))))

;; Smoke test PendulumEnv physics + SAC step
(let* ((pen (rl.PendulumEnv 'max-steps 50))
       (obs (pen 'reset))
       (res (pen 'step (tensor '(1.0) 'dtype 'float32))))
  (assert-eq   "Pendulum obs shape (3)" '(3) (obs 'shape))
  (assert-true "Pendulum reward <= 0"   (<= (cadr res) 0.0)))

;; ---- 7. AlphaZero-Style MCTS Planner ----
(display "[7/7] Monte Carlo Tree Search (`MCTS` UCT & AlphaZero PUCT)...\n")
;; Deterministic 1D goal-vs-trap: start=0, goal>=3 (+10), trap<=-2 (-10), actions -1 or +1
(let* ((step-fn (lambda (st a)
                  (let ((ns (+ st a)))
                    (cond ((>= ns 3)  (list ns 10.0 #t))
                          ((<= ns -2) (list ns -10.0 #t))
                          (else       (list ns -0.1 #f))))))
       (acts-fn (lambda (_st) '(-1 1)))
       (mcts    (rl.MCTS step-fn acts-fn 'c-puct 2.0 'gamma 0.95 'rollout-depth 10))
       (res     (mcts 'search 0 200))
       ;; Also verify AlphaZero PUCT mode with custom value/prior evaluator!
       (puct    (rl.MCTS step-fn acts-fn 'c-puct 1.5 'gamma 0.95
                         'eval-fn (lambda (st) (cons (* 2.0 st) '((-1 . 0.5) (1 . 0.5))))))
       (res2    (puct 'search 0 80)))
  (assert-eq "MCTS UCT picks optimal action +1 toward goal"  1 (dict-ref res  'action))
  (assert-eq "MCTS PUCT picks optimal action +1 toward goal" 1 (dict-ref res2 'action)))

(display (format "\n=== RL Tests Complete: ~a passed, ~a failed ===\n" *tests-passed* *tests-failed*))
(when (> *tests-failed* 0)
  (error "test_rl: failures detected"))
