;; ============================================================================
;; examples/deep-learning/rl_demo.scm — Reinforcement Learning Benchmark Showcase
;; ============================================================================
;;
;; Benchmarks classic & modern Reinforcement Learning algorithms in `packages/rl`
;; across 4 environments and plots all learning curves with `packages/plot`:
;;   1. 5-Armed Gaussian Bandit: eps-Greedy vs UCB1 vs Bayesian Thompson Sampling (regret)
;;   2. CliffWalking GridWorld: Q-Learning vs SARSA vs Expected SARSA vs Dyna-Q
;;   3. CartPole-v1 (Deep Discrete RL): PPO vs Double Dueling DQN vs A2C
;;   4. Continuous Control (Pendulum-v1): SAC (auto-alpha) vs TD3 vs DDPG
;;
;; Usage:
;;   ./litorch examples/deep-learning/rl_demo.scm              ; Train + Interactive Qt 6 plots
;;   ./litorch examples/deep-learning/rl_demo.scm --smoke-test ; Train + Save /tmp/rl_demo.png

(import "rl"   as 'rl)
(import "plot" as 'plt)

(define *smoke-test?* (and (member "--smoke-test" *args*) #t))

(define (moving-avg xs w)
  (let* ((v (list->vector xs)) (n (vector-length v)) (out '()))
    (for* (i 0 n)
      (let ((lo (max 0 (+ (- i w) 1))) (acc 0.0) (cnt 0))
        (for* (j lo (+ i 1)) (setq acc (+ acc (vector-ref v j)) cnt (+ cnt 1)))
        (setq out (cons (/ acc (* 1.0 cnt)) out))))
    (reverse out)))

(display "====================================================================\n")
(display "  LiTorch Reinforcement Learning Showcase (`packages/rl`)\n")
(display "====================================================================\n\n")

;; ---- 1. Multi-Armed Bandits (Cumulative Regret) ----
(display "[1/4] 5-Armed Gaussian Bandit (eps-greedy vs UCB1 vs Thompson Sampling)...\n")
(rl.rl-seed! 42)
(define bandit (rl.BanditEnv '(0.2 0.6 1.7 1.1 -0.2) 0.6))
(define b-eg   (rl.run-bandit-eps-greedy bandit 400 'epsilon 0.1))
(define b-ucb  (rl.run-bandit-ucb1       bandit 400 'c 1.2))
(define b-ts   (rl.run-bandit-thompson   bandit 400))
(display (format "  Final regret (400 pulls): eps-greedy=~a, UCB1=~a, Thompson=~a\n\n"
                 (/ (round (* (list-ref (dict-ref b-eg  'regret) 399) 10.0)) 10.0)
                 (/ (round (* (list-ref (dict-ref b-ucb 'regret) 399) 10.0)) 10.0)
                 (/ (round (* (list-ref (dict-ref b-ts  'regret) 399) 10.0)) 10.0)))

;; ---- 2. CliffWalking Tabular RL (Q-Learning vs SARSA vs Expected SARSA vs Dyna-Q) ----
(display "[2/4] CliffWalking GridWorld (Q-Learning vs SARSA vs Expected SARSA vs Dyna-Q)...\n")
(define cliff-env
  (rl.GridWorldEnv 'rows 4 'cols 6 'start '(3 0) 'goal '(3 5)
                   'cliff '((3 1) (3 2) (3 3) (3 4)) 'max-steps 80))
(rl.rl-seed! 7)
(define r-q    ((rl.QLearningAgent 24 4 'lr 0.25 'eps-decay 0.97) 'train! cliff-env 160))
(rl.rl-seed! 7)
(define r-s    ((rl.SARSAAgent     24 4 'lr 0.25 'eps-decay 0.97) 'train! cliff-env 160))
(rl.rl-seed! 7)
(define r-es   ((rl.SARSAAgent     24 4 'lr 0.25 'eps-decay 0.97 'expected? #t) 'train! cliff-env 160))
(rl.rl-seed! 7)
(define r-dyna ((rl.DynaQAgent     24 4 'lr 0.25 'planning-steps 8 'eps-decay 0.95) 'train! cliff-env 160))
(display "  CliffWalking training complete!\n\n")

;; ---- 3. CartPole-v1 Deep Discrete RL (PPO vs Double Dueling DQN vs A2C) ----
(display "[3/4] CartPole-v1 Deep RL (PPO vs Double Dueling DQN vs A2C)...\n")
(define cp-env (rl.CartPoleEnv 'max-steps 200))
(rl.rl-seed! 42)
(define ppo-ag (rl.PPOAgent 4 2 'discrete? #t 'hidden 48 'lr 0.006 'epochs 4 'batch-size 64))
(define r-ppo  (ppo-ag 'train! cp-env 100 'rollout-steps 256))
(rl.rl-seed! 42)
(define dqn-ag (rl.DQNAgent 4 2 'double? #t 'dueling? #t 'hidden 48 'lr 0.003 'batch-size 32 'eps-decay 0.96))
(define r-dqn  (dqn-ag 'train! cp-env 100 'warmup 64))
(rl.rl-seed! 42)
(define a2c-ag (rl.A2CAgent 4 2 'hidden 48 'lr 0.004))
(define r-a2c  (a2c-ag 'train! cp-env 100 'rollout-steps 64))
(display (format "  CartPole-v1 greedy eval: PPO=~a, Double-Dueling-DQN=~a, A2C=~a\n\n"
                 (dict-ref (rl.evaluate-agent ppo-ag cp-env 5) 'mean)
                 (dict-ref (rl.evaluate-agent dqn-ag cp-env 5) 'mean)
                 (dict-ref (rl.evaluate-agent a2c-ag cp-env 5) 'mean)))

;; ---- 4. Continuous Control (Pendulum-v1: SAC vs TD3 vs DDPG) ----
(display "[4/4] Pendulum-v1 Continuous Control (SAC auto-alpha vs TD3 vs DDPG)...\n")
(define pen-env (rl.PendulumEnv 'max-steps 120))
(rl.rl-seed! 42)
(define sac-ag  (rl.SACAgent  3 1 'action-low -2.0 'action-high 2.0 'hidden 48 'lr 0.003 'batch-size 48 'auto-alpha? #t))
(define r-sac   (sac-ag  'train! pen-env 22 'warmup 150))
(rl.rl-seed! 42)
(define td3-ag  (rl.TD3Agent  3 1 'action-low -2.0 'action-high 2.0 'hidden 48 'actor-lr 0.002 'critic-lr 0.003 'batch-size 48))
(define r-td3   (td3-ag  'train! pen-env 22 'warmup 150))
(rl.rl-seed! 42)
(define ddpg-ag (rl.DDPGAgent 3 1 'action-low -2.0 'action-high 2.0 'hidden 48 'actor-lr 0.002 'critic-lr 0.003 'batch-size 48))
(define r-ddpg  (ddpg-ag 'train! pen-env 22 'warmup 150))
(display (format "  Pendulum final episode return: SAC=~a (alpha=~a), TD3=~a, DDPG=~a\n\n"
                 (/ (round (* (list-ref r-sac  21) 10.0)) 10.0)
                 (/ (round (* (sac-ag 'alpha) 1000.0)) 1000.0)
                 (/ (round (* (list-ref r-td3  21) 10.0)) 10.0)
                 (/ (round (* (list-ref r-ddpg 21) 10.0)) 10.0)))

;; ---- 5. Plot 2x2 RL Learning Curves with `packages/plot`! ----
(plt.use-style 'dark)
(define fa   (plt.subplots 2 2 'figsize '(12.8 8.4) 'dpi 100))
(define fig  (car fa))
(define axes (cadr fa))
(define r0   (car axes))
(define r1   (cadr axes))

(let ((ax (list-ref r0 0)))
  (ax 'plot (dict-ref b-eg  'regret) 'lw 2.1 'label "eps-Greedy (0.1)")
  (ax 'plot (dict-ref b-ucb 'regret) 'lw 2.1 'label "UCB1")
  (ax 'plot (dict-ref b-ts  'regret) 'lw 2.1 'label "Thompson Sampling")
  (ax 'set-title! "1. 5-Armed Bandit — Cumulative Regret")
  (ax 'set-xlabel! "Pulls")
  (ax 'set-ylabel! "Cumulative Regret")
  (ax 'grid! #t)
  (ax 'legend 'loc 'upper-left))

(let ((ax (list-ref r0 1)))
  (ax 'plot (moving-avg r-q    12) 'lw 2.0 'label "Q-Learning")
  (ax 'plot (moving-avg r-s    12) 'lw 2.0 'label "SARSA")
  (ax 'plot (moving-avg r-es   12) 'lw 2.0 'label "Expected SARSA")
  (ax 'plot (moving-avg r-dyna 12) 'lw 2.2 'label "Dyna-Q (8 plan)")
  (ax 'set-title! "2. CliffWalking — Tabular RL (MA-12)")
  (ax 'set-xlabel! "Episode")
  (ax 'set-ylabel! "Episode Return")
  (ax 'grid! #t)
  (ax 'legend 'loc 'lower-right))

(let ((ax (list-ref r1 0)))
  (ax 'plot (moving-avg r-ppo 10) 'lw 2.2 'label "PPO (GAE + Clip)")
  (ax 'plot (moving-avg r-dqn 10) 'lw 2.2 'label "Double Dueling DQN")
  (ax 'plot (moving-avg r-a2c 10) 'lw 2.0 'label "A2C (GAE)")
  (ax 'set-title! "3. CartPole-v1 — Deep Discrete RL (MA-10)")
  (ax 'set-xlabel! "Episode")
  (ax 'set-ylabel! "Episode Return")
  (ax 'grid! #t)
  (ax 'legend 'loc 'upper-left))

(let ((ax (list-ref r1 1)))
  (ax 'plot (moving-avg r-sac  4) 'lw 2.2 'label "SAC (Auto-Alpha)")
  (ax 'plot (moving-avg r-td3  4) 'lw 2.2 'label "TD3 (Twin Delayed)")
  (ax 'plot (moving-avg r-ddpg 4) 'lw 2.0 'label "DDPG")
  (ax 'set-title! "4. Pendulum-v1 — Continuous Control (MA-4)")
  (ax 'set-xlabel! "Episode")
  (ax 'set-ylabel! "Episode Return")
  (ax 'grid! #t)
  (ax 'legend 'loc 'lower-right))

(fig 'suptitle! "LiTorch Reinforcement Learning Suite (`packages/rl` — Bandits, Tabular, Deep Discrete & Continuous)")

(if *smoke-test?*
    (begin
      (fig 'savefig "/tmp/rl_demo.png")
      (display "[rl_demo] Saved /tmp/rl_demo.png\n"))
    (fig 'show 'controls? #t 'block? #t))
