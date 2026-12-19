;; ============================================================================
;; packages/rl/init.scm — Reinforcement Learning Suite (`packages/rl`)
;; ============================================================================
;;
;; Complete RL library built natively on LiTorch & `lib/nnlib`:
;;   - Environments & Buffers : `GridWorldEnv`, `FrozenLakeEnv`, `CartPoleEnv`,
;;                              `PendulumEnv`, `MountainCarEnv`, `BanditEnv`,
;;                              `ReplayBuffer`, `PrioritizedReplayBuffer`, `RolloutBuffer` (GAE)
;;   - Dynamic Programming    : `value-iteration`, `policy-iteration`
;;   - Multi-Armed Bandits    : `run-bandit-eps-greedy`, `run-bandit-ucb1`, `run-bandit-thompson`
;;   - Tabular RL             : `QLearningAgent`, `SARSAAgent` (+ Expected SARSA),
;;                              `DoubleQLearningAgent`, `MonteCarloAgent`,
;;                              `TDLambdaAgent`, `DynaQAgent`
;;   - Deep Discrete RL       : `DQNAgent` (Double + Dueling), `REINFORCEAgent`,
;;                              `A2CAgent`, `PPOAgent` (Discrete & Continuous!)
;;   - Deep Continuous RL     : `DDPGAgent`, `TD3Agent`, `SACAgent` (auto-alpha)
;;   - Tree Search Planning   : `MCTS` (UCB1 / AlphaZero PUCT)
;;   - Evaluation             : `evaluate-agent`
;;
;; Quick start:
;;   (import "rl" as 'rl)
;;   (define env (rl.CartPoleEnv))
;;   (define ppo (rl.PPOAgent 4 2 'lr 0.004 'clip-eps 0.2))
;;   (define rets (ppo 'train! env 100))
;;   (rl.evaluate-agent ppo env 10)

(define __doc__ "Complete Reinforcement Learning package for LiTorch: Gymnasium-style classic/tabular/continuous environments, Replay/PER/GAE buffers, Value & Policy Iteration, Bandits (eps-greedy, UCB1, Thompson), Tabular RL (Q-Learning, SARSA, Expected SARSA, Double-Q, Monte Carlo, TD(lambda), Dyna-Q), Deep Discrete RL (Double/Dueling DQN, REINFORCE, A2C, PPO), Continuous Control (DDPG, TD3, SAC w/ auto-alpha), and AlphaZero-style MCTS.")

(load "envs.scm")
(load "tabular.scm")
(load "deep_discrete.scm")
(load "deep_continuous.scm")
