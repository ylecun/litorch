# Reinforcement Learning Suite (`packages/rl`)

`packages/rl` provides a complete, self-contained **Reinforcement Learning library** built natively on LiTorch, `lib/nnlib`, and PyTorch Autograd — spanning Dynamic Programming, Multi-Armed Bandits, Classic Tabular RL, Deep Discrete RL, Continuous-Control Off-Policy Deep RL, and Monte Carlo Tree Search.

```scheme
(import "rl" as 'rl)
```

Run the **interactive animated Qt 6 RL Studio** (live CartPole PPO & Double Dueling DQN, Pendulum SAC with torque arc, and CliffWalking Dyna-Q with live value heatmap & policy arrows):
```bash
./litorch examples/deep-learning/rl_gui_demo.scm
```

Or run the 4-panel static benchmark showcase (Bandits regret, CliffWalking tabular RL, CartPole-v1 Deep RL, and Pendulum-v1 Continuous Control):
```bash
./litorch examples/deep-learning/rl_demo.scm
```

---

## Complete Algorithm Reference

| Category | Algorithms & Classes |
| :--- | :--- |
| **Environments (Gymnasium-style)** | `GridWorldEnv` (+ CliffWalking), `FrozenLakeEnv`, `CartPoleEnv` (exact Gym CartPole-v1 ODE), `PendulumEnv` (exact Gym Pendulum-v1), `MountainCarEnv`, `BanditEnv` |
| **Experience & Rollout Buffers** | `ReplayBuffer` (uniform), `PrioritizedReplayBuffer` (PER w/ IS weights), `RolloutBuffer` (exact `GAE(lambda)` & MC returns) |
| **Dynamic Programming** | `value-iteration` (Bellman optimality), `policy-iteration` (exact `linalg-solve` evaluation) |
| **Multi-Armed Bandits** | `run-bandit-eps-greedy`, `run-bandit-ucb1`, `run-bandit-thompson` (Normal-Normal Bayesian posterior) |
| **Tabular Control** | `QLearningAgent`, `SARSAAgent` (+ `'expected? #t` Expected SARSA), `DoubleQLearningAgent`, `MonteCarloAgent` (First-Visit), `TDLambdaAgent` (`SARSA(lambda)` traces), `DynaQAgent` (model-based planning) |
| **Deep Discrete RL** | `DQNAgent` (standard, **Double DQN** `'double? #t`, **Dueling DQN** `'dueling? #t`), `REINFORCEAgent` (w/ value baseline & entropy), `A2CAgent` (GAE), `PPOAgent` (clipped surrogate, GAE, minibatches — **both Discrete & Continuous**!) |
| **Deep Continuous Control** | `DDPGAgent` (deterministic actor-critic), `TD3Agent` (clipped twin Q, target smoothing, delayed actor), `SACAgent` (squashed Gaussian w/ exact tanh Jacobian + automatic temperature `alpha` tuning) |
| **Model-Based Tree Search** | `MCTS` (UCB1 / AlphaZero PUCT planner with optional neural value/prior evaluator) |
| **Evaluation** | `evaluate-agent` (greedy multi-episode mean/min/max returns) |

---

## Quick Examples

### 1. PPO on CartPole-v1
```scheme
(import "rl" as 'rl)
(rl.rl-seed! 42)
(define env (rl.CartPoleEnv))
(define ppo (rl.PPOAgent 4 2 'lr 0.004 'clip-eps 0.2 'epochs 4))
(define rets (ppo 'train! env 100))
(display (rl.evaluate-agent ppo env 10))
```

### 2. Double Dueling DQN on CartPole-v1
```scheme
(define dqn (rl.DQNAgent 4 2 'double? #t 'dueling? #t 'hidden 64 'lr 0.002))
(dqn 'train! (rl.CartPoleEnv) 150)
```

### 3. Soft Actor-Critic (SAC) on Continuous Pendulum-v1
```scheme
(define env (rl.PendulumEnv))
(define sac (rl.SACAgent 3 1 'action-low -2.0 'action-high 2.0 'auto-alpha? #t 'lr 0.003))
(sac 'train! env 40 'warmup 200)
```

### 4. Exact Dynamic Programming (`value-iteration` & `policy-iteration`)
```scheme
(define vi (rl.value-iteration P R 'gamma 0.95))
(define pi (rl.policy-iteration P R 'gamma 0.95))
(dict-ref vi 'policy)
```

### 5. AlphaZero-Style MCTS
```scheme
(define planner (rl.MCTS step-fn legal-actions-fn 'c-puct 1.4 'gamma 0.95))
(define res (planner 'search root-state 200))
(dict-ref res 'action)
```

---

## Automated Tests

```bash
./litorch tests/test_rl.scm
```
