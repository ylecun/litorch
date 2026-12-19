# Lean 4 Bridge & Action-Conditioned Proof World Model (`packages/lean` & `packages/proof_world_model`)

LiTorch includes a persistent **Lean 4 interactive tactic bridge** and a **JEPA-style Action-Conditioned Proof World Model** for formal theorem proving, proof-state trajectory collection, and latent-space proof planning.

---

## 1. Setup

Build/install Lean 4 (self-contained in `.opt/elan`, or automatically reuses an existing system/`~/.elan` installation) and compile the native Lean 4 tactic JSON-RPC server (`build/lean_tactic_server`):

```bash
./scripts/setup_lean.sh
```

---

## 2. Interactive Lean 4 Proof MDP (`packages/lean`)

`packages/lean` talks to `build/lean_tactic_server` over a sub-millisecond persistent POSIX pipe. Every `ProofState` is an **immutable snapshot** of Lean's `(Core.State, Meta.State, Term.State, goals)`, enabling O(1) branching and backtracking, with full kernel checking (`Meta.check` + rejection of `sorry` and unassigned metavariables).

```scheme
(import "lean")

(define L  (LeanServer))
(println "Lean version:" (L 'ping))

(define s0 (L 'start "∀ a b : Nat, a + b = b + a"))
(define s1 (s0 'step "intro a b"))

;; Branch freely from the exact same `s1` state handle:
(define s2a (s1 'step "exact Nat.add_comm a b"))
(define s2b (s1 'step "omega"))

(println "Solved?" (s2a 'solved?) "| Proof:" (s2a 'tactic-history))
(L 'close!)
```

### Core API (`packages/lean`)
- `(LeanServer ['binary path] ['elan-home dir])` — spawns the persistent Lean 4 tactic server.
  - `(L 'ping)`, `(L 'start goal-str)`, `(L 'tactic state tactic-str)`, `(L 'clear!)`, `(L 'close!)`.
- `ProofState` methods: `'goals`, `'goal-text`, `'num-goals`, `'solved?`, `'valid?`, `'error`, `'depth`, `'step`, `'tactic-history`.
- `(lean-transition->jsonl episode step s0 tactic s1)` — formats kernel-verified transitions `(state_t, tactic, state_t1, valid, solved, num_goals)` into CWM-style JSONL.
- `(lean-best-first-search server goal tactics scorer ['max-expansions 48] ['max-depth 6] ['on-transition fn])` — Best-First proof search guided by any heuristic or neural world-model scorer.

---

## 3. JEPA Action-Conditioned Proof World Model (`packages/proof_world_model`)

`ProofWorldModel` (a `Module` subclass in `lib/nnlib`) learns proof-state transition dynamics in latent space:

- **Online State Encoder** $E_\theta(s_t) \to z_t \in \mathbb{R}^D$
- **EMA Target Encoder** $\bar{E}_{\bar{\theta}}(s_{t+1}) \to z_{t+1}^{\text{tgt}}$ (stop-grad JEPA target)
- **Action Encoder** $A_\theta(a_t) \to u_t \in \mathbb{R}^D$
- **Residual Latent Dynamics Predictor** $P_\theta(z_t, u_t) \to \hat{z}_{t+1} = z_t + \text{MLP}([z_t, u_t])$
- **World-Model Heads**: tactic validity $P(\text{valid} \mid z_t, u_t)$, QED probability $P(\text{solved} \mid z_t, u_t)$, and proof energy / distance-to-QED $E(\hat{z}_{t+1}) \ge 0$
- **Loss**: masked JEPA latent prediction MSE + VICReg variance anti-collapse regularizer + validity BCE + QED BCE + proof-energy MSE.

During search on **unseen theorems**, `(pwm 'score-action goal-text tactic)` imagines $\hat{z}_{t+1}$ in latent space and ranks candidate tactics before calling Lean's kernel.

---

## 4. Demo & Automated Tests

```bash
# Run automated Lean 4 bridge + Proof World Model tests:
./litorch tests/test_lean.scm

# Run end-to-end collection -> JEPA Proof World Model training -> held-out theorem evaluation:
./litorch examples/proof_world_model/proof_world_model_demo.scm
```

<!-- doc-nav -->
---

← Previous: [GOFAI Symbolic & Neuro-Symbolic](gofai.md) · [Documentation Index](README.md) · Next: [CWM Execution Tracing](tracing.md) →
