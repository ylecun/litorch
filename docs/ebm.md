# Energy-Based Models (EBM) Tutorial (`lib/nnlib/ebm.scm`)

An **Energy-Based Model (EBM)** captures dependencies between variables by associating a scalar **energy** $E_\theta(x, y) \in \mathbb{R}$ with every configuration of observed inputs $x$ and candidate variables $y$ (LeCun et al., 2006, *A Tutorial on Energy-Based Learning*). Low energy means high compatibility; high energy means incompatibility.

Rather than forcing a model to compute a single deterministic mapping $y = f(x)$, an EBM predicts by **inference-by-search** — finding a $y^*$ that minimizes the energy:

$$\hat{y} = \arg\min_{y \in \mathcal{Y}} E_\theta(x, y)$$

This single abstraction naturally handles **multi-modal continuous outputs**, **discrete structured prediction**, **metric learning**, **latent-variable models**, **safety-constrained planning**, and serves as the foundation for LiTorch's **[JEPA](jepa.md)**, **[Diffusion & Flow Matching](diffusion.md)**, and **[Fixed-Point Dynamics](fixedpoint.md)** packages.

---

## 1. Architecture Symbolism & Core Idea

Throughout this tutorial, EBM architectures are drawn using four standard symbols:

- **Filled circle** — an **observed variable** (the known input $x$, or a ground-truth target $y$ during training).
- **Hollow circle** — an **unobserved variable** (the target $y$ being searched for at inference time, or a latent variable $z$).
- **NAND-like D-shape** — a **deterministic function module** (neural network, encoder, predictor, or decoder), with inputs entering the flat side and outputs leaving the rounded side.
- **Rectangle** — a **cost / energy module** producing a scalar energy (or regularizer) value.

![EBM Architecture Symbolism and Training vs. Inference](assets/ebm-legend.svg)

At **training time**, both $x$ and $y$ are observed (filled circles), and training shapes the energy surface $E_\theta(x, y)$ so that observed pairs receive low energy while incompatible pairs receive higher energy. At **inference time**, $x$ is observed (filled) while $y$ is unobserved (hollow), and an **inferencer** searches over $y$ to minimize $E_\theta(x, y)$.

---

## 2. The LiTorch EBM Stack (`Cost`, `EBM`, `Inferencer`, `EBMLoss`)

LiTorch separates an EBM system into four clean, composable abstractions in [`lib/nnlib/cost.scm`](../lib/nnlib/cost.scm) and [`lib/nnlib/ebm.scm`](../lib/nnlib/ebm.scm):

1. **`Cost` (`< Module`)**: Any scalar-valued compatibility module `(cost a b) -> [B]` that declares `(cost 'input-specs)` — specifying whether each input is `'continuous` or `'discrete` and whether gradients are available (`'grad?`). Built-in costs include `MSECost`, `L1Cost`, `SmoothL1Cost`, `CosineCost`, `CrossEntropyCost`, `DiscreteCost`, `FunctionalCost`, and `CompositeCost`.
2. **`EBM` (`< Cost`)**: A `Cost` equipped with polymorphic **inference-by-search** via `(ebm 'infer x ...)` and `(ebm 'infer-info x ...)`. Inspecting `(ebm 'input-specs)` and optional `constraints`, an `EBM` automatically picks an admissible solver (`LBFGSInfer` when continuous and differentiable, `CEMInfer` when non-differentiable, `DiscreteInfer` when discrete).
3. **`Inferencer` (`< Module`)**: A standalone optimization or sampling container (`LBFGSInfer`, `CGInfer`, `GDInfer`, `AdamInfer`, `LangevinInfer`, `CEMInfer`, `NevergradInfer`, `DiscreteInfer`, `ConstrainedInfer`) that can be bound to an EBM or passed polymorphically at inference time.
4. **`EBMLoss` (`< Module`)**: A training objective wrapping an `EBM` (`DirectEnergyLoss`, `PerceptronLoss`, `HingeLoss`, `LogLoss`, `ContrastiveLoss`, `GibbsNLLLoss`, `ContrastiveDivergenceLoss`), directly compatible with `nnlib`'s `Trainer`.

![Core LiTorch EBM Architectures](assets/ebm-architectures.svg)

### Example 1 — Defining a Custom Classification `EBM` with Exhaustive Search

Notice that for a plain quadratic regressor $E(x, y) = \frac{1}{2}\|\text{net}(x) - y\|^2$ (`RegressorEBM`), inference is trivial — the unique minimum is simply $\hat{y} = \text{net}(x)$, so no search algorithm is needed.

The simplest setting where inference genuinely performs search is **classification** over a finite set of classes $\mathcal{Y} = \{0, 1, \dots, K-1\}$: evaluate $E_\theta(x, y)$ for every candidate class and pick the minimum via **exhaustive search**. Below we subclass `EBM` with a feature encoder `net`, learnable class prototypes `protos`, and `MSECost`, and declare `y` as `'discrete` in `specs` so `(clf 'infer x)` automatically selects `DiscreteInfer`:

```scheme
(import "nnlib")
(torch-manual-seed! 42)

;; Custom EBM subclass for K-class classification via prototype energy:
;;   E(x, y) = 0.5 * || net(x) - prototype(y) ||^2,   y in {0, 1, ..., K-1}
(define-class ClassifierEBM (EBM)
  (fields net protos (cost (MSECost)) num-classes)
  (constructor (in-dim feat-dim k)
    (setq net         (Sequential (Linear in-dim 32) (SiLU) (Linear 32 feat-dim))
          protos      (Embedding k feat-dim)
          num-classes k
          ;; Declare y as discrete over {0, ..., k-1} so EBM auto-selects DiscreteInfer
          specs       (list (make-input-spec 'x 'continuous #t)
                            (make-input-spec 'y 'discrete #f
                              'candidates (let lp ((i 0) (acc '()))
                                            (if (>= i k) (reverse acc) (lp (+ i 1) (cons i acc))))))))
  (method (submodules) (list net protos cost))
  (method (energy x y)
    (cost (net x) (protos y))))

(define clf  (ClassifierEBM 4 8 4))
(define x    (tensor-randn '(3 4)))

;; Exhaustive search over all 4 classes: y* = argmin_{y in {0,1,2,3}} E(x, y)
;; Because `input-specs` declares y as discrete, `infer` picks `DiscreteInfer` automatically!
(define info (clf 'infer-info x))
(println "Predicted classes y*:"      (tensor->list (dict-ref info 'y)))        ; => (2 0 2)
(println "Minimum energies:"          (tensor->list (dict-ref info 'energy)))   ; => (0.392 5.092 3.933)
(println "All class energies [B, K]:" (tensor->list (dict-ref info 'energies)))
```

In Section 4 below we train this same discrete joint-embedding pattern end-to-end with `GibbsNLLLoss`; when the output space is continuous and multi-modal (Section 3) or constrained (Section 8), inference switches to continuous optimization (`GDInfer`, `LBFGSInfer`, `CEMInfer`, or `ConstrainedInfer`).

---

## 3. Multi-Modal Continuous Prediction (Unit Circle $x^2 + y^2 = 1$)

Consider predicting $y$ from $x$ on the unit circle $x^2 + y^2 = 1$. For any $x \in (-1, 1)$, there are **two equally valid answers**: $y = +\sqrt{1 - x^2}$ and $y = -\sqrt{1 - x^2}$. A deterministic MSE regressor collapses to their average $y = 0$, which does not even lie on the circle.

An EBM (`MLPEBM`) assigns low energy to **both** modes, and gradient-based inference (`GDInfer`) converges to whichever mode lies in the basin of attraction of `y-init`:

```scheme
(import "nnlib")
(torch-manual-seed! 42)

;; 1. Direct neural compatibility EBM: E(x, y) = MLP(concat(x, y))
(define circle-ebm
  (MLPEBM (Sequential (Linear 2 48) (SiLU) (Linear 48 48) (SiLU) (Linear 48 1))))

;; 2. Langevin MCMC sampler for negative mining + Contrastive Divergence loss
(define sampler
  (LangevinInfer circle-ebm
    'steps 20 'step-size 0.15 'noise-std 0.02
    'y-shape '(1) 'y-min -2.5 'y-max 2.5))
(define cd-loss
  (ContrastiveDivergenceLoss circle-ebm sampler
    'from-pos? #t 'init-noise 0.6 'reg 0.05))

;; 3. Train on points sampled from x^2 + y^2 = 1
(define theta  ((tensor-rand '(300 1)) 'mul (* 2.0 3.141592653589793)))
(define loader (DataLoader (theta 'cos) (theta 'sin) 'batch-size 64 'shuffle #t))
(define tr     (Trainer cd-loss 'loss-fn 'model-loss 'optimizer "Adam" 'lr 0.008 'device 'cpu 'log-every #f))
(tr 'fit! loader 35)

;; 4. Infer BOTH modes at x = 0.6 (true modes: +0.8 and -0.8)
(define solver (GDInfer circle-ebm 'steps 50 'step-size 0.1 'y-shape '(1) 'y-min -2.5 'y-max 2.5))
(define x-q    (tensor '((0.6) (0.6))))
(define y-init (tensor '((0.3) (-0.3))))
(define y-star (solver 'infer x-q 'y-init y-init))

(println "Inferred modes at x=0.6:" (tensor->list (y-star 'flatten)))
;; => (0.806... -0.865...)   (true +/-0.8)
```

Running this model in LiTorch carves a deep circular low-energy valley around $x^2 + y^2 = 1$ with a clean double-well 1D slice at $x_0 = 0.6$:

![Learned 2D EBM Energy Landscape on the Unit Circle and 1D Double-Well Slice](assets/ebm-circle-landscape.svg)

To watch the 2D energy valley form **live** and click anywhere on the heatmap to trigger interactive `GDInfer` trajectories, run the bundled Qt 6 demo — or run the minimal headless continuous tour comparing `MLPEBM`, a bottleneck `AutoEncoderEBM`, and `SiameseEBM` across 5 inferencers and contrastive vs. non-contrastive losses:

```bash
./litorch examples/deep-learning/ebm_demo.scm                  # interactive Qt 6 energy landscape
./litorch examples/deep-learning/ebm_continuous_tutorial.scm   # minimal headless didactic tour
```

---

## 4. Discrete Inference & Gibbs Probabilities (`JointEmbeddingEBM`)

When the candidate set $\mathcal{Y} = \{y_1, \dots, y_K\}$ is finite, `DiscreteInfer` evaluates $E(x, y_k)$ over all $K$ candidates exactly — providing `infer` ($\arg\min_k E(x, y_k)$), Boltzmann/Gibbs probabilities

$$P(y_k \mid x) = \frac{\exp(-\beta E(x, y_k))}{\sum_{j=1}^K \exp(-\beta E(x, y_j))}$$

and the free energy $F_\beta(x) = -\frac{1}{\beta}\log\sum_{j=1}^K \exp(-\beta E(x, y_j))$. Pairing `DiscreteInfer` with `GibbsNLLLoss` trains exact probabilistic classification as an EBM:

```scheme
(import "nnlib")
(torch-manual-seed! 42)

;; Three 2D Gaussian clusters
(define c0 (((tensor-randn '(50 2)) 'mul 0.3) 'add (tensor '(-2.0 -1.5))))
(define c1 (((tensor-randn '(50 2)) 'mul 0.3) 'add (tensor '( 2.0 -1.5))))
(define c2 (((tensor-randn '(50 2)) 'mul 0.3) 'add (tensor '( 0.0  2.0))))
(define X  (tensor-cat (list c0 c1 c2) 0))
(define Y  (tensor-cat (list (tensor-zeros '(50) 'dtype 'int64)
                             (tensor-ones  '(50) 'dtype 'int64)
                             (tensor-full  '(50) 2 'dtype 'int64)) 0))

;; Asymmetric Joint-Embedding EBM: E(x, y) = MSE(net-x(x), Embedding(y))
(define enc-x  (Sequential (Linear 2 16) (ReLU) (Linear 16 8)))
(define enc-y  (Embedding 3 8))
(define je-ebm (JointEmbeddingEBM enc-x enc-y (MSECost)))

;; Exact discrete search + Gibbs NLL training
(define disc (DiscreteInfer je-ebm '(0 1 2) 'beta 1.0))
(define nll  (GibbsNLLLoss disc))
((Trainer nll 'loss-fn 'model-loss 'optimizer "Adam" 'lr 0.03 'device 'cpu 'log-every #f)
 'fit! (DataLoader X Y 'batch-size 32 'shuffle #t) 25)

(define preds (disc 'infer X))
(println "Accuracy:" (* 100.0 ((((preds 'eq Y) 'to 'float32) 'mean) 'item)) "%") ; => 100.0 %
(println "Gibbs P(y|x):" (tensor->list (disc 'gibbs-probs (tensor '((-2.0 -1.5) (2.0 -1.5))))))
(println "Free energy at origin:" ((disc 'free-energy (tensor '((0.0 0.0))) 1.0) 'item))
```

---

## 5. Siamese Metric Learning (`SiameseEBM` & `ContrastiveLoss`)

When $x$ and $y$ share the same input domain (e.g. pairs of images, patches, or feature vectors), `SiameseEBM` shares a single encoder across both branches: $E_\theta(x, y) = C(f_\theta(x), f_\theta(y))$. Trained with the Hadsell–Chopra–LeCun **`ContrastiveLoss`**:

$$\mathcal{L}(x, y^+, y^-) = E_\theta(x, y^+) + \max\!\big(0,\; m - E_\theta(x, y^-)\big)^2$$

matching pairs are pulled toward zero energy while mismatched pairs are pushed beyond margin $m$:

```scheme
(import "nnlib")
(torch-manual-seed! 42)

(define enc   (Sequential (Linear 4 16) (SiLU) (Linear 16 4)))
(define siam  (SiameseEBM enc (MSECost)))
(define closs (ContrastiveLoss siam 'margin 2.0 'squared? #t))
(define opt   (optim-adam (siam 'parameters) 0.02))

(define anchor (tensor-randn '(32 4)))
(define pos    (anchor 'add ((tensor-randn '(32 4)) 'mul 0.1)))
(define neg    (tensor-randn '(32 4)))

(for* (step 0 40)
  (optim-zero-grad! opt)
  (define l (closs anchor pos neg))
  (l 'backward!)
  (optim-step! opt))

(no-grad
  (println "E(pos)=" (((siam 'energy anchor pos) 'mean) 'item)
           " E(neg)=" (((siam 'energy anchor neg) 'mean) 'item)))
;; => E(pos)= 0.026   E(neg)= 7.681
```

---

## 6. Latent-Variable EBMs (`MinEBM`, `FreeEnergyEBM`, and JEPA)

Often $y$ depends not only on $x$ but also on an **unobserved latent variable** $z$ (shown as a hollow circle) that captures unknown factors such as pose, branch choice, or future actions. Eliminating $z$ yields a free energy $F(x, y)$ in one of two ways:

- **Zero-temperature minimization (`MinEBM`):** $F(x, y) = \min_{z \in \mathcal{Z}} E(x, y, z)$
- **Finite-temperature marginalization (`FreeEnergyEBM`):** $F_\beta(x, y) = -\frac{1}{\beta} \log \sum_{z \in \mathcal{Z}} \exp\!\big(-\beta E(x, y, z)\big)$

Because both `MinEBM` and `FreeEnergyEBM` are themselves subclasses of `EBM`, they plug directly into any outer `Inferencer`, `SumEBM`, or `EBMLoss`. Moving the prediction cost from input space $y$ into an abstract representation space $s_y = \text{Enc}_y(y)$ gives the **Joint-Embedding Predictive Architecture (JEPA)** (`packages/jepa`):

![Latent-Variable EBMs (MinEBM / FreeEnergyEBM) and JEPA](assets/ebm-latent-variable.svg)

### Example 5 — Composing `MinEBM` and `FreeEnergyEBM`

Here a latent sign $z \in \{-1, +1\}$ selects the upper or lower semicircle $y = z\sqrt{1 - x^2}$:

```scheme
(import "nnlib")

(define inner
  (FunctionalEBM
    (lambda (x y z)
      (let* ((rad  ((tensor-maximum (((x 'mul x) 'neg) 'add 1.0) (tensor 0.0)) 'sqrt))
             (pred (rad 'mul z))
             (diff (y 'sub pred)))
        (((diff 'mul diff) 'sum -1) 'mul 0.5)))))

(define z-cands  (list (tensor '(-1.0)) (tensor '(1.0))))
(define min-ebm  (MinEBM inner (DiscreteInfer inner z-cands)))
(define free-ebm (FreeEnergyEBM inner z-cands 'beta 5.0))

(define x (tensor '((0.6) (0.6))))
(define y (tensor '((0.8) (0.0))))

(println "Optimal latent z*:"  (tensor->list (min-ebm  'infer-latent x y))) ; => ((1.0) (-1.0))
(println "MinEBM F(x, y):"     (tensor->list (min-ebm  'energy x y)))       ; => (0.0 0.32)
(println "FreeEnergy F_beta:"  (tensor->list (free-ebm 'energy x y)))       ; => (-0.0003 0.181)
```

---

## 7. Training EBMs: Preventing Collapse

Because an EBM can trivially make $E_\theta(x, y) = 0$ everywhere ("collapse"), every EBM training method falls into one of two families:

1. **Contrastive methods** explicitly pull down $E(x, y^+)$ at observed points and push up $E(x, y^-)$ at negative or solver-mined points.
2. **Regularized / architectural methods** restrict the volume of low-energy space directly (via latent bottlenecks, sparsity, or covariance/variance regularizers such as VICReg / SVReg in [`packages/jepa`](jepa.md)), avoiding explicit negative sampling.

![Contrastive vs. Regularized EBM Training](assets/ebm-training-methods.svg)

### Reference: Built-In `EBMLoss` Modules

Every loss class in `lib/nnlib/ebm.scm` wraps an `EBM` (and optionally a `'neg-infer` `Inferencer` to mine hard negatives automatically):

| Loss Module | Functional Helper | Formula | Typical Use |
| :--- | :--- | :--- | :--- |
| `(DirectEnergyLoss ebm)` | `ebm-energy-loss` | $E(x, y)$ | Architectural / regularized EBMs (`RegressorEBM`, bottlenecks, JEPA) |
| `(PerceptronLoss ebm ['neg-infer ...])` | `ebm-perceptron-loss` | $E(x, y^+) - E(x, y^-)$ | Structured prediction with argmin negative mining |
| `(HingeLoss ebm ['margin 1.0] ['neg-infer ...])` | `ebm-hinge-loss` | $\max(0,\; m + E^+ - E^-)$ | Margin-based structured & ranking EBMs (alias `MarginLoss`) |
| `(LogLoss ebm ['beta 1.0] ['neg-infer ...])` | `ebm-log-loss` | $\frac{1}{\beta}\log(1 + e^{\beta(E^+ - E^-)})$ | Smooth softplus margin loss |
| `(ContrastiveLoss ebm ['margin 1.0] ['squared? #f])` | `ebm-contrastive-loss` | $E^+ + \max(0,\; m - E^-)^p$ | Siamese metric learning (DrLIM) |
| `(GibbsNLLLoss disc-or-ebm [cands] ['beta 1.0])` | `ebm-nll-loss` | $E(x, y) + \frac{1}{\beta}\log\sum_{y'} e^{-\beta E(x,y')}$ | Exact probabilistic classification over finite candidates |
| `(ContrastiveDivergenceLoss ebm sampler ...)` | `ebm-cd-loss` | $E^+ - E^- + \lambda((E^+)^2 + (E^-)^2)$ | Continuous multi-modal EBMs with `LangevinInfer` or `GDInfer` |

---

## 8. Additive Composition & Constrained Inference (`SumEBM` & `ConstrainedInfer`)

One of the strongest advantages of the EBM formalism is **compositional inference**: you can combine independent energy terms additively with `SumEBM`:

$$E(x, y) = \sum_i w_i E_i(x, y)$$

In probabilistic terms, a `SumEBM` is an **unnormalized log-domain factor graph**: under the Gibbs correspondence $P(y \mid x) \propto \exp\!\big(-\beta \sum_i w_i E_i(x, y)\big) = \prod_i \exp\!\big(-\beta w_i E_i(x, y)\big)$, each component `EBM` $E_i$ acts as a log-factor (clique potential), and summing energies corresponds to multiplying factors — without ever needing to compute a normalization constant $Z(x)$.

On top of any `EBM` or `SumEBM`, you can attach hard safety guardrails (`BoxConstraint`, `NormConstraint`, `ForbiddenZoneConstraint`, `FunctionalConstraint`, `CompositeConstraints`) solved via Augmented Lagrangian (`ConstrainedInfer`) — wrapping **any** inner `Inferencer`:

![Polymorphic and Constrained EBM Inference](assets/ebm-constrained-inference.svg)

### Reference: Built-In `Inferencer` Containers

| Inferencer | Target Space | Needs $\nabla_y E$? | Best For |
| :--- | :--- | :---: | :--- |
| `LBFGSInfer` | Continuous | Yes | Default for smooth differentiable EBMs (fast quasi-Newton convergence) |
| `CGInfer` | Continuous | Yes | Smooth high-dimensional landscapes (Polak–Ribière conjugate gradient) |
| `GDInfer` | Continuous | Yes | Simple GD / momentum / projected GD; supports `'create-graph? #t` for bilevel unrolling |
| `AdamInfer` | Continuous | Yes | Stiff or ill-conditioned energy landscapes |
| `LangevinInfer` | Continuous | Yes | SGLD MCMC sampling and Contrastive Divergence negative mining |
| `CEMInfer` | Continuous | No | Derivative-free planning / non-differentiable costs or simulators |
| `NevergradInfer` | Continuous / Mixed | No | Black-box derivative-free optimization (via `litorch-math` `nevergrad`) |
| `DiscreteInfer` | Finite discrete | No | Exact argmin, Gibbs probabilities, and free energy over candidate sets |
| `ConstrainedInfer` | Any (wraps inner) | Depends on inner | Augmented Lagrangian optimization subject to $g_i(x, y) \le 0$ and $h_j(x, y) = 0$ |

### Example 6 — Goal-Reaching `SumEBM` with Obstacle-Avoidance Constraints

Minimize a weighted sum of goal distance and effort while staying inside $[-2, 2]^2$ **and** outside a forbidden circular obstacle centered at $(0.8, 0.0)$ of radius $0.6$:

```scheme
(import "nnlib")

;; Composite energy: goal attraction + small quadratic effort regularizer
(define goal-ebm  (FunctionalEBM (lambda (goal y)  ((((y 'sub goal) 'pow 2.0) 'sum -1) 'mul 0.5))))
(define reg-ebm   (FunctionalEBM (lambda (_goal y) (((y 'pow 2.0) 'sum -1) 'mul 0.05))))
(define total-ebm (SumEBM (list (list 1.0 goal-ebm) (list 1.0 reg-ebm))))

;; Safety guardrails: box [-2, 2]^2 AND keep-out zone ||y - (0.8, 0)|| >= 0.6
(define safety
  (CompositeConstraints
    (BoxConstraint 'pos -2.0 2.0)
    (ForbiddenZoneConstraint 'pos '(0.8 0.0) 0.6)))

;; Solve via Augmented Lagrangian wrapping LBFGSInfer
(define solver
  (ConstrainedInfer total-ebm safety (LBFGSInfer 'steps 20) 'outer-steps 8 'rho 4.0))

(define info (solver 'infer-info (tensor '((1.0 0.0))) 'y-init (tensor '((0.0 0.4)))))
(println "Feasible y*:" (tensor->list (dict-ref info 'y))
         " feasible?:"  (dict-ref info 'feasible?)
         " violation:"  (dict-ref info 'violation))
;; => Feasible y*: ((1.3996 0.0))  feasible?: #t  violation: 0.00044
```

Because the requested goal $(1.0, 0.0)$ lies inside the forbidden circle around $(0.8, 0.0)$, `ConstrainedInfer` finds the lowest-energy feasible point right on the safe boundary at $(1.40, 0.00)$.

---

## 9. Where EBMs Go Next in LiTorch

LiTorch's `EBM < Cost` abstraction is the shared root of three specialized deep learning packages:

- **[JEPA, XP-JEPA, CTP-JEPA & Hierarchical JEPA (`packages/jepa`)](jepa.md)** — Regularized latent-variable EBMs predicting in representation space (`JEPAbase`, `RolloutJEPA`, `CTPJEPA`, `XPJEPA`, `SiameseJEPA`, `DistilJEPA`, `HierarchicalJEPA`) with SVReg/Slow-SVReg anti-collapse and safety-constrained action planning.
- **[Diffusion, Score-Based, Flow Matching & DAE (`packages/diffusion`)](diffusion.md)** — `VectorFieldEBM < EBM` models that learn the negative energy gradient vector field $-\nabla_x E(x)$ directly (`EnergyGradientEBM`, `DenoisingAutoencoder`, `ScoreModel`, `DDPM`, `EDMDiffusion`, `FlowMatching`, `ConsistencyModel`).
- **[Implicit Fixed-Point Dynamics, RBP & DEQ (`packages/fixedpoint`)](fixedpoint.md)** — Implicit fixed-point layers (`AlmeidaPinedaRNN`, `DEQLayer`, `MonotoneDEQ`, `AttractorMemory`, `EnergyFixedPoint`) differentiating through equilibrium points in $O(1)$ memory.
