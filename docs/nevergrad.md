# Zeroth-Order Optimization Suite (`packages/nevergrad`)

`packages/nevergrad` brings **Meta / Facebook Nevergrad's gradient-free (black-box / derivative-free) optimization framework** to LiTorch — complete with the **Ask-and-Tell** API, rich **mixed continuous/log/bounded/discrete/categorical parameterization**, **15 derivative-free algorithms** (including Hansen's full **CMA-ES**, **DiagonalCMA**, **TwoPointsDE**, **PSO**, **SPSA**, **TBPSA**, **Gaussian Process Bayesian Optimization**, and the **`NGOpt` automatic wizard**), **constraint handling**, **parallel `WorkerPool` batching**, and **BBOB benchmarks**.

```scheme
(import "nevergrad" as 'ng)
```

Run the visual multi-optimizer benchmark & hyperparameter tuning showcase:
```bash
./litorch examples/applied-math/nevergrad_demo.scm
```

---

## Side-by-Side: Python Nevergrad vs. LiTorch (`packages/nevergrad`)

| Python (`import nevergrad as ng`) | LiTorch (`(import "nevergrad" as 'ng)`) |
| :--- | :--- |
| `p = ng.p.Array(shape=(5,), lower=-2, upper=2)` | `(define p (ng.Array '(5) 'lower -2.0 'upper 2.0))` |
| `ng.p.Scalar(lower=0, upper=10).set_integer_casting()` | `(ng.Scalar 'lower 0 'upper 10 'integer? #t)` |
| `ng.p.Log(lower=1e-4, upper=1e-1)` | `(ng.Log 'lower 1e-4 'upper 1e-1)` |
| `ng.p.Choice(["relu", "gelu", "tanh"])` | `(ng.Choice '("relu" "gelu" "tanh"))` |
| `ng.p.TransitionChoice([32, 64, 128, 256])` | `(ng.TransitionChoice '(32 64 128 256))` |
| `ng.p.Instrumentation(lr=..., act=...)` | `(ng.Instrumentation 'lr ... 'act ...)` |
| `opt = ng.optimizers.NGOpt(parametrization=p, budget=200)` | `(define opt (ng.NGOpt p 'budget 200))` |
| `x = opt.ask(); opt.tell(x, loss)` | `(define x (opt 'ask)) (opt 'tell x loss)` |
| `rec = opt.minimize(fn)` | `(define rec (opt 'minimize fn))` |
| `best = opt.provide_recommendation().value` | `(define best ((opt 'provide-recommendation) 'value))` |
| `opt.tell(x, loss, [c1, c2])` (constraints `<= 0`) | `(opt 'tell x loss (list c1 c2))` |

---

## Included Optimizers (`(ng.optimizers)`)

| Optimizer | Paradigm | Best For |
| :--- | :--- | :--- |
| **`NGOpt`** | Automatic Meta-Wizard | Default choice — picks optimal solver from dimension, budget, discreteness, bounds & noise |
| **`CMA`** | Hansen's full CMA-ES (`linalg-eigh`) | Ill-conditioned / non-separable continuous problems ($D \le 40$) |
| **`DiagonalCMA`** | $O(D)$ Separable CMA-ES | High-dimensional continuous optimization ($D = 50\text{--}1000+$) |
| **`OnePlusOne`** | $(1+1)$-ES + 1/5th rule (`'gaussian`/`'cauchy`/`'fast-ga`) | Fast baseline, discrete & mixed-integer spaces |
| **`DE` / `TwoPointsDE`** | Differential Evolution | Rugged, multimodal, bounded & mixed landscapes |
| **`PSO`** | Clerc-Kennedy Particle Swarm | Continuous multimodal global search |
| **`SPSA`** | 2-eval Rademacher gradient + Adam | Very high-dimensional or noisy black-box neural/RL policies |
| **`TBPSA`** | Test-Based Population-Size Adaptation | **Noisy** black-box objectives (recommends population mean!) |
| **`BayesOpt`** | GP (`Matérn-5/2`) + EI / UCB acquisition | Expensive black-box objectives & HPO with small budget (15–80 evals) |
| **`NelderMead`** | Adaptive Simplex | Low-dimensional smooth derivative-free problems |
| **`Powell`** | Conjugate Directions | Derivative-free smooth valleys |
| **`HaltonSearch`** | Quasi-Monte Carlo Halton sequence | Low-discrepancy one-shot parallel exploration |
| **`LHSSearch`** | Latin Hypercube Sampling | Stratified parallel experimental design |
| **`RandomSearch`** | Isotropic Gaussian baseline | Comparison baseline |

---

## Quick Examples

### 1. Ask-and-Tell Mixed Hyperparameter Optimization
```scheme
(import "nevergrad" as 'ng)

(define space (ng.Instrumentation
                'lr     (ng.Log 'lower 1e-4 'upper 1e-1)
                'hidden (ng.TransitionChoice '(32 64 128 256))
                'act    (ng.Choice '("relu" "gelu" "tanh"))
                'layers (ng.Scalar 'lower 1 'upper 6 'integer? #t)))

(define opt (ng.NGOpt space 'budget 60 'seed 42))
(for* (_ 0 60)
  (let* ((cand (opt 'ask))
         (cfg  (cand 'value))   ; dict with 'lr, 'hidden, 'act, 'layers!
         (loss (my-val-loss cfg)))
    (opt 'tell cand loss)))

(define best-cfg ((opt 'provide-recommendation) 'value))
```

### 2. Constrained Black-Box Optimization (`c_i(x) <= 0`)
```scheme
(define opt (ng.TwoPointsDE (ng.Array '(2) 'lower -3.0 'upper 3.0) 'budget 300))
(define rec
  (opt 'minimize
    (lambda (x)
      (let* ((xs (x '->list)) (a (car xs)) (b (cadr xs))
             (loss (+ (* (- a 2.0) (- a 2.0)) (* (- b 2.0) (- b 2.0))))
             (c1   (- (+ (* a a) (* b b)) 1.0)))  ; constraint: a^2 + b^2 <= 1
        (cons loss (list c1))))
    'constrained? #t))
```

### 3. Head-to-Head Optimizer Benchmark
```scheme
(define res (ng.benchmark-optimizers ng.bench-ellipsoid (ng.Array '(6))
              '(NGOpt CMA DiagonalCMA TwoPointsDE PSO SPSA Powell RandomSearch)
              'budget 350 'seed 42))
(display (ng.benchmark-report res))
```

### 4. Parallel Multi-Worker Optimization (`lib/remote.scm`)
```scheme
(import "remote")
(define pool (WorkerPool 4))
(pool 'broadcast '(define (obj x) (tensor-sum (* x x))))
(define opt (ng.CMA (ng.Array '(8)) 'budget 200 'num-workers 4))
(define rec (opt 'minimize-parallel 'obj pool))
(pool 'close)
```

---

## Automated Tests

```bash
./litorch tests/test_nevergrad.scm
```
