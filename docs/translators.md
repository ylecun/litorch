# Automatic Code Generation (DWIM) and LiTorch<->PyTorch Bidirectional Translator

LiTorch combines **LLM-powered automatic code generation** (`packages/dwim`) with a **deterministic bidirectional PyTorch ↔ LiTorch transpiler suite** (`packages/translate`, `scripts/torch2litorch.py`, `scripts/fx2litorch.py`, `scripts/litorch2torch`):

| Tool | Direction / Role | Engine | Requires Antigravity / LLM? | Best For |
|---|---|---|---|---|
| `packages/dwim` (`dwim` / `define-dwim`) | **Natural Language / Other Code → LiTorch** | Antigravity CLI (`agy -p`) or custom `*dwim-backend*` | **Yes** (`agy` or custom LLM) | Synthesizing LiTorch functions, `nnlib` `Module`s, and expressions at compile time with disk caching |
| `scripts/torch2litorch.py` | **PyTorch → LiTorch** | Local Python `ast` transpiler | **No (100% local & offline)** | Idiomatic PyTorch models, training loops, tensor math, losses, optimizers |
| `scripts/fx2litorch.py` | **PyTorch → LiTorch** | Local `torch.fx` symbolic trace + `.safetensors` | **No (100% local & offline)** | Complex `nn.Module` architectures with dynamic `__init__` logic + exact weights |
| `scripts/litorch2torch` (`packages/translate/litorch2torch.scm`) | **LiTorch → PyTorch** | Local LiTorch S-expr AST transpiler | **No (100% local & offline)** | Standalone PyTorch Python code from LiTorch `Module`s & training loops |
| `packages/translate` | **Both (in-REPL)** | Unified local Scheme API | **No (100% local & offline)** | Interactive `(torch->litorch ...)`, `(litorch->torch ...)`, `(eval-pytorch ...)` |

> **Note:** Only Part I (`dwim` / LLM synthesis) uses Antigravity (`agy`) or a custom LLM backend. All **LiTorch ↔ PyTorch translators** in Part II are purely deterministic AST / graph transpilers that run **100% locally and offline**—no Antigravity account, API key, or network access is required.

Both engines are also integrated into the **[LiTorch IDE Translator Window](ide.md#optional-translator-window-pythonpytorch-natural-language--other-languages--litorch)** (`Translate...` / `Ctrl+Shift+T`).

---

## Part I — Automatic Code Generation (`dwim`, `packages/dwim`)

**DWIM ("Do What I Mean")** is a compile-time macro system that synthesizes LiTorch Scheme code from plain-English descriptions, parses and normalizes the resulting S-expression (with automatic parse-error retry), compiles it **once** into native LiTorch VM bytecode, and caches the synthesized AST on disk (`.litorch_dwim_cache/`). Subsequent calls run at full native VM speed with zero LLM latency.

Because `dwim` injects the LiTorch language & `lib/nnlib` API reference (`*dwim-litorch-reference*`) plus live docstrings for any runtime symbols mentioned in your prompt, it generates idiomatic LiTorch Scheme + OOP + PyTorch code rather than generic Lisp.

### 1.1 Setup: Configuring `dwim` with Your Antigravity Account Credentials

`packages/dwim` invokes the local **Antigravity CLI (`agy`)** in non-interactive print mode (`agy -p ... --output-format text --disable-slash-commands`). You do **not** put plaintext tokens or API keys into `.scm` files—once you sign into `agy`, `dwim` (and the IDE's Translator window) automatically authenticate using your Antigravity account's saved OAuth session.

#### Step 1 — Ensure `agy` is on your `PATH`
Check that `agy` is installed and discoverable:
```bash
command -v agy || ls -l ~/.local/bin/agy
```
If `agy` is installed but not on your shell `PATH`, run `agy install` (which configures your shell profile) or point LiTorch directly at the binary:
```scheme
(set! *dwim-cmd* "/path/to/agy")
```
By default (`*dwim-cmd*` = `#f`), `dwim` automatically checks `$PATH` first and then `~/.local/bin/agy`.

#### Step 2 — Sign in to your Antigravity account
Authenticate `agy` with your Google / Antigravity account credentials:
```bash
# Desktop / local machine (opens browser OAuth sign-in)
agy login

# Remote / SSH / headless machine (prints a sign-in URL and prompts for the auth code)
agy login --no-browser
```

#### Step 3 — Verify authentication, quota, and model selection
Confirm your session is active and inspect the models enabled on your account:
```bash
agy login --status   # exits 0 if signed in, 1 otherwise
agy usage            # display account quota / usage
agy models           # list model IDs available to your account
```
Optionally pin a default model or reasoning effort in `~/.gemini/antigravity-cli/settings.json` (for all `agy` sessions) or inside LiTorch (for `dwim` only):
```scheme
(set! *dwim-model*  "<model-id-from-agy-models>")  ; #f uses your agy default model
(set! *dwim-effort* "low")                         ; "none" | "low" | "medium" | "high"
(set! *dwim-timeout* "60s")
```

#### Step 4 — Test end-to-end in LiTorch
```bash
./litorch -e '(println (dwim-expand "a function that returns the square of x"))'
```

#### Switching Accounts & Troubleshooting
- **Switch Antigravity accounts**: run `agy logout && agy login` (or `agy login --no-browser`).
- **`agy not found` error**: verify `command -v agy`, run `agy install`, or set `(set! *dwim-cmd* "/full/path/to/agy")`.
- **Authentication / session expired error**: run `agy login --status`; if signed out, re-authenticate with `agy login`.
- **Slow synthesis / timeout**: increase `(set! *dwim-timeout* "120s")` or lower `(set! *dwim-effort* "low")`.

---

### 1.2 Basic Usage

`packages/dwim` is loaded automatically in the prelude (or explicitly via `(import "dwim")`):

```scheme
;; 1. Inside a function body: synthesizes ONCE at define/compile time!
(define (fibo n)
  (dwim "return the n-th Fibonacci number using a loop, not recursion"))

(fibo 30)  ; => 832040  (runs directly as compiled VM bytecode)

;; 2. Shorthand `define-dwim`: defines the function AND attaches the spec as its docstring
(define-dwim (gcd-iter a b)
  "compute the greatest common divisor of a and b using Euclid's algorithm in a while loop")

(help gcd-iter)

;; 3. Synthesize a standalone expression, lambda, or PyTorch nnlib Module class
(dwim "list of all prime numbers under 30")

(import "nnlib")
(define LeNet5
  (dwim "a subclass of Module implementing the LeNet-5 architecture in LiTorch"))
```

#### Referring to Live Lisp Objects & Packages with Backticks (`` `name` ``)

Wrap any live Lisp identifier, dotted attribute, or package name in backticks inside your `dwim` prompt string to have LiTorch inspect it automatically and inject its live definition, metadata, or API into the synthesis prompt (including 1-character names and undocumented bindings):

```scheme
(import "dwim")
(define (f x) (* x x))

;; Refer to both an unimported package (`plot`) and a live function (`f`):
(dwim "using the `plot` package, plot function `f` on [-5, 5]")

;; Works with live tensors and imported module aliases too:
;; `xs` injects shape=(100), dtype=float32, min/max/mean;
;; `f` injects its live source `(define (f x) (* x x))`!
(define xs (tensor-linspace -5.0 5.0 100))
(dwim "using the `plot` package, plot function `f` evaluated on `xs`")
```

What backtick references resolve:
- **Functions & macros** (e.g. `` `f` ``): injects signature, live source code via `pretty-string`, and docstring.
- **Tensors** (e.g. `` `xs` ``): injects `shape`, `dtype`, `device`, `numel`, and min/max/mean stats.
- **Classes, instances & imported modules** (e.g. `` `plt` ``, `` `my-model` ``, `` `plt.plot` ``): injects fields, methods, or module exports.
- **Unimported packages/libraries** (e.g. `` `plot` ``, `` `nummath` ``): injects the `(import "...")` form, package description, and header quick-start API.
- **Cache-aware**: the resolved metadata is included in the DWIM cache key, so redefining `f` or changing `xs` automatically invalidates stale cached code.

### 1.3 Per-Call Options & Inspection API

Pass optional keyword arguments directly to `(dwim spec ...)` or `(define-dwim sig spec ...)`:

```scheme
(define (fast-sort xs)
  (dwim "sort numeric list xs in ascending order using mergesort"
        'fresh #t            ; bypass disk cache and re-synthesize
        'effort "medium"     ; override reasoning effort ("none"|"low"|"medium"|"high")
        'model "gemini-..."  ; override Antigravity model
        'timeout "90s"       ; override CLI timeout
        'verbose #f))        ; suppress generated-code printout
```

Inspect or manage synthesized code at any time from the REPL:

| Function | Description |
|---|---|
| `(dwim-expand spec [opts...])` | Synthesize and return the S-expression AST without evaluating it |
| `(dwim-last)` | Return the most recently synthesized AST |
| `(dwim-source 'name)` | Return the synthesized AST recorded for function `name` (also shown by `:p name`) |
| `(dwim-history)` | List all `(fn-label spec ast)` entries synthesized in this session |
| `(dwim-clear-cache!)` | Delete all cached synthesized `.scm` files in `*dwim-cache-dir*` |

### 1.4 Configuration Globals & Custom Backends

Customize `dwim` globally in your script, REPL, or startup file:

| Global Variable | Default | Purpose |
|---|---|---|
| `*dwim-cmd*` | `#f` | Path to `agy` executable (`#f` auto-discovers on `$PATH` or `~/.local/bin/agy`) |
| `*dwim-model*` | `#f` | Optional model override passed to `agy --model` (`#f` uses your `agy` default) |
| `*dwim-effort*` | `"low"` | Reasoning effort passed to `agy --effort` (`"none"`, `"low"`, `"medium"`, `"high"`) |
| `*dwim-timeout*` | `"60s"` | Timeout passed to `agy --print-timeout` |
| `*dwim-cache-dir*` | `".litorch_dwim_cache"` | Disk cache directory (`#f` disables caching) |
| `*dwim-verbose*` | `#t` | Print generated/cached Scheme code when synthesizing |
| `*dwim-extra-context*` | `""` | Extra library notes or conventions appended to every prompt |
| `*dwim-backend*` | `#f` | Custom `(lambda (prompt) -> code-string)` replacing `agy` |

To plug in an alternative LLM API (e.g., Gemini API, OpenAI, Anthropic, or a local Ollama server) instead of `agy`, override `*dwim-backend*`:

```scheme
(set! *dwim-backend*
  (lambda (prompt)
    ;; Call your preferred API/CLI with `prompt` and return a Scheme code string
    (let ((res (shell-exec ...)))
      (cadr res))))
```

Run the automated DWIM test suite (uses a deterministic mock `*dwim-backend*`):
```bash
./litorch tests/test_dwim.scm
```

---

## Part II — Bidirectional PyTorch ↔ LiTorch Translators

Unlike `dwim`, all bidirectional **PyTorch ↔ LiTorch** translators (`scripts/torch2litorch.py`, `scripts/fx2litorch.py`, `scripts/litorch2torch`, and `packages/translate`) are deterministic rule/AST/graph transpilers that run **completely locally and offline**. They do **not** require Antigravity (`agy`), an LLM, API keys, or an internet connection.

### 1. PyTorch → LiTorch (AST Transpiler)

#### CLI Usage
```bash
# Translate a Python file to stdout or a .scm file
python3 scripts/torch2litorch.py model.py -o model.scm

# Translate an inline PyTorch snippet
python3 scripts/torch2litorch.py -e '
import torch, torch.nn as nn, torch.nn.functional as F
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 4)
    def forward(self, x):
        return F.gelu(self.fc(x))
'
```

#### Supported Constructs
- **`nn.Module` subclasses**: automatically scans `__init__` for `self.<layer> = ...`, `self.<p> = nn.Parameter(...)`, and `self.register_buffer(...)` and generates `(fields ...)`, `(submodules)`, `(own-parameters)`, `(move-own-parameters! dev)`, and `(move-buffers! dev)`.
- **Layers & Criteria**: `Linear`, `Conv1d/2d/3d`, `ConvTranspose2d`, `BatchNorm1d/2d`, `LayerNorm`, `RMSNorm`, `GroupNorm`, `Embedding`, `Dropout`, `MaxPool1d/2d/3d`, `AvgPool1d/2d/3d`, `AdaptiveAvgPool2d`, `Sequential`, `ModuleList`, `MultiheadAttention`, `Flatten`, `Identity`, activations, and callable loss modules (`MSELoss`, `CrossEntropyLoss`, `L1Loss`, `SmoothL1Loss`, `NLLLoss`, `BCELoss`, `BCEWithLogitsLoss`, `KLDivLoss`).
- **Functional & Tensor Ops**: `F.*`, `torch.*` creation/math/reductions, `torch.linalg.*`, `torch.fft.*`, tensor methods (`.view`, `.reshape`, `.permute`, `.transpose`, `.flatten`, `.to`, `.backward`, `.item`, ...), and PyTorch-style bracket slicing `x[:, 1:4]` → `(x [:, 1:4])`.
- **Optimizers & Control Flow**: `optim.SGD`, `optim.Adam`, `optim.AdamW`, `with torch.no_grad():` → `(no-grad ...)`, `for i in range(...)` → `(for* ...)`, `while`, `if`/`elif`/`else`, list comprehensions, f-strings (including `{x:.4f}`), tuple unpacking, early `return`, `break`, and `try`/`except`.
- Only imports [`packages/py_compat`](../packages/py_compat/init.scm) when polymorphic Python helpers (`len`, `enumerate`, `zip`, `py-ref`, early `return`, callable `nn.*Loss`) are actually needed.

---

### 2. PyTorch → LiTorch (`torch.fx` Graph + Safetensors Export)

When a PyTorch `nn.Module` uses complex Python loops, config objects, or `nn.ModuleList` in `__init__`, `fx2litorch.py` traces the forward graph once via `torch.fx.symbolic_trace` and exports both a clean LiTorch `Module` class and a zero-dependency `.safetensors` checkpoint:

```bash
python3 scripts/fx2litorch.py my_model.py:build_model -o my_model.scm -w my_model.safetensors
```

Or from Python:
```python
from scripts.fx2litorch import export_fx_to_litorch

export_fx_to_litorch(
    model,
    out_scm="my_model.scm",
    out_safetensors="my_model.safetensors",
    class_name="MyNet",
)
```

Then load and run in LiTorch with bit-exact weights:
```scheme
(load "my_model.scm")
(define net (MyNet))
(net 'load-safetensors! "my_model.safetensors")
(net 'eval!)
(define y (no-grad (net x)))
```

---

### 3. LiTorch → PyTorch (Python)

#### CLI Usage
```bash
# Translate a LiTorch file to standalone PyTorch Python 3
./scripts/litorch2torch model.scm -o model.py

# Translate an inline LiTorch expression
./scripts/litorch2torch -e '(define x (tensor-randn (list 2 3))) (println (nn-relu x))'
```

#### Supported Constructs
- **`define-class` (`Module` subclasses)**: emits `class Foo(nn.Module):` with `super().__init__()`, `self.<field>` rewriting, automatic `nn.Parameter(...)` wrapping for trainable leaf tensors, and omits LiTorch-only plumbing hooks (`submodules`, `own-parameters`, `move-own-parameters!`, `move-buffers!`).
- **Modern LiTorch syntax**: dot-notation (`obj.method`, `(import "nnlib" as 'nn)` + `nn.Linear` / `nn.relu`), PyTorch-style bracket slicing `(x [0:2, 1:5])`, tensor arithmetic (`+ - * / // % ** @`), `no-grad` → `with torch.no_grad():`, `for` (inclusive) & `for*` (exclusive) → `range(...)`, `while`, `for-each`, `try`/`catch`, `assert`.
- **Scheme-to-Python lowering**:
  - Hoists expression-position `let` / `let*` / `begin` / `if` / `cond` / `no-grad` blocks cleanly into Python statements above the enclosing statement.
  - Lowers tail-recursive **named `let`** loops into Python `while True:` loops (no recursion limit issues).
  - Emits zero-dependency standalone Python files (`import torch`, `torch.nn as nn`, `torch.nn.functional as F`).

---

### 4. Interactive REPL Usage (`packages/translate`)

```scheme
(import "translate")

;; LiTorch -> PyTorch Python string
(display (litorch->torch "(define x (tensor-randn '(2 3))) (println (nn-gelu x))"))

;; PyTorch Python string -> LiTorch string
(display (torch->litorch "import torch\nx = torch.randn(2, 3)\nprint(x[:, 1:])\n"))

;; Translate & execute PyTorch code directly inside LiTorch!
(eval-pytorch "
import torch, torch.nn as nn
m = nn.Linear(4, 2)
print(m(torch.randn(3, 4)).shape)
")
```

---

### 5. Automated Verification & Round-Trip Tests

Run both the LiTorch unit tests and the cross-runtime numerical equivalence suite (verifying forward outputs, backward gradients, Adam updates, `torch.fx` export, and double round-trips between Python PyTorch and `./litorch` to `< 1e-5`):

```bash
make test-translate
# or directly:
./litorch tests/test_dwim.scm
./litorch tests/test_translate.scm
python3 scripts/test_translate_roundtrip.py
```

#### Current Boundaries
- **PyTorch → LiTorch**: Python generators (`yield`), metaclasses, decorators, and non-PyTorch libraries (`numpy`, `einops`, `PIL`, `transformers`) are outside core scope (use `dwim` or the IDE Translator's LLM mode for those).
- **LiTorch → PyTorch**: `define-native` / inline C++ (`c-inline`), `ffi-load-extension`, and LiTorch-specific C++ libraries (Qt 6 GUI, real-time audio/MIDI, CGAL, OpenCSG, MuJoCo) do not have direct PyTorch equivalents.

<!-- doc-nav -->
---

← Previous: [CWM Execution Tracing](tracing.md) · [Documentation Index](README.md) · Next: [LiTorch IDE](ide.md) →
