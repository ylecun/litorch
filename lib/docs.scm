;; LiTorch Built-in Online Documentation Registry
;; Loaded automatically at startup to power (help symb) and (apropos "pattern").

;; ==================== Top-Level Help Topics ====================

(set-doc! 'language
  "LiTorch Scheme Language Overview:
  Lexical binding, first-class closures, proper tail-call optimization (TCO),
  macros, quasiquote, vectors, dicts, and try/catch error handling.
  Key forms: define, lambda, let, let*, letrec, set!, setq, if, cond, case,
             do, for, for*, while, repeat, begin, quote, quasiquote, define-macro, try.
  Try: (help define), (help for), (help while), (help setq), (apropos \"list\")")

(set-doc! 'oop
  "LiTorch Object / Class System:
  Define classes with single inheritance, per-instance field defaults,
  constructors, multi-level super, implicit self field access via setq,
  and callable objects via the 'call method.
  Key forms & builtins: define-class, define-method, new, make, field,
  set-field!, is-a?, subclass?, class-of, class-fields, class-methods.
  Try: (help define-class), (help setq), (help is-a?)")

(set-doc! 'compiler
  "LiTorch Two-Tier Compiler (Bytecode VM + Lush-Style C++17 Transpiler):
  Tier 1 — Automatic Bytecode Compiler & Direct-Threaded Stack VM:
    Every lambda, define, and OOP method automatically compiles to bytecode
    with lexical slots, fused local superinstructions, and named-let jump loops.
    Inspect compiled bytecode with (disassemble proc).
  Tier 2 — Lush-Style Native C++17 Transpiler (lib/compiler.scm):
    Compile statically typed Lisp functions directly to native machine code
    via g++ -O3 -march=native with content-hashed caching in *native-cache-dir*.
    Supports int64, int32, float64, float32, bool, void, string, pointer,
    typed pointers (f32*, f64*, i64*), zero-copy PyTorch tensor kernels, and
    inline C++ escape hatches via (c-inline \"...\").
  Key forms: disassemble, define-native, define-native-module, c-inline,
             c-source, c-source-string, *native-cache-dir*, *native-verbose*.
  Try: (help define-native), (help define-native-module), (help c-inline),
       (help c-source), (help disassemble)")

(set-doc! 'ffi
  "LiTorch C & C++ Foreign Function Interface (FFI) & Lush-Style C Transpiler:
  - Dynamic C calls via dlopen + libffi (ffi-open, ffi-fn, ffi-callback, ffi-alloc).
  - Native C++17 extensions via include/litorch_ffi.hpp (ffi-load-extension).
  - Lush-style inline C++ transpiler: define-native, define-native-module, c-source.
  Try: (help define-native), (help ffi-fn), (help ffi-callback), (help ffi-load-extension)")

(set-doc! 'gui
  "LiTorch Qt 6 OOP GUI Toolkit (packages/gui + build/liblitorch_qt.so):
  Load via `(import \"gui\")`. Automatically installs a non-blocking
  REPL event hook so windows stay live and clickable while you type!
  Classes: Application, Window, Widget, VBox, HBox, Grid, Label, Button,
           LineEdit, TextEdit, CheckBox, Slider, SpinBox, ProgressBar,
           ComboBox, Canvas, PlotCanvas, Image, Sprite, Timer.
  Try: (import \"gui\") then (help Window), (help Canvas), or (help Sprite)")

(set-doc! 'gl3d
  "LiTorch 3D Graphics Library (`litorch-cad`, install via `./lipip install gl3d`):
  Load via `(import \"gl3d\")`. Hardware-accelerated Qt 6 QOpenGLWidget + OpenGL 3.3 Core.
  Viewport Class:  Scene3D (inherits Widget; mouse Orbit/Pan/Zoom, Blinn-Phong & custom GLSL,
                   add-mesh!, add-surface!, add-points!, add-lines!, add-grid!, add-axes!,
                   update-vertices!, set-transform!, set-matrix!, set-texture!, set-shader!,
                   set-uniform!, set-wireframe!, ->tensor, save!)
  Meshes & .obj:   mesh-cube, mesh-plane, mesh-sphere, mesh-cylinder, mesh-torus,
                   mesh-surface, mesh-load-obj, mesh-grid, mesh-axes, gl3d-colormap
  Transforms:      mat4-identity, mat4-translate, mat4-scale, mat4-rotate-x/y/z, mat4-mul
  See https://github.com/ylecun/litorch-cad/blob/main/packages/gl3d/README.md")

(set-doc! 'mujoco
  "LiTorch MuJoCo Physics & Robotics Interface (`litorch-sim`, install via `./lipip install mujoco`):
  Load via `(import \"mujoco\")`.
  Classes:         MjModel (MJCF/URDF/.mjb/inline XML loading, info, names, ctrl-range, geoms),
                   MjSim (reset!, step!, forward!, inverse!, qpos/qvel/ctrl/sensordata tensors,
                          xpos/xmat/site-pos/body-pos, jac-body, jac-site, mass-matrix,
                          qfrc-bias, contacts, transition-fd for LQR, get-state/set-state!),
                   MjViewer (Qt 6 + OpenGL 3.3 Core 3D renderer: sync!, set-orbit!, ->tensor, save!)
  See https://github.com/ylecun/litorch-sim/blob/main/packages/mujoco/README.md")

(set-doc! 'image
  "LiTorch Tensor Image Processing Library (lib/image.scm):
  Load via `(import \"image\")`. Works uniformly on [H,W], [C,H,W], and [N,C,H,W] tensors on CPU/XPU.
  I/O & Display:   img-load, img-save!, img-show, img-make-grid, img-to-float, img-to-uint8
  Color Spaces:    img-rgb->gray, img-gray->rgb, img-rgba->rgb, img-rgb->hsv, img-hsv->rgb, img-rgb->yuv, img-yuv->rgb, img-rgb->lab
  Tone & Hist:     img-brightness, img-contrast, img-gamma, img-saturation, img-hue, img-equalize, img-otsu-threshold
  Geometric/Warp:  img-resize, img-crop, img-pad, img-hflip, img-vflip, img-rot90, img-rotate, img-affine, img-warp-perspective
  Filtering:       img-convolve, img-gaussian-blur, img-box-blur, img-sharpen, img-unsharp-mask, img-median-blur, img-bilateral-filter
  Edges/Features:  img-sobel, img-scharr, img-laplacian, img-dog, img-canny, img-harris-corners, img-gaussian-pyramid
  Morphology:      img-dilate, img-erode, img-open, img-close, img-morph-gradient, img-tophat, img-blackhat
  Frequency (FFT): img-fft2, img-ifft2, img-fft-magnitude, img-fft-lowpass, img-fft-highpass, img-fft-bandpass
  Metrics/Noise:   img-mse, img-psnr, img-ssim, img-add-gaussian-noise, img-add-salt-pepper-noise")

(set-doc! 'audio
  "LiTorch Audio & Speech DSP Library (lib/audio.scm):
  Load via `(import \"audio\")`.
  I/O & Synth:     audio-load, audio-save!, audio-play, audio-record, audio-input-devices, audio-capture-start/read/alive?/stop!, audio-sine, audio-chirp, audio-sawtooth, audio-pulse-train, audio-resample
  Filters:         audio-lfilter, audio-filtfilt, audio-fir-lowpass/highpass/bandpass, audio-fir-filter, audio-biquad-*, audio-lowpass/highpass/bandpass/notch/peaking-eq, audio-freqz
  Transforms:      audio-stft, audio-istft, audio-mel-spectrogram, audio-mfcc, audio-cqt-time (Time-Domain CQT), audio-icqt-time
  Cepstrum:        audio-real-cepstrum, audio-power-cepstrum, audio-complex-cepstrum, audio-cepstral-lifter, audio-cepstral-envelope, audio-cepstral-pitch
  LPC:             audio-autocorr, audio-lpc, audio-lpc-residual, audio-lpc-synthesize, audio-lpc-spectrum, audio-lpc-formants
  Pitch & PSOLA:   audio-yin-pitch, audio-pitch-track, audio-pitch-marks, audio-psola, audio-phase-vocoder, audio-time-stretch, audio-pitch-shift
  Effects:         audio-delay, audio-reverb, audio-compressor")

(set-doc! 'jepa
  "LiTorch Principled JEPA, XP-JEPA, CTP-JEPA & Hierarchical JEPA Library (`packages/jepa`):
  Import via `(import \"jepa\" as 'jepa)`.
  State & Specs:   State (5D [B,T,C,H,W] multi-modal + shared period), make-input-spec
  Cost & Safety:   Cost (input-specs: continuous/discrete & grad?), StateMSECost, StateL1Cost,
                   StateSmoothL1Cost, StateCosineCost, StateFunctionalCost, StateDiscreteCost,
                   CompositeCost, Constraints, BoxConstraint, NormConstraint, ForbiddenZoneConstraint
  Modules:         StateEncoder (temporal/spatial strides, min/max-window), MLPStateEncoder,
                   ConvStateEncoder, MultiModalStateEncoder, StatePredictor (min-context, causal),
                   MLPStatePredictor, GatedResidualStatePredictor (arXiv:2611.35007 Eq. 3),
                   CausalTransformerStatePredictor, CausalGRUStatePredictor, CausalConvStatePredictor
  Inference:       JEPAbase (< EBM), RolloutJEPA (< JEPAbase), LBFGSInfer, CGInfer, AdamInfer,
                   GDInfer, CEMInfer, NevergradInfer, DiscreteInfer, ConstrainedInfer (ALM)
  Training:        XPJEPA (< JEPAbase), SiameseJEPA, DistilJEPA (DINO/I-JEPA/V-JEPA),
                   CTPJEPA (< RolloutJEPA, exact diminishing-window rollouts), HierarchicalJEPA
  Losses:          svreg-loss, slowness-loss, slow-svreg-loss (arXiv:2611.35007), vicreg-loss,
                   sigreg-loss, barlow-twins-loss, state-info-max-loss (4 spatial modes),
                   xp-infonce-loss, xp-contrastive-energy-loss, state-aux-regularizer
  Diagnostics:     ridge-probe-r2, roc-auc-score, distance-rank-correlation, knn-overlap,
                   trajectory-jaggedness, participation-ratio, effective-rank, evaluate-world-model")

(set-doc! 'sat
  "LiTorch Industrial-Style CDCL SAT, MaxSAT & Constraint Encoding Suite (`litorch-math`, install via `./lipip install sat`):
  Import via `(import \"sat\" as 'sat)`.
  Core CDCL:       CDCLSolver (2-watched literals, 1-UIP learning, minimization, VSIDS heap,
                   phase saving, Luby restarts, push!/pop!, assumptions, unsat-core, all-models),
                   sat-solve, sat-verify, sat-seed!
  Symbolic/CNF:    SatModel (Tseitin formula compiler, at-most-one!, exactly-one!, at-most-k!,
                   at-least-k!, exactly-k!, pb-le!, pb-ge!, pb-eq!), formula-solve, tautology?,
                   entails?, parse-dimacs-cnf, load-dimacs-cnf, write-dimacs-cnf, parse-dimacs-wcnf
  MaxSAT & SLS:    maxsat-solve (Core-Guided WPM1/Fu-Malik), MaxSATModel, walksat, probsat,
                   tensor-maxsat-search (PyTorch parallel batched MaxSAT)
  Encodings:       solve-n-queens, solve-sudoku, solve-graph-coloring, solve-latin-square,
                   pigeonhole-cnf, random-ksat-cnf
  See https://github.com/ylecun/litorch-math/blob/main/packages/sat/README.md")

(set-doc! 'combopt
  "LiTorch Combinatorial Optimization Suite (`litorch-math`, install via `./lipip install combopt`):
  Import via `(import \"combopt\" as 'co)`.
  LP & MILP:       lp-solve (Two-Phase Simplex + Bland), milp-solve (Branch-and-Bound + Gomory cuts),
                   MILPModel (OOP DSL with continuous/integer/binary variables)
  QUBO & Ising:    QUBO (OOP builder & penalty gadgets), qubo->ising, ising->qubo, qubo-energy,
                   qubo-exact, qubo-simulated-annealing (PyTorch batched), qubo-parallel-tempering,
                   qubo-tabu-search, qubo-soft-relax (PyTorch autograd), maxcut-sdp (Goemans-Williamson)
  Classic Exact:   hungarian-solve (O(n^3)), knapsack-01, knapsack-unbounded, knapsack-bounded,
                   bin-packing (FFD/BFD/Exact), tsp-distance-matrix, tsp-tour-length,
                   tsp-solve (Held-Karp/B&B/2-Opt/Or-Opt/ILS/SA/ACO), cvrp-solve,
                   exact-cover-solve (Knuth Algorithm X), set-cover-solve (Greedy/Exact/MILP)
  Graph & Sched:   max-cut, min-vertex-cover, max-independent-set, max-clique, min-graph-coloring,
                   makespan-schedule (LPT/SA/MILP), job-shop-solve (SA & exact SAT)
  Metaheuristics:  simulated-annealing, tabu-search, genetic-algorithm (binary/permutation/custom),
                   large-neighborhood-search, multi-start-local-search, combopt-seed!
  See https://github.com/ylecun/litorch-math/blob/main/packages/combopt/README.md")

(set-doc! 'gc
  "LiTorch Reference-Counted Garbage Collector:
  Immediate deterministic O(1) destruction for non-cyclic objects (including
  PyTorch tensors), iterative free worklist (stack-safe on deep lists), and
  a Bacon-Rajan cycle collector for recursive closures and circular structures.
  Functions: gc-stats, rc-count, gc-collect-cycles,
             gc-set-auto-cycle!, gc-set-cycle-threshold!.
  Try: (help gc-stats), (help rc-count), (help gc-collect-cycles)")

;; ==================== Special Forms ====================

(set-doc! 'help
  "(help [symb | Class method | \"keyword\"])
Display online documentation in the REPL.
  (help)                  — Show help overview and topics
  (help symb)             — Show doc for function, macro, class, special form, or variable
  (help Class method)     — Show doc for a method on a class, instance, or tensor
  (help \"keyword\")        — Search symbols and docstrings matching keyword")

(set-doc! 'protect!
  "(protect! 'sym ...)
Mark one or more symbols as protected in the global (or current module) environment so
`define`, `define-macro`, `define-class`, `set!`, and `setq` raise an error instead of
accidentally overwriting them. All core language keywords, builtins, and startup macros
(such as `if`, `while`, `for`, `for*`, `repeat`, `+`, `car`, `load`, `import`, `tensor`, ...)
are protected automatically at startup. See also: unprotect!, protected?, protected-symbols, define-constant.")

(set-doc! 'unprotect!
  "(unprotect! 'sym ...)
Remove write-protection from one or more symbols so they can be intentionally redefined or
mutated. Hardwired core syntax keywords (`if`, `define`, `set!`, `lambda`, `let`, etc.)
cannot be unprotected. See also: protect!, protected?, protected-symbols.")

(set-doc! 'protected?
  "(protected? 'sym)
Return `#t` if `sym` is currently protected against redefinition/mutation, `#f` otherwise.")

(set-doc! 'protected-symbols
  "(protected-symbols)
Return a sorted list of all protected symbols in the global (or current module) environment.")

(set-doc! 'doc
  "(doc symb) or (doc Class method)
Return the docstring of symb or Class.method as a string, or () if undocumented.")

(set-doc! 'set-doc!
  "(set-doc! 'symb \"docstring\") or (set-doc! obj \"docstring\")
Attach or update online documentation for a symbol, function, macro, primitive, or class.")

(set-doc! 'apropos
  "(apropos \"pattern\")
Search all defined symbols and documentation entries matching pattern (case-insensitive).")

(set-doc! 'disassemble
  "(disassemble proc)
Print the compiled bytecode disassembly of a VM-compiled procedure.")

(set-doc! 'object-info
  "(object-info obj)
Return a reflection `#dict` describing any LiTorch object (kind, type, source AST, params, fields, methods, upvalues, etc.).")

(set-doc! 'break
  "(break [msg ...])
Pause execution and enter an interactive debugger REPL (`break[N]>`) inside the
current lexical context (params, `let` locals, upvalues, and OOP `self` fields).
Also triggered anytime during execution by pressing Ctrl-C (SIGINT).
Commands inside break REPL:
  <expr>            Evaluate Scheme expression in the current frame (`set!`/`setq` write back!)
  :c / :cont        Resume execution (or press Ctrl-D)
  (continue [val])  Resume execution, returning `val` from `(break)`
  :a / :abort       Abort current computation (or `(abort)`)
  :l / :locals      Show local variables, upvalues, and `self` fields
  :bt / :where      Show live call stack backtrace
  :up / :down       Move up/down call stack frames (`:frame N` jumps directly)
  :help             Show debugger commands")

(set-doc! 'continue
  "(continue [val])
Resume execution from an active `(break)` / Ctrl-C debugger REPL, optionally returning `val` from `(break)`.")

(set-doc! 'abort
  "(abort [msg])
Abort the current computation from a `(break)` REPL, unwinding past `try`/`catch` back to the top-level REPL.")

(set-doc! 'define
  "(define sym expr [\"docstring\"])
(define (name args... [. rest]) [\"docstring\"] body...)
Define a lexical binding or procedure in the current scope.
An optional docstring string literal is automatically attached for (help name).")

(set-doc! 'lambda
  "(lambda formals [\"docstring\"] body...)
Create a lexical closure capturing the enclosing environment.
Formals may be (a b), variadic args, or dotted (a b . rest). Alias: λ.")

(set-doc! 'set!
  "(set! sym expr)
Mutate the nearest enclosing lexical binding (or self field inside a method).
Returns #<void>. Throws an error if sym is unbound.")

(set-doc! 'setq
  "(setq sym1 expr1 [sym2 expr2 ...])
Sequentially evaluate and assign one or more (symbol expr) pairs to existing
lexical bindings or implicit self fields inside methods. Returns the last value.")

(set-doc! 'let
  "(let ((var init) ...) body...)
(let loop ((var init) ...) body...)
Parallel local lexical bindings (all inits evaluated in outer scope).
Named let binds loop recursively and invokes it with proper tail-call optimization.")

(set-doc! 'let*
  "(let* ((var init) ...) body...)
Sequential local lexical bindings; each init sees earlier bindings.")

(set-doc! 'letrec
  "(letrec ((var init) ...) body...)
Mutually recursive local lexical bindings (e.g. mutually recursive closures).")

(set-doc! 'if
  "(if test consequent [alternate])
Evaluate consequent if test is truthy (anything except #f), else alternate.")

(set-doc! 'cond
  "(cond (test expr...) (test => proc) (else expr...))
Multi-branch conditional. Evaluates clauses in order until one is truthy.")

(set-doc! 'case
  "(case key ((d1 d2 ...) expr...) (else expr...))
Evaluate key and match against quoted datum lists using equal?.")

(set-doc! 'and "(and expr ...) — Short-circuiting logical conjunction.")
(set-doc! 'or  "(or expr ...) — Short-circuiting logical disjunction.")
(set-doc! 'when "(when test body...) — Execute body... if test is truthy.")
(set-doc! 'unless "(unless test body...) — Execute body... if test is #f.")
(set-doc! 'begin "(begin expr ...) — Evaluate expressions sequentially, returning the last.")
(set-doc! 'do "(do ((var init [step]) ...) (test result...) body...) — R5RS iteration loop.")
(set-doc! 'quote "(quote datum) or 'datum — Return datum unevaluated.")
(set-doc! 'quasiquote "(quasiquote template) or `template — Template supporting ,unquote and ,@unquote-splicing.")
(set-doc! 'define-macro
  "(define-macro (name args...) [\"docstring\"] body...)
Define a Lisp macro receiving unevaluated syntax arguments and returning an expanded form.")
(set-doc! 'try
  "(try expr (catch err-sym handler-body...))
Evaluate expr; if any runtime or PyTorch error occurs, bind err-sym to the error message string and run handler-body.")

(set-doc! 'define-class
  "(define-class Name (Super) [\"docstring\"]
  (fields f1 (f2 default-expr) ...)
  (constructor formals [\"docstring\"] body...)
  (method (mname args...) [\"docstring\"] body...))
Define a class with optional single inheritance. Inside constructors and methods,
self, super, and declared fields (via direct reads and setq) are in lexical scope.")

(set-doc! 'define-method
  "(define-method (ClassName method-name args...) [\"docstring\"] body...)
Add or override a method on an existing class with implicit self, super, and direct field scope.")

;; ==================== Core Builtins ====================

(set-doc! '+ "(+ x ...) — Sum of numbers (exact int if all arguments are integers).")
(set-doc! '- "(- x [y ...]) — Negate x, or subtract y... from x.")
(set-doc! '* "(* x ...) — Product of numbers.")
(set-doc! '/ "(/ x [y ...]) — Reciprocal of x, or divide x by y....")
(set-doc! 'modulo "(modulo a b) — Floored integer remainder.")
(set-doc! 'quotient "(quotient a b) — Truncated integer quotient.")
(set-doc! 'remainder "(remainder a b) — C-style integer remainder.")
(set-doc! 'eq? "(eq? a b) — Pointer / immediate identity test.")
(set-doc! 'eqv? "(eqv? a b) — Value identity test.")
(set-doc! 'equal? "(equal? a b) — Deep structural equality (cycle-safe; uses torch::equal on tensors).")
(set-doc! 'cons "(cons a d) — Construct a mutable pair (a . d).")
(set-doc! 'car "(car pair) — Return the first element of pair.")
(set-doc! 'cdr "(cdr pair) — Return the tail of pair.")
(set-doc! 'list "(list x ...) — Construct a proper list.")
(set-doc! 'length "(length lst) — Return the number of elements in a proper list.")
(set-doc! 'append "(append l1 ... tail) — Concatenate lists.")
(set-doc! 'reverse "(reverse lst) — Return a new list with elements in reverse order.")
(set-doc! 'range "(range [start] end [step]) — Return list of integers from start to end.")
(set-doc! 'apply "(apply proc arg1 ... arg-list) — Call proc with unpacked arguments.")
(set-doc! 'map "(map proc l1 [l2 ...]) — Apply proc elementwise across list(s).")
(set-doc! 'for-each "(for-each proc l1 [l2 ...]) — Apply proc elementwise for side effects.")
(set-doc! 'filter "(filter pred lst) — Return elements of lst where pred is truthy.")
(set-doc! 'fold-left "(fold-left proc init lst) — Left fold: (proc (proc init x1) x2 ...). Aliases: foldl, reduce.")
(set-doc! 'reduce "(reduce proc init lst) — Alias for fold-left: (proc (proc init x1) x2 ...).")
(set-doc! 'fold-right "(fold-right proc init lst) — Right fold: (proc x1 (proc x2 ... init)).")
(set-doc! 'make-dict "(make-dict k1 v1 ...) — Create a mutable hash map keyed by typed values (symbols, strings, numbers, booleans, chars, or objects).")
(set-doc! 'dict-ref "(dict-ref d key [default]) — Look up key in dictionary d.")
(set-doc! 'dict-set! "(dict-set! d key val) — Set key to val in dictionary d.")
(set-doc! 'format "(format fmt args...) — Format string (~a display, ~s repr, ~% newline, ~~ literal ~).")
(set-doc! 'load
  "(load \"path\")
Load and evaluate a Scheme file in the global environment (defined in lib/prelude.scm).
Search order:
  1. Current working directory (.)
  2. Directory of the file currently being loaded
  3. Directories in `*load-path*` (defaults to `lib`, its subdirectories such as `lib/nnlib`, and `LITORCH_PATH`)
Automatically appends `.scm` if omitted. See also: *load-path*, resolve-load-path, add-load-path!, addpath, libload, import.")
(set-doc! 'eval "(eval expr [env]) — Evaluate an S-expression datum.")
(set-doc! 'time-ms "(time-ms) — Monotonic steady clock time in milliseconds.")
(set-doc! 'send "(send obj 'method args...) — Dispatch message to an instance, tensor, or optimizer.")

;; ==================== OOP Builtins ====================

(set-doc! 'new "(new Class args...) — Instantiate Class (equivalent to (Class args...)).")
(set-doc! 'make "(make Class args...) — Instantiate Class (alias for new).")
(set-doc! 'class? "(class? x) — Return #t if x is a class.")
(set-doc! 'instance? "(instance? x) — Return #t if x is a class instance.")
(set-doc! 'is-a? "(is-a? obj Class) — Return #t if obj is an instance of Class or any subclass.")
(set-doc! 'subclass? "(subclass? Sub Super) — Return #t if Sub is Super or inherits from Super.")
(set-doc! 'class-of "(class-of obj) — Return the class of instance obj.")
(set-doc! 'class-name "(class-name Class) — Return Class's name as a symbol.")
(set-doc! 'class-parent "(class-parent Class) — Return superclass of Class or ().")
(set-doc! 'class-fields "(class-fields Class) — Return all declared field names (inherited + own).")
(set-doc! 'class-methods "(class-methods Class) — Return all method names (inherited + own).")
(set-doc! 'field "(field obj 'name) — Read field 'name from instance obj.")
(set-doc! 'set-field! "(set-field! obj 'name val) — Set field 'name on instance obj.")
(set-doc! 'has-field? "(has-field? obj 'name) — Return #t if obj has field 'name.")
(set-doc! 'responds-to? "(responds-to? obj 'method) — Return #t if obj responds to 'method.")
(set-doc! 'class-add-method! "(class-add-method! Class 'name (lambda (self ...) ...)) — Attach method dynamically.")

;; ==================== GC Builtins ====================

(set-doc! 'gc-stats
  "(gc-stats)
Return a dict of live reference-counting GC statistics:
total-allocs, total-frees, live-objects, peak-live-objects,
cycle-collections, cycles-freed, purple-count, auto-cycle-collect, cycle-threshold.")
(set-doc! 'rc-count
  "(rc-count obj)
Return the exact reference count of heap object obj (0 for immediate values).")
(set-doc! 'gc-collect-cycles
  "(gc-collect-cycles)
Run the synchronous Bacon-Rajan cycle collector and return the number of cyclic objects freed.")
(set-doc! 'gc-set-auto-cycle!
  "(gc-set-auto-cycle! bool)
Enable (#t) or disable (#f) automatic cycle collection for strict O(1) refcounting.")
(set-doc! 'gc-set-cycle-threshold!
  "(gc-set-cycle-threshold! n)
Set the purple-buffer threshold (default 4096) for automatic cycle collection.")

;; ==================== FFI Builtins ====================

(set-doc! 'ffi-open "(ffi-open [path]) — dlopen a shared library (or current process if omitted/#f).")
(set-doc! 'ffi-sym "(ffi-sym lib \"name\") — Resolve symbol pointer via dlsym.")
(set-doc! 'ffi-fn
  "(ffi-fn lib \"name\" ret-type '(arg-type ...))
Bind a C function via libffi. Types: void, bool, int8..int64, uint8..uint64,
int, long, size_t, float, double, string, pointer.")
(set-doc! 'ffi-fn-variadic
  "(ffi-fn-variadic lib \"name\" ret-type '(fixed-arg-type ...))
Bind a variadic C function (e.g., snprintf); extra argument types are inferred at call time.")
(set-doc! 'ffi-callback
  "(ffi-callback ret-type '(arg-type ...) proc)
Wrap a Scheme closure as a native C function pointer via libffi closures.")
(set-doc! 'ffi-alloc "(ffi-alloc bytes) — Allocate zeroed C memory with deterministic refcounted free.")
(set-doc! 'ffi-free "(ffi-free ptr) — Explicitly free a pointer early and set it to null.")
(set-doc! 'ffi-peek "(ffi-peek ptr type [byte-offset]) — Read typed C value from raw pointer.")
(set-doc! 'ffi-poke! "(ffi-poke! ptr type val [byte-offset]) — Write typed C value to raw pointer.")
(set-doc! 'ffi-ptr-add "(ffi-ptr-add ptr byte-offset) — Return offset pointer.")
(set-doc! 'ffi-string "(ffi-string ptr) — Read null-terminated C string into a Scheme string.")
(set-doc! 'ffi-c-string "(ffi-c-string str) — Allocate refcounted mutable null-terminated C string copy.")
(set-doc! 'ffi-load-extension
  "(ffi-load-extension \"path.so\")
Load a native C++ extension shared library exporting `extern \"C\" void litorch_init(EnvObj*)`.")

;; ==================== Native Compiler & System Helpers ====================

(set-doc! 'c-inline
  "(c-inline \"c++ code\")
Lush-style inline C/C++17 escape hatch inside `define-native` / `define-native-module`.
- Variable naming: Scheme param/local `foo-bar` is bound in C++ as `v_foo_bar`
  (`-` -> `_`, `?` -> `_p`, `!` -> `_bang`); sibling module fns are `lt_fn_<name>`.
- Position: statement position emits `<code>;`, expression position emits `(<code>)`,
  return position emits `return (<code>);` (use `[&]() -> RetType { ... }()` for multi-statement returns).
- Headers: includes `<cmath>`, `<cstdint>`, `<algorithm>`, `<cstdio>`, `<string>`, `<vector>`,
  `litorch::LispError`, and full `<torch/torch.h>` whenever `tensor` is used.
- Inspect generated C++ with `(c-source fn-name)`.
Example:
  (define-native (popcount64 (x int64) -> int64)
    (c-inline \"__builtin_popcountll(static_cast<unsigned long long>(v_x))\"))")
(set-doc! '*native-cache-dir*
  "Directory where `define-native` stores content-hashed generated `.cpp` and compiled `.so` artifacts (default: \"build/native_cache\").")
(set-doc! '*native-verbose*
  "When `#t`, `define-native` prints a notice whenever a cache miss triggers native/GPU compilation (default: `#f`).")
(set-doc! '*gpu-codegen*
  "Controls automatic GPU fused kernel compilation in `sym`, `dl_opt`, and `ad_compile`.
Values: `'auto` (default — use CUDA, Metal/MPS, or Intel XPU/SYCL when both device and toolchain are available),
`'cuda`, `'mps`, `'xpu`, or `'off` / `#f` (disable GPU kernel compilation).")
(set-doc! 'gpu-codegen-backends
  "(gpu-codegen-backends) — Return list of available native GPU JIT backends on this host (subset of `'(cuda mps xpu)`).")
(set-doc! 'gpu-codegen-active-backend
  "(gpu-codegen-active-backend) — Return the currently active GPU codegen backend (`'cuda`, `'mps`, `'xpu`, or `#f`) based on `*gpu-codegen*`.")
(set-doc! 'gpu-source
  "(gpu-source fn-name) — Print the generated GPU kernel source (CUDA `.cu`, Metal MSL, or Intel SYCL) for a compiled function.")
(set-doc! 'gpu-source-string
  "(gpu-source-string 'fn-name) — Return the generated GPU kernel source string for symbol `fn-name` (or `#f`).")
(set-doc! 'file-exists? "(file-exists? path) — Return #t if file or directory at path exists, #f otherwise.")
(set-doc! 'mkdir-p "(mkdir-p path) — Create directory and any missing parent directories; returns #t.")
(set-doc! 'remove-path! "(remove-path! path) — Recursively remove a file, symlink, or directory; returns #t on success.")
(set-doc! 'system-temp-dir "(system-temp-dir) — Return the system temporary directory path (portable across Linux, macOS, and Windows).")
(set-doc! 'shell-exec "(shell-exec cmd) — Execute shell command via popen and return (exit-code output-string).")
(set-doc! 'exec-argv "(exec-argv argv [opts-dict-or-stdin]) — Execute process directly with argv list (no shell interpolation) and return (exit-code combined-output).
Optional opts dict supports 'stdin (string), 'cwd (directory), and 'env (dict of env overrides).")
(set-doc! 'hash-string "(hash-string str) — Return 16-char lowercase hex FNV-1a 64-bit hash of str.")
(set-doc! 'string-join "(string-join list-of-strings [sep]) — Join strings with separator sep (default \"\").")
(set-doc! 'torch-prefix "(torch-prefix) — Return the libtorch installation prefix (TORCH_PREFIX env var or compiled-in prefix).")
(set-doc! 'torch-cxx11-abi "(torch-cxx11-abi) — Return _GLIBCXX_USE_CXX11_ABI (0 or 1) compiled into litorch.")
(set-doc! 'torch-cxx-std "(torch-cxx-std) — Return C++ standard string (\"c++17\" or \"c++20\") compiled into litorch.")
(set-doc! 'litorch-abi-fingerprint "(litorch-abi-fingerprint) — Return the binary ABI fingerprint string (version, torch backend, object layout sizes, C++11 ABI) used to guard native extension loading and `define-native` caches.")
(set-doc! 'ov-export-module
  "(ov-export-module mod input-shape-or-tensor ['device dev] ['dtype dt] ['name str] ['compile? #t] ['save path] ['fp16? #f] ['config dict])
1-line export and compilation of a trained `nnlib` `Module` to OpenVINO (Intel NPU / Arc GPU / CPU).
Supports `Sequential`, `Residual`, `Linear`, `Conv2d`, `BatchNorm2d`/`1d`, activations, pooling, `MLP`,
`SwiGLUMLP`, `ResBlock2d`, `ResNet`, `VGG`, `LeNet5`, and custom modules implementing `(ov-forward node)`.")
(set-doc! 'ov-model-from-module
  "(ov-model-from-module mod input-shape-or-tensor [dtype] [name])
Build an uncompiled OpenVINO `ov::Model` graph directly from an `nnlib` `Module`.")
(set-doc! 'torch-synchronize!
  "(torch-synchronize! [dev-or-tensor]) — Synchronize the active GPU stream (XPU, CUDA, or MPS) for accurate wall-clock timing.")
(set-doc! 'async-eval
  "(async-eval remote-or-pool expr-or-str) — Non-blocking remote eval returning a `RemoteFuture` (resolve with `(await f)` or `(f 'result)`).")
(set-doc! 'async-call
  "(async-call remote-or-pool 'fn args...) — Non-blocking remote call returning a `RemoteFuture`.")
(set-doc! 'await
  "(await future-or-list) — Resolve a `RemoteFuture`, `PoolFuture`, or list of futures.")

(set-doc! 'litorch-abi-info "(litorch-abi-info) — Return a dict describing the host binary ABI (`'version`, `'backend`, `'torch-prefix`, `'cxx11-abi`, `'val-size`, `'instance-size`, `'fingerprint`).")
(set-doc! 'tensor-is-leaf? "(tensor-is-leaf? t) / (t 'is-leaf?) — Return #t if tensor t is an autograd leaf tensor.")
(set-doc! 'torch-loaded? "(torch-loaded?) — Return #t if the on-demand PyTorch backend (build/liblitorch_torch.so) is currently loaded, else #f.")
(set-doc! 'torch-load! "(torch-load! [path]) — Explicitly load the on-demand PyTorch backend (build/liblitorch_torch.so, including XPU/CUDA if built with it) and register all tensor/torch builtins. Called automatically by the prelude on first use of any PyTorch primitive.")

;; ==================== PyTorch Tensor Class & Operations ====================

(set-doc! 'tensor
  "(tensor data ['dtype dt] ['device dev] ['requires-grad bool])
Create a PyTorch Tensor from nested lists, vectors, scalars, or another tensor.
When 'dtype is omitted, infers: all bools -> 'bool, all ints -> 'int64, any float -> 'float32.
Supported dtypes: 'float32 ('float/'f32), 'float64 ('double/'f64), 'float16 ('half/'f16),
  'bfloat16 ('bf16), 'int8 ('i8), 'uint8 ('u8/'byte), 'int16 ('i16/'short),
  'int32 ('i32/'int), 'int64 ('i64/'long), 'bool, 'complex64 ('c64), 'complex128 ('c128).
Supports standard PyTorch-semantics operators (+ - * / @ // % ** = != < <= > >= & | ^ ~ << >>
and abs/min/max/expt/sqrt/exp/log/sin/cos/tan/asin/acos/atan/sinh/cosh/tanh/floor/ceiling/round/trunc),
functional calls (tensor-matmul a b), OOP dispatch (a 'matmul b), and PyTorch/NumPy
bracket slicing (a [2:6, :]) / assignment (a [2:6, :] val).
Call (t 'methods) to list all Tensor methods, or (help tensor to) for a specific method.")
(set-doc! '@
  "(@ A B [C ...]) — PyTorch matrix multiplication (`torch::matmul`) with broadcasting; chains left-to-right.")
(set-doc! '//
  "(// a b ...) — Python/PyTorch floor division (rounds toward -infinity). Works on scalars and Tensors.")
(set-doc! '%
  "(% a b) — Python/PyTorch modulo (result takes sign of divisor; `torch::remainder` on Tensors).")
(set-doc! '**
  "(** a b) — Exponentiation (`expt` / `torch::pow`). Works on scalars and Tensors (scalar-left or scalar-right).")
(set-doc! '!=
  "(!= a b ...) — Not-equal comparison (returns Bool Tensor via `torch::ne` when any operand is a Tensor).")
(set-doc! '&
  "(& a b ...) — Bitwise/boolean-mask AND (`torch::bitwise_and` on Tensors, `&` on ints, `&&` on bools).")
(set-doc! '|
  "(| a b ...) — Bitwise/boolean-mask OR (`torch::bitwise_or` on Tensors, `|` on ints, `||` on bools).")
(set-doc! '^
  "(^ a b ...) — Bitwise/boolean-mask XOR (`torch::bitwise_xor` on Tensors, `^` on ints, XOR on bools).")
(set-doc! '~
  "(~ x) — Bitwise/boolean-mask NOT (`torch::bitwise_not` on Tensors, `~` on ints, `!` on bools).")
(set-doc! '<<
  "(<< a b) — Bitwise left shift (`torch::bitwise_left_shift` on Tensors, `<<` on ints).")
(set-doc! '>>
  "(>> a b) — Bitwise right shift (`torch::bitwise_right_shift` on Tensors, `>>` on ints).")
(set-doc! 'tensor-zeros "(tensor-zeros shape ['dtype dt] ['device dev] ['requires-grad bool]) — All-zero tensor.")
(set-doc! 'tensor-ones "(tensor-ones shape [opts...]) — All-one tensor.")
(set-doc! 'tensor-full "(tensor-full shape val [opts...]) — Tensor filled with scalar val.")
(set-doc! 'tensor-eye "(tensor-eye n [m] [opts...]) — 2D identity matrix.")
(set-doc! 'tensor-arange "(tensor-arange [start] end [step] [opts...]) — Evenly spaced 1D range.")
(set-doc! 'tensor-linspace "(tensor-linspace start end steps [opts...]) — Linearly spaced 1D tensor.")
(set-doc! 'tensor-rand "(tensor-rand shape [opts...]) — Uniform random values in [0, 1).")
(set-doc! 'tensor-randn "(tensor-randn shape [opts...]) — Standard normal N(0, 1) random tensor.")
(set-doc! 'tensor-randint "(tensor-randint low high shape [opts...]) — Random integers in [low, high).")
(set-doc! 'tensor-from-ptr "(tensor-from-ptr ptr shape dtype) — Build tensor by copying a raw C FFI buffer.")
(set-doc! 'tensor-data-ptr "(tensor-data-ptr t) / (t 'data-ptr) — Zero-copy raw void* pointer to contiguous tensor data.")
(set-doc! 'tensor-shape "(tensor-shape t) / (t 'shape) — Return tensor dimensions as a list of integers.")
(set-doc! 'tensor-dtype "(tensor-dtype t) / (t 'dtype) — Return tensor dtype symbol (e.g. 'float32, 'int64, 'bool).")
(set-doc! 'tensor-device "(tensor-device t) / (t 'device) — Return tensor device symbol (e.g. 'cpu, 'xpu:0, 'cuda:0).")
(set-doc! 'tensor-item "(tensor-item t) / (t 'item) — Extract Scheme scalar from a 1-element tensor.")
(set-doc! 'tensor->list "(tensor->list t) / (t '->list) — Convert tensor to nested Scheme lists.")
(set-doc! 'tensor-clone "(tensor-clone t) / (t 'clone) — Return an independent deep copy of tensor t.")
(set-doc! 'tensor-detach "(tensor-detach t) / (t 'detach) — Return a view detached from the autograd graph.")
(set-doc! 'tensor-contiguous "(tensor-contiguous t) / (t 'contiguous) — Return a contiguous copy if non-contiguous.")
(set-doc! 'tensor-to
  "(tensor-to t arg1 [arg2 ...]) / (t 'to arg1 [arg2 ...])
Cast tensor dtype and/or move to another device ('cpu, 'xpu, 'cuda).
Accepts any combination of dtype and device symbols/strings:
  (t 'to 'float64)         ; cast to float64
  (t 'to 'int32)           ; cast to int32
  (t 'to 'xpu 'float16)    ; move to Intel Arc XPU and cast to float16
Supported dtypes: 'float32 ('float/'f32), 'float64 ('double/'f64), 'float16 ('half/'f16),
  'bfloat16 ('bf16), 'int8 ('i8), 'uint8 ('u8/'byte), 'int16 ('i16/'short),
  'int32 ('i32/'int), 'int64 ('i64/'long), 'bool, 'complex64 ('c64), 'complex128 ('c128).")
(set-doc! 'tensor-reshape "(tensor-reshape t shape) / (t 'reshape shape) — Reshape tensor.")
(set-doc! 'tensor-transpose "(tensor-transpose t d0 d1) / (t 'transpose d0 d1) — Swap two dimensions.")
(set-doc! 'tensor-matmul "(tensor-matmul a b) / (a 'matmul b) — Matrix multiplication with broadcasting.")
(set-doc! 'tensor-einsum "(tensor-einsum \"ij,jk->ik\" a b ...) — Einstein summation.")
(set-doc! 'tensor-sum "(tensor-sum t [dim] [keepdim]) / (t 'sum ...) — Sum elements.")
(set-doc! 'tensor-mean "(tensor-mean t [dim] [keepdim]) / (t 'mean ...) — Mean of elements.")
(set-doc! 'tensor-backward! "(tensor-backward! t [grad] [retain-graph?]) / (t 'backward!) — Run autograd backprop.")
(set-doc! 'tensor-grad "(tensor-grad t) / (t 'grad) — Return accumulated gradient tensor or ().")
(set-doc! 'autograd-grad
  "(autograd-grad outputs inputs [grad-outputs] [retain-graph?] [create-graph?])
Compute gradients of outputs w.r.t. inputs (supports higher-order derivatives with create-graph? #t).")
(set-doc! 'autograd-function
  "(autograd-function forward-fn backward-fn)
Create a custom differentiable PyTorch autograd.Function callable from Scheme closures or define-native kernels.
  forward-fn:  (lambda (ctx arg1 ...) ...) -> Tensor or list of Tensors
  backward-fn: (lambda (ctx grad-out ...) ...) -> grad Tensor (for 1 tensor input) or list of grads (#f/() for non-tensor args)
Use (autograd-save! ctx t1 ...) / (autograd-saved ctx) for PyTorch version-checked saved tensors,
and (dict-set! ctx 'key val) / (dict-ref ctx 'key) for any other saved state.")
(set-doc! 'autograd-save! "(autograd-save! ctx t1 t2 ...) — Save tensors in an autograd-function forward pass via PyTorch save_for_backward.")
(set-doc! 'autograd-saved "(autograd-saved ctx) — Retrieve list of tensors saved by autograd-save! during backward.")
(set-doc! 'with-no-grad "(with-no-grad thunk) — Run thunk inside torch::NoGradGuard (see also macro no-grad).")
(set-doc! 'with-enable-grad "(with-enable-grad thunk) — Run thunk with PyTorch autograd explicitly enabled (see also macro enable-grad).")
(set-doc! 'with-autocast "(with-autocast device dtype body...) — Run body... inside a PyTorch AMP autocast guard ('cpu|'xpu|'cuda|'mps, 'bfloat16|'float16).")
(set-doc! 'torch-cuda-capability "(torch-cuda-capability [dev-idx]) — Return '(major minor) CUDA compute capability (e.g. '(9 0) on Hopper H200) or ().")
(set-doc! 'torch-fp8-available? "(torch-fp8-available?) — Return #t when native FP8 Tensor Cores (CUDA SM >= 8.9 Ada/Hopper/Blackwell) are available.")
(set-doc! 'torch-sdp-priority "(torch-sdp-priority) — Return active PyTorch SDPA backend priority list ('cudnn, 'flash, 'efficient, 'math).")
(set-doc! 'torch-sdp-priority! "(torch-sdp-priority! order-list) — Set PyTorch SDPA backend priority order (e.g. '(cudnn flash efficient math)).")
(set-doc! 'torch-enable-hopper-sdp! "(torch-enable-hopper-sdp! [bool=#t]) — Prioritize cuDNN 9 Hopper wgmma/TMA SDPA ahead of Ampere FlashAttention-2 on SM90+ GPUs.")
(set-doc! 'torch-scaled-mm "(torch-scaled-mm a b scale-a scale-b [bias] [out-dtype 'bfloat16] [fast-accum? #t]) — Native FP8 Tensor-Core GEMM (`at::_scaled_mm`).")
(set-doc! 'linalg-solve "(linalg-solve A B) — Solve linear system AX = B.")
(set-doc! 'linalg-svd "(linalg-svd A [full-matrices?]) — Singular value decomposition returning (U S Vh).")
(set-doc! 'linalg-eigh "(linalg-eigh A) — Symmetric eigendecomposition returning (eigenvalues eigenvectors).")
(set-doc! 'nn-linear "(nn-linear input weight [bias]) — Affine linear layer y = x W^T + b.")
(set-doc! 'nn-conv2d "(nn-conv2d input weight [bias] [stride] [padding] [dilation] [groups]) — 2D convolution.")
(set-doc! 'nn-conv3d "(nn-conv3d input weight [bias] [stride] [padding] [dilation] [groups]) — 3D volumetric/video convolution.")
(set-doc! 'nn-conv-transpose2d "(nn-conv-transpose2d input weight [bias] [stride] [padding] [output-padding]) — 2D transposed convolution.")
(set-doc! 'nn-max-pool1d "(nn-max-pool1d input kernel [stride] [padding]) — 1D max pooling.")
(set-doc! 'nn-avg-pool1d "(nn-avg-pool1d input kernel [stride] [padding]) — 1D average pooling.")
(set-doc! 'nn-max-pool3d "(nn-max-pool3d input kernel [stride] [padding]) — 3D max pooling.")
(set-doc! 'nn-avg-pool3d "(nn-avg-pool3d input kernel [stride] [padding]) — 3D average pooling.")
(set-doc! 'nn-group-norm "(nn-group-norm input num-groups [weight] [bias] [eps]) — Group normalization.")
(set-doc! 'faiss
  "LiTorch Meta FAISS Vector Similarity Search & Clustering Library (`litorch-math`, install via `./lipip install faiss`):
  Load via `(import \"faiss\")`.
  Indexes:     FaissIndex (universal index_factory + 'load/'save!), FaissFlatL2, FaissFlatIP,
               FaissFlatCosine, FaissIVFFlat, FaissIVFPQ, FaissHNSW, FaissIDMap
  Clustering:  FaissKMeans, faiss-kmeans
  Utilities:   faiss-knn, faiss-pairwise-distances, faiss-normalize-l2!, faiss-recall@k,
               faiss-version, faiss-num-threads, faiss-set-num-threads!
  See https://github.com/ylecun/litorch-math/blob/main/packages/faiss/README.md")

(set-doc! 'optim
  "LiTorch Numerical Optimization Package (`litorch-math`, install via `./lipip install optim`):
  Load via `(import \"optim\")`.
  Unified Driver:   minimize (supports autograd or explicit 'grad)
  Linear Solver:    linear-cg (dense SPD matrix or matrix-free matvec closure)
  Line Searches:    line-search-strong-wolfe (bracket + cubic zoom), line-search-armijo
  Conjugate Grad:   PolakRibiereCG, FletcherReevesCG, HestenesStiefelCG, DaiYuanCG, HagerZhangCG, NonlinearCG
  Quasi-Newton:     BFGS, LBFGS (Two-Loop Recursion), NewtonCG (Pearlmutter HVP)
  First-Order/DFO:  GradientDescent, BarzilaiBorwein, NelderMead
  See https://github.com/ylecun/litorch-math/blob/main/packages/optim/README.md")

(set-doc! 'nnlib
  "LiTorch Standard Deep Learning Module Library (lib/nnlib/):
  Load via `(load \"lib/nnlib/nnlib.scm\")`.
  Core & Containers: Module, Sequential, ModuleList, Residual, Identity, Flatten
  Layers: Linear, Conv1d, Conv2d (Conv2D), Conv3d (Conv3D), ConvTranspose2d, Embedding, Dropout
  Activations: ReLU, LeakyReLU, GELU, SiLU, ELU, Tanh, Sigmoid, Softmax, LogSoftmax, Softplus
  Pooling: MaxPool1d/2d/3d, AvgPool1d/2d/3d, AdaptiveAvgPool2d
  Normalization: LayerNorm, RMSNorm, BatchNorm1d, BatchNorm2d, GroupNorm
  Attention & Transformers: MultiHeadAttention, CausalSelfAttention, MLP, SwiGLUMLP,
                            TransformerBlock, TransformerEncoderBlock
  Tokenizers: Tokenizer, CharTokenizer, WordTokenizer
  Standard Models:      LeNet5, ResBlock2d, Bottleneck2d, ResNet (ResNet18/34/50/101),
                        ResNeXt (ResNeXt50/101), ConvNeXt (ConvNeXtTiny/Small/Base),
                        ViT (ViTTiny/Small/Base), MobileNetV2, VGG (VGG11/16), UNet, MLPMixer, GPT (GPT2)
  Training Utilities:   DataLoader, Trainer, CosineLRScheduler, clip-grad-norm!,
                        classification-accuracy, evaluate-classifier,
                        ImageNetLoader (lib/nnlib/data_imagenet.scm)
  Energy-Based Models:  EBM, FunctionalEBM, MSECost, L1Cost, CosineCost, CrossEntropyCost,
                        RegressorEBM, JointEmbeddingEBM, SiameseEBM, MLPEBM, BilinearEBM, SumEBM,
                        MinEBM, FreeEnergyEBM,
                        Inferencer, GDInfer, AdamInfer, LangevinInfer, DiscreteInfer, CEMInfer,
                        EBMLoss, DirectEnergyLoss, PerceptronLoss, HingeLoss, LogLoss,
                        ContrastiveLoss, GibbsNLLLoss, ContrastiveDivergenceLoss
  Associative Memory:   AssociativeMemory (KeyValueMemory), mem-similarity-dense,
                        mem-similarity-batched, mem-normalize, mem-sparsemax, mem-entmax15
  Hugging Face Hub:     hf-load-pretrained, hf-download, hf-list-pretrained, hf-preproc-stats,
                        hf-renormalize-from-imagenet, safetensors-load, safetensors-save,
                        safetensors-keys, safetensors-metadata
  Triton Auto-Dispatch: nn-enable-triton!, nn-triton-active? (*nn-use-triton*)
  Try: (import \"nnlib\") then (help AssociativeMemory), (help EBM), (help Trainer), or (help GPT)")
(set-doc! 'nn-scaled-dot-product-attention
  "(nn-scaled-dot-product-attention q k v [attn-mask] [is-causal?] [dropout-p]) — Transformer SDPA.")
(set-doc! 'nn-qkv-sdpa
  "(nn-qkv-sdpa qkv n-head [attn-mask] [is-causal?] [dropout-p]) — Zero-copy fused QKV split + head transpose + SDPA + output merge over [B, T, 3*C].")
(set-doc! 'nn-mha-sdpa
  "(nn-mha-sdpa q-lin k-lin v-lin n-head [attn-mask] [is-causal?] [dropout-p]) — Zero-copy fused MultiHeadAttention SDPA + output merge.")
(set-doc! 'torch-clip-grad-norm!
  "(torch-clip-grad-norm! params-list max-norm [sync-return?=#t]) — Multi-tensor global L2 gradient norm clipping (`at::_foreach_norm` + `at::_foreach_mul_`, zero host sync when `sync-return?` is `#f`).")
(set-doc! 'torch-cuda-graphs-available?
  "(torch-cuda-graphs-available?) — Return `#t` when built with CUDA support and a CUDA GPU is available for `torch-make-cuda-graph`.")
(set-doc! 'torch-make-cuda-graph
  "(torch-make-cuda-graph fn ['warmup 3] ['params list] ['optimizer opt])
Capture a fixed-shape CUDA tensor callable `fn` into a native `at::cuda::CUDAGraph` on first call and replay the entire GPU kernel graph in <5 us on every subsequent call (with automatic eager fallback on CPU/MPS/XPU or mismatched tail-batch shapes).")
(set-doc! 'nn-mse-loss "(nn-mse-loss input target) — Mean squared error loss.")
(set-doc! 'nn-cross-entropy "(nn-cross-entropy logits target) — Cross-entropy classification loss.")
(set-doc! 'optim-sgd "(optim-sgd params-list lr [momentum] [weight-decay]) — Create PyTorch SGD optimizer.")
(set-doc! 'optim-adam "(optim-adam params-list lr [beta1] [beta2] [eps] [weight-decay]) — Create PyTorch Adam optimizer.")
(set-doc! 'optim-adamw "(optim-adamw params-list lr [beta1] [beta2] [eps] [weight-decay]) — Create PyTorch AdamW optimizer.")
(set-doc! 'optim-lr "(optim-lr opt) / (opt 'lr) — Return current learning rate of optimizer.")
(set-doc! 'optim-set-lr! "(optim-set-lr! opt lr) / (opt 'set-lr! lr) — Update learning rate live while preserving optimizer state.")
(set-doc! 'optim-set-weight-decay! "(optim-set-weight-decay! opt wd) / (opt 'set-weight-decay! wd) — Update weight decay live.")
(set-doc! 'optim-set-momentum! "(optim-set-momentum! opt m) / (opt 'set-momentum! m) — Update SGD momentum live.")
(set-doc! 'tensor-save "(tensor-save t path) — Serialize tensor to disk via torch::save.")
(set-doc! 'tensor-load "(tensor-load path) — Load serialized tensor via torch::load.")
(set-doc! 'torch-version "(torch-version) — Return linked libtorch version string.")
(set-doc! 'torch-config "(torch-config) — Return full libtorch build configuration string (MKL, oneDNN, OpenMP, AVX2, XPU, CUDA).")
(set-doc! 'torch-devices "(torch-devices) — Return list of available PyTorch device symbols (e.g. '(cpu), '(cpu xpu), '(cpu cuda), '(cpu mps)).")
(set-doc! 'torch-default-device "(torch-default-device) — Return best available training device ('cuda -> 'xpu -> 'mps -> 'cpu).")
(set-doc! 'torch-xpu-available? "(torch-xpu-available?) — Return #t if Intel Arc GPU (XPU) backend is compiled in and available.")
(set-doc! 'torch-xpu-device-count "(torch-xpu-device-count) — Return number of detected Intel XPU devices.")
(set-doc! 'torch-xpu-synchronize! "(torch-xpu-synchronize! [dev-idx]) — Wait for all kernels on Intel XPU device to finish.")
(set-doc! 'torch-cuda-synchronize! "(torch-cuda-synchronize!) — Wait for all kernels on CUDA device to finish.")
(set-doc! 'torch-mps-available? "(torch-mps-available?) — Return #t if Apple Silicon Metal (MPS) GPU backend is available on macOS.")
(set-doc! 'torch-mps-synchronize! "(torch-mps-synchronize!) — Wait for queued Apple Silicon Metal (MPS) operations to finish.")
(set-doc! 'os-platform "(os-platform) — Return host OS platform symbol ('linux, 'macos, or 'windows).")
(set-doc! 'torch-mkldnn-available? "(torch-mkldnn-available?) — Return #t if Intel oneDNN (MKL-DNN) CPU acceleration is enabled.")
(set-doc! 'torch-openmp-available? "(torch-openmp-available?) — Return #t if OpenMP CPU multithreading is enabled.")
(set-doc! 'openvino
  "LiTorch Optional OpenVINO Inference Extension (Intel NPU / Arc GPU / CPU):
  Build with `make openvino` and load via `(load \"lib/openvino.scm\")`.
  Safe on machines without OpenVINO: `(openvino-available?)` returns `#f`.
  Key functions & classes: ov-info, ov-version, ov-devices, ov-device-available?,
  ov-device-name, ov-best-device, ov-read-model, ov-save-model, ov-compile-model,
  ov-infer, OVModel, and direct graph builders (ov-param, ov-conv2d, ov-linear,
  ov-max-pool2d, ov-avg-pool2d, ov-relu, ov-tanh, ov-gelu, ov-flatten, ov-build-model).")

;; ==================== Remote Interpreters & Parallel RPC ====================

(set-doc! 'remote
  "LiTorch Remote Interpreters & Parallel RPC (inspired by Lush's remote-lush):
  Load OOP library via `(import \"remote\")`.
  Spawn local child workers (`--worker`), SSH workers (`'host \"user@box\"`), or
  connect to TCP servers (`litorch --serve 9999` / `'connect \"host\" 9999`).
  Transfers all Lisp values AND PyTorch Tensors with bit-exact binary fidelity,
  including tensors embedded directly in quasiquoted expressions!
  Classes: RemoteLiTorch (alias: remote-litorch), WorkerPool.
  Builtins: remote-spawn-local, remote-spawn-ssh, remote-connect, remote-serve,
            remote-send-eval!, remote-send-set!, remote-send-get!, remote-send-call!,
            remote-send-ping!, remote-ready?, remote-recv!, remote-alive?, remote-label,
            remote-close!.
  Try: (import \"remote\") then (help RemoteLiTorch) or (help WorkerPool)")

(set-doc! 'remote-spawn-local
  "(remote-spawn-local [exe-path] [extra-args]) — Spawn a local `litorch --worker` child process over binary pipes.")
(set-doc! 'remote-spawn-ssh
  "(remote-spawn-ssh host [remote-cmd] [ssh-opts]) — Spawn a remote `litorch --worker` over `ssh -T`.")
(set-doc! 'remote-connect
  "(remote-connect host port) — Connect to a remote `litorch --serve` TCP server.")
(set-doc! 'remote-serve
  "(remote-serve [bind-addr] port [once?]) — Start a binary RPC TCP server in this interpreter.")
(set-doc! 'remote-alive?
  "(remote-alive? conn) — Return #t if remote RPC connection is open.")
(set-doc! 'remote-label
  "(remote-label conn) — Return human-readable label for a remote RPC connection.")
(set-doc! 'remote-close!
  "(remote-close! conn) — Gracefully shut down remote connection and reap child process.")
(set-doc! 'remote-send-eval!
  "(remote-send-eval! conn expr-or-str) — Send an async eval request (AST with embedded Tensors or string).")
(set-doc! 'remote-send-set!
  "(remote-send-set! conn sym val) — Send an async global binding request.")
(set-doc! 'remote-send-get!
  "(remote-send-get! conn sym) — Send an async global variable fetch request.")
(set-doc! 'remote-send-call!
  "(remote-send-call! conn fn-sym args-list) — Send an async remote function call request.")
(set-doc! 'remote-send-ping!
  "(remote-send-ping! conn) — Send an async ping request.")
(set-doc! 'remote-ready?
  "(remote-ready? conn [timeout-ms=0]) — Non-blocking poll check for an incoming RPC reply.")
(set-doc! 'remote-recv!
  "(remote-recv! conn) — Receive and decode the next RPC reply (re-throws remote errors locally).")

(set-doc! 'opencsg
  "OpenCSG Programmatic 3D Solid Modeling (`litorch-cad`, install via `./lipip install opencsg`):
  Load via `(import \"opencsg\")`.
  Primitives: csg-cube, csg-sphere, csg-cylinder, csg-cone, csg-prism, csg-torus,
              csg-polyhedron, csg-extrude-linear, csg-extrude-rotate.
  Booleans:   csg-union (csg+), csg-difference (csg-), csg-intersection (csg&),
              csg-compile-dnf (exact De Morgan DNF normalizer).
  Transforms: csg-translate, csg-rotate, csg-scale, csg-mirror, csg-matrix,
              csg-color, csg-polar-array, csg-linear-array.
  Viewer/IO:  CSGViewer (Widget subclass with Orbit/Pan/Zoom, `set-solid!`, `set-algorithm!`,
              `raycast`, `->tensor`, `save!`, `export-stl!`), `csg-show`, `opencsg-version`.
  See https://github.com/ylecun/litorch-cad/blob/main/packages/opencsg/README.md")

(set-doc! 'cgal
  "CGAL 6.x Exact Computational Geometry & B-Rep Solid Modeling (`litorch-cad`, install via `./lipip install cgal`):
  Load via `(import \"cgal\")`.
  Class:      CGALMesh (exact Surface_mesh with `union`, `difference`, `intersection`, `clip`,
              `hull`, `minkowski`, `remesh`, `simplify`, `smooth`, `subdivide`, `fill-holes`,
              `split-components`, `stats`, `volume`, `area`, `centroid`, `inertia`,
              `sdf`, `inside?`, `raycast`, `->tensors`, `->csg`, `save!`).
  Primitives: cgal-cube, cgal-sphere, cgal-cylinder, cgal-cone, cgal-prism, cgal-torus,
              cgal-extrude-linear, cgal-extrude-rotate, cgal-load.
  Operators:  cgal+ / cgal- / cgal&, cgal-hull, cgal-minkowski, cgal-poly2d-offset,
              cgal-polar-array, cgal-linear-array, csg->cgal (bridge from `opencsg`),
              cgal-show, cgal-version.
  See https://github.com/ylecun/litorch-cad/blob/main/packages/cgal/README.md")

(set-doc! 'video
  "Live Camera (Linux V4L2 / macOS AVFoundation) & FFmpeg Video I/O (lib/video.scm):
  Load via `(import \"video\")` (Linux: `bash scripts/setup_ffmpeg.sh && make video`; macOS: `bash scripts/setup_macos.sh`).
  Classes:    Camera (V4L2 / AVFoundation capture: `grab`, `grab-with-meta`, `controls`,
                      `set-control!`, `info`, `close!`),
              VideoReader (FFmpeg file/RTSP reader: `read`, `read-batch`, `seek!`, `info`, `close!`),
              VideoWriter (FFmpeg MP4/MKV encoder: `write!`, `write-batch!`, `close!`).
  Helpers:    camera-list, camera-formats, video-open, video-read-all, video-write-tensor,
              video-capabilities, ffmpeg-version.
  See docs/video.md and examples/vision/video_camera_demo.scm.")

(set-doc! 'packages
  "LiTorch Python-Style Module & Package System (`lib/pkg.scm` & standalone `./lipip`):
  Namespaced Imports:
    (import \"nnlib\" as 'nn)          ; isolated module namespace (`nn.Linear`, `nn.linear`, `nn.relu`, ...)
    (import \"optim\" as opt)          ; unquoted alias also works
    (from-import \"nnlib\" Linear (ReLU as Act))
    (from-import \"nnlib\" *)          ; import all public exports
    (export sym1 sym2 ...)             ; optional explicit exports inside a module
    (module-dir nn) / (reload-module! nn) / (help nn) / :p nn
  Package Manager (inside LiTorch & via `./lipip`):
    (install-package \"vecmath\")      ; registry, GitHub (`gh:u/r[@ref][#subdir]`), Git URL, archive, or dir
    (install-package \"gui\" 'sys-deps 'install) ; auto-install missing OS libs (apt/brew/dnf/pacman/vcpkg/pip)
    (install-package \"./pkg\" 'editable? #t)
    (check-system-deps \"gui\") / (install-system-deps! \"gui\" 'dry-run? #t)
    (uninstall-package \"vecmath\") / (package-dir \"my_pkg\")
    (list-packages) / (search-packages \"query\") / (package-info \"nnlib\") / (create-package! \"name\")
  See docs/packages.md.")

;; ==================== Core Libraries & Bundled Package Topics ====================

(set-doc! 'match
  "Algebraic Pattern Matching (lib/match.scm, loaded automatically):
  Supports literals, wildcards (`_`), variable bindings, quasiquote/list destructuring,
  `cons`/`list`/`vector`/`dict`/OOP class patterns, predicates (`(? pred pat)`),
  `and`/`or`/`not`, and `(when guard ...)` clauses.
  Key forms: match, match-lambda, match-let, match-let*.
  See docs/systems.md.")

(set-doc! 'data
  "Zero-GIL Multi-Threaded C++17 DataLoader (lib/data.scm + build/liblitorch_data.so):
  Load via `(import \"data\")`.
  Prefetches shuffled mini-batches on background C++ threads with zero GIL contention,
  optional pinned memory and async device transfer.
  Class: PrefetchDataLoader. See docs/systems.md.")

(set-doc! 'profile
  "C++ VM Call Profiler & nnlib Per-Layer Profiler (lib/profile.scm):
  Load via `(import \"profile\")`.
  Functions: profile-run, profile-report, profile-model (per-layer latency, params & FLOPs),
             memory-report, vm-profile-start!, vm-profile-stop!, vm-profile-stats.
  See docs/systems.md.")

(set-doc! 'dl_compiler
  "Homoiconic Deep Learning Compiler Suite (packages/dl_opt, shape_verify, ad_compile):
  - `(import \"dl_opt\")`: algebraic/numerical rewrites (`dl-rewrite`), DP MatMul chain
    optimization (`dl-opt-matmul`), CSE (`dl-cse`), automatic C++17/Triton autograd kernel fusion
    (`define-optimized`), Conv2d+BatchNorm2d folding (`optimize-sequential`), and hardware-aware
    model auto-tuning (`auto-tune-model`, `AutoTunedTrain`, `AutoTunedInfer`).
  - `(import \"shape_verify\")`: Z3 static symbolic tensor shape proofs (`verify-model-shapes`,
    `verify-expr-shapes`) and backwards input shape synthesis (`solve-valid-input-shape`).
  - `(import \"ad_compile\")`: source-to-source Reverse (VJP) & Forward (JVP) AD compiled
    to zero-tape OpenMP C++17 kernels (`define-native-vjp`, `define-native-jvp`, `ad-vjp-ast`).
  See docs/dl_compiler.md, docs/optimization_guide.md, and examples/homoiconic-ai/.")

(set-doc! 'dl_opt
  "Homoiconic DL Graph Optimizer, Automatic Fuser & Hardware Model Auto-Tuner (packages/dl_opt):
  Load via `(import \"dl_opt\")`.
  Key forms: define-optimized, dl-rewrite, dl-opt-matmul, dl-cse, dl-fuse-kernels,
             fold-conv-bn, optimize-sequential, auto-tune-model, AutoTunedTrain,
             AutoTunedInfer, autotune-hw-info, autotune-clear-cache!.
  See docs/dl_compiler.md and docs/optimization_guide.md.")

(set-doc! 'shape_verify
  "Z3 Static Symbolic Tensor Shape Verifier & Backwards Solver (packages/shape_verify):
  Load via `(import \"shape_verify\")` (requires Z3: `bash scripts/setup_z3.sh`).
  Key functions: verify-model-shapes, verify-expr-shapes, solve-valid-input-shape.
  See docs/dl_compiler.md.")

(set-doc! 'ad_compile
  "Source-to-Source Reverse (VJP) & Forward (JVP) AD -> OpenMP C++17 (packages/ad_compile):
  Load via `(import \"ad_compile\")`.
  Key forms: define-native-vjp, define-native-jvp, ad-vjp-ast, ad-jvp-ast.
  See docs/dl_compiler.md.")

(set-doc! 'sym
  "Symbolic Algebra, Calculus & Fused C++17 Autograd Codegen (packages/sym):
  Load via `(import \"sym\")`.
  Algebraic simplification (`sym-simplify`), differentiation (`sym-diff`, `sym-grad`,
  `sym-jacobian`, `sym-hessian`), Taylor expansion (`sym-taylor`), LaTeX (`sym->latex`),
  and compilation to fused C++17 native/autograd kernels (`sym->native`, `sym->autograd`).
  See docs/advanced_libraries.md.")

(set-doc! 'control
  "Trajectory Optimization & Model Predictive Control (`litorch-sim`, install via `./lipip install control`):
  Load via `(import \"control\")`.
  Planners: `CEMPlanner` (Cross-Entropy Method), `MPPIPlanner` (MPPI), `ShootingMPC`
  (differentiable autograd MPC), and `ILQRPlanner` (iterative LQR).
  See https://github.com/ylecun/litorch-sim/blob/main/packages/control/README.md")

(set-doc! 'prob
  "Differentiable Probabilistic Programming Language (`litorch-math`, install via `./lipip install prob`):
  Load via `(import \"prob\")`.
  9 PyTorch distributions (`Normal`, `HalfNormal`, `LogNormal`, `Laplace`, `Uniform`,
  `Exponential`, `Bernoulli`, `Categorical`, `MultivariateNormal`) + inference engines
  (`map-estimate`, `SVI`, `hmc-sample`, `importance-sample`).
  See https://github.com/ylecun/litorch-math/blob/main/packages/prob/README.md")

(set-doc! 'z3
  "Microsoft Z3 SMT Solver Dynamic FFI Bridge (packages/z3):
  Load via `(import \"z3\")` (install binary via `bash scripts/setup_z3.sh`).
  S-expression SMT-LIB2 interface for SAT/UNSAT solving, model extraction, integer/real/bitvector
  arithmetic, and theorem proving (`z3-solve`, `z3-prove`, `Z3Solver`).
  See docs/advanced_libraries.md.")

(set-doc! 'gofai
  "GOFAI Symbolic & Neuro-Symbolic Inference Engine (`litorch-math`, install via `./lipip install gofai`):
  Load via `(import \"gofai\")`.
  6 engines: Robinson unification, Prolog backward chaining with proof trees, MYCIN
  forward chaining with certainty factors, differentiable PyTorch soft-logic, AC-3/MRV
  CSP solver, STRIPS A* planner, and Minsky Frames.
  See https://github.com/ylecun/litorch-math/blob/main/packages/gofai/README.md")

(set-doc! 'lean
  "Lean 4 Persistent Tactic Server Bridge (`litorch-math`, install via `./lipip install lean`):
  Load via `(import \"lean\")`.
  Communicates over a sub-millisecond POSIX pipe with `build/lean_tactic_server` for O(1)
  branching immutable `ProofState` snapshots and full Lean 4 kernel checking.
  See https://github.com/ylecun/litorch-math/blob/main/packages/lean/README.md")

(set-doc! 'proof_world_model
  "JEPA Action-Conditioned Proof World Model & Lean 4 Proof Search (`litorch-math`, install via `./lipip install proof_world_model`):
  Load via `(import \"proof_world_model\")`.
  Records kernel-verified CWM JSONL proof traces, trains an EMA/VICReg JEPA `ProofWorldModel`,
  and runs Best-First tactic search over Lean 4 goals.
  See https://github.com/ylecun/litorch-math/blob/main/packages/proof_world_model/README.md")

(set-doc! 'trace
  "C++ VM Execution Tracer for Code World Models (packages/trace):
  Load via `(import \"trace\")`.
  Zero-overhead C++ VM hook (`trace-run`) recording `(state_t, instruction, state_t1, delta)`
  JSONL/S-expr execution trajectories with call stacks, locals, OOP fields, and tensor summaries.
  See docs/tracing.md and examples/homoiconic-ai/cwm_trace_demo.scm.")

(set-doc! 'dwim
  "DWIM ('Do What I Mean') Compile-Time Natural-Language Code Synthesis (packages/dwim):
  Load via `(import \"dwim\")` (requires Antigravity CLI `agy` or custom `*dwim-backend*`).
  Synthesizes and caches native-VM-compiled LiTorch functions from plain English specs.
  Refer to live Lisp objects or packages inside prompts using backticks, e.g.:
    (define (f x) (* x x))
    (dwim \"using the `plot` package, plot function `f` on [-5, 5]\")
  Key forms: dwim, define-dwim, dwim-expand, *dwim-model*, *dwim-effort*.
  See docs/translators.md.")

(set-doc! 'diffusion
  "Unified EBM-Based Diffusion, Score-Based, Flow Matching, Consistency & DAE Library (packages/diffusion):
  Load via `(import \"diffusion\" as 'diff)`.
  Built on `lib/nnlib/ebm.scm` (`VectorFieldEBM < EBM < Cost < Module`, `Inferencer`, `EBMLoss`).
  Unifies scalar EBMs (`EnergyGradientEBM`, `DenoisingScoreMatchingLoss`, `SlicedScoreMatchingLoss`)
  with direct vector-field models: `DenoisingAutoencoder` (Tweedie score & manifold energy),
  `ScoreModel` (NCSN + Annealed Langevin), `DDPM`/`DDIM` (`eps`/`x0`/`v`-pred, cosine/linear/quadratic/sigmoid,
  CFG, `DDIMInfer`), `EDMDiffusion` (Karras preconditioning + Heun ODE/churn), `FlowMatching`
  (Rectified Flow, OT-CFM, Trig/VP, Euler/Midpoint/Heun/RK4, Reflow, continuous `log-prob`),
  `ConsistencyModel` (1-step & multistep), `NoiseSchedule`, `EMAWeights`, `TimeCondMLP`, `TimeCondUNet2d`.
  See docs/diffusion.md and examples/deep-learning/diffusion_demo.scm.")

(set-doc! 'fixedpoint
  "Implicit Fixed-Point Dynamical Systems & O(1)-Memory Recurrent Backpropagation (packages/fixedpoint):
  Load via `(import \"fixedpoint\" as 'fp)`.
  Trains neural dynamical systems z* = f_theta(z*, x) or F_theta(z*, x) = 0 solely through their
  fixed points via native `autograd-function` O(1)-memory implicit differentiation (Almeida 1987,
  Pineda 1987, LeCun 1988, Bai et al. 2019 DEQ, Winston & Kolter 2020 monDEQ, Amos OptNet) — NO BPTT!
  Forward solvers: fp-solve-picard, fp-solve-anderson, fp-solve-broyden, fp-solve-ode, fp-solve.
  Adjoint solvers: fp-adjoint-rbp, fp-adjoint-anderson, fp-adjoint-gmres, fp-adjoint-bicgstab,
                   fp-adjoint-exact, fp-adjoint-jfb, fp-solve-adjoint.
  Models & bridges: FixedPointSystem, ContinuousFixedPoint, AlmeidaPinedaRNN, DEQLayer, MonotoneDEQ,
                    AttractorMemory, ImplicitOptLayer, EnergyFixedPoint, FixedPointInfer, AttractorLoss,
                    implicit-fixed-point, jacobian-frobenius-reg, spectral-radius-estimate.
  See docs/fixedpoint.md, examples/deep-learning/fixedpoint_demo.scm & fixedpoint_gui_demo.scm.")

(set-doc! 'llm
  "Native Hugging Face Open-Weights LLM Runtime (`litorch-modelzoo`, install via `./lipip install llm`):
  Load via `(import \"llm\")`.
  Runs Qwen3, Qwen2.5, Llama 3, Mistral, Ministral 3, and SmolLM2 natively in LiTorch
  with RoPE, GQA, QK-RMSNorm, SwiGLU, incremental KV-cache, sharded .safetensors loader/saver,
  and a zero-dependency C++17 Hugging Face `tokenizer.json` BPE tokenizer.
  Key APIs: llm-load, llm-load-local, llm-save-checkpoint, CausalLM, BPETokenizer, llm-format-chat.
  See https://github.com/ylecun/litorch-modelzoo/blob/main/packages/llm/README.md")

(set-doc! 'translate
  "100% Local Offline Bidirectional PyTorch <-> LiTorch AST Translators (packages/translate):
  Load via `(import \"translate\")`.
  Functions: torch->litorch, litorch->torch, eval-pytorch, translate-file.
  CLI tools: scripts/torch2litorch.py, scripts/fx2litorch.py, scripts/litorch2torch.
  See docs/translators.md.")

(set-doc! 'py_compat
  "PyTorch -> LiTorch Translation Runtime Compatibility Helpers (packages/py_compat):
  Load via `(import \"py_compat\")`.
  Provides lightweight runtime shims used by code emitted from `torch->litorch` / `scripts/torch2litorch.py`.
  See docs/translators.md.")

(set-doc! 'ide
  "Self-Hosted LiTorch Qt 6 IDE (packages/ide):
  Launch standalone via `./scripts/litorch-ide` or live in REPL via `(import \"ide\")` + `(ide-start)`.
  Split-pane Qt 6 editor with Lisp highlighting, live paren matching, Emacs/Standard/Vim modes,
  integrated REPL, Object Inspector, Preferences, and PyTorch/NL Translator window.
  See docs/ide.md.")

(set-doc! 'plot
  "Matplotlib-Style 2D/3D Plotting Package (packages/plot):
  Load via `(import \"plot\" as 'plt)`.
  Supports stateful `pyplot` API (`plt.figure`, `plt.subplots`, `plt.plot`, `plt.scatter`,
  `plt.bar`, `plt.hist`, `plt.imshow`, `plt.contour`, `plt.contourf`, `plt.quiver`, `plt.plot-surface`,
  `plt.legend`, `plt.savefig`, `plt.show`) and OOP `Figure` / `Axes` classes with interactive
  Qt 6 viewer and PNG / pure-vector SVG export.
  See docs/plot.md and examples/gui-ide/plot_demo.scm.")

(set-doc! 'remote_session
  "Remote Interactive GPU/HPC Sessions with Local Qt 6 Monitoring (packages/remote_session):
  Load via `(import \"remote_session\" as 'rs)`.
  Launch and steer remote LiTorch training or simulation jobs over SSH, Slurm, TCP, or local
  subprocesses while streaming live metrics, binary PyTorch Tensors/frames, and interactive
  parameter sliders to a non-blocking local Qt 6 dashboard (`RemoteSession`, `rs.connect`,
  `rs.monitor`, `rs.set-param!`, `rs.pull`, `rs.repl`).
  See docs/remote_session.md and examples/system/remote_session_demo.scm.")

(set-doc! 'vecmath
  "Example Installable LiTorch Package (packages/vecmath):
  Load via `(import \"vecmath\" as 'vm)`.
  Minimal reference package demonstrating `package.scm` manifests, namespaced imports,
  and clean unprefixed 2D/3D vector helpers (`vec2`, `vec3`, `dot`, `cross`, `norm`, `normalize`).
  See docs/packages.md and packages/vecmath/README.md.")

(set-doc! 'raylib
  "raylib 5.5 Game Engine & PyTorch Tensor Bridge (`litorch-sim`, install via `./lipip install raylib`):
  Load via `(import \"raylib\")`.
  Hardware 2D/3D rendering, custom GLSL shaders, procedural meshes/heightfields, audio, input,
  and zero-copy RenderTexture <-> PyTorch Tensor bridges.
  See https://github.com/ylecun/litorch-sim/blob/main/packages/raylib/README.md")

(set-doc! 'os
  "System, POSIX & Lisp Shell Library (packages/os, native build/liblitorch_os.so):
  Load via `(import \"os\" as 'os)` or globally for REPL shell use via `(import \"os\")`.
  Covers low-level POSIX syscalls (FDs, pipes, poll, flock, stat/lstat, signals, uname, users/groups),
  Pythonic `Path` OOP class, `walk`/`glob`/`rglob`/tempfiles/`with-temp-dir`/`with-cwd`/`with-env`,
  safe argv `Process`/`run`/`spawn`/kernel `pipeline`/`sh-pipe`/`$`, Lisp shell commands
  (`ls`, `ll`, `cd`, `pwd`, `pushd`/`popd`, `tree`, `find`, `grep`, `sed`, `tr`, `cut`, `wc`,
  `head`, `tail`, `sort-lines`, `uniq`, `diff-lines`, `tee`, `cp`, `mv`, `rm`, `ln`, `chmod`,
  `ps`, `pgrep`, `df`, `du`, `free-mem`, `tar-*`, `gzip-*`, `zip-*`, `|>`), TCP/UDP sockets & HTTP,
  time/dates, regex, SHA-256/MD5/CRC32/Base64, and JSON/CSV/INI/TOML config I/O.
  See docs/os.md and examples/system/os_shell_demo.scm.")

(set-doc! 'triton
  "Zero-Python-at-Runtime AOT Triton GPU Kernels (packages/triton, native build/liblitorch_triton.so):
  Load via `(import \"triton\")` (built automatically by `make` on macOS Apple Silicon MPS; on Linux build with
  `make USE_XPU=1 triton` for Intel Arc XPU or `make USE_CUDA=1 triton` for CUDA).
  Compiles Triton kernels AOT to Apple Metal `.metal` (MPS, pure Scheme with zero Python even on cache misses),
  SPIR-V `.spv` (XPU), or CUBIN/PTX (CUDA) once per content hash into `build/triton_cache/`, then launches directly
  on PyTorch's active MPS/SYCL/CUDA stream with zero Python overhead at runtime.
  Effortless APIs: triton-map, triton-fuse, define-triton-fused (pure-C++ autograd with scalar & 1D broadcast),
  triton-rmsnorm, triton-add-rmsnorm, triton-fused-add-rmsnorm, triton-layernorm, triton-fused-add-layernorm,
  triton-tok-pos-embed, triton-softmax, triton-swiglu, triton-swiglu-packed, triton-geglu,
  triton-cross-entropy, triton-linear-cross-entropy, triton-fp8-linear, triton-autotune.
  Auto-integrated in `lib/nnlib` (RMSNorm, LayerNorm, TransformerBlock/GPT residual stream, SwiGLUMLP,
  GPT embeddings + chunked Linear Cross-Entropy, and Hopper FP8 Linear via `nn-enable-triton!` / `nn-enable-fp8!`)
  and `packages/dl_opt` (`'backend 'triton`, `auto-tune-model`).
  Low-level DSL & tools: define-triton, define-triton-py, define-triton-autograd, triton-cdiv,
  triton-next-pow2, triton-available?, triton-backend, triton-sync!, triton-source, triton-fused-source,
  triton-clear-cache!, triton-stats.
  See docs/triton.md and examples/homoiconic-ai/triton_gpu_demo.scm.")

(set-doc! 'xla
  "Zero-Python StableHLO / XLA / Shardy SPMD Compiler & Native PJRT C-API Runtime (packages/xla, native build/liblitorch_pjrt.so):
  Load via `(import \"xla\")` (setup plugin & build via `bash scripts/setup_pjrt.sh --cpu|--cuda|--tpu` or `make pjrt`).
  Compiles LiTorch tensor graphs to StableHLO MLIR + Shardy (`sdy.mesh`, `sdy.sharding`) and runs natively on
  CPU, NVIDIA CUDA, Google Cloud TPU (`libtpu.so`), AMD ROCm, or Apple MPS via pure-C PJRT plugins.
  Key APIs: xla-init!, xla-mesh, xla-jit, xla-value-and-grad, xla-grad, xla-autograd,
  define-xla, define-xla-grad, xla-stablehlo, xla-sharding-constraint, xla-compile-raw, xla-stats.
  See docs/xla.md and examples/homoiconic-ai/xla_shardy_demo.scm.")

(define-macro (:h . args)
  "Shorthand for `(help ...)` — inspect online documentation for any symbol, topic, class, method, or search string.
At the REPL, type without outer parentheses:
  litorch> :h                 ; show online help overview
  litorch> :h map             ; show docs for `map`
  litorch> :h Linear forward  ; show docs for method `forward` on class `Linear`
  litorch> :h \"matmul\"        ; search docs matching \"matmul\"
Also works in parenthesized form `(:h map)` and inside the `break[N]>` debugger."
  `(help ,@args))
