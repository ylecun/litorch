;; ============================================================================
;; LiTorch DWIM ("Do What I Mean") — Antigravity Code Synthesis (`lib/dwim.scm`)
;; ============================================================================
;;
;; Synthesize LiTorch Scheme functions and expressions from natural-language
;; descriptions by calling Antigravity (`agy -p`), compiling the result once
;; into native VM bytecode and caching it on disk.
;;
;; Examples:
;;   ;; Inside a function definition (synthesizes ONCE at define/compile time!):
;;   (define (fibo n)
;;     (dwim "a function that returns the n-th Fibonacci number using a loop, not recursion"))
;;   (fibo 10)  ; => 55  (runs at full native VM speed!)
;;
;;   ;; As a standalone lambda or expression:
;;   (define fibo
;;     (dwim "a function that returns the n-th Fibonacci number using a loop, not recursion"))
;;   (dwim "list of all prime numbers under 30")
;;
;;   ;; Shorthand with automatic docstring:
;;   (define-dwim (gcd-iter a b) "compute GCD of a and b using Euclid's algorithm in a while loop")
;;
;;   ;; Inspect generated code:
;;   (dwim-last)
;;   (dwim-source 'fibo)
;;   (dwim-expand "return the factorial of n using a for loop")
;;   (dwim-clear-cache!)

;; ==================== Configuration Globals ====================

(define *dwim-cmd* #f
  "Path to Antigravity CLI executable (`agy`), or `#f` to auto-discover.")

(define *dwim-model* #f
  "Optional Antigravity model override for `dwim` (e.g. string model name, or `#f` for default).")

(define *dwim-effort* "low"
  "Reasoning effort passed to `agy --effort` (\"low\", \"medium\", \"high\"). Default: \"low\".")

(define *dwim-timeout* "60s"
  "Timeout passed to `agy --print-timeout` (default: \"60s\").")

(define *dwim-cache-dir* ".litorch_dwim_cache"
  "Directory for content-hashed synthesized code cache (set to `#f` to disable disk caching).")

(define *dwim-verbose* #t
  "When `#t`, print the synthesized Scheme code when Antigravity generates it.")

(define *dwim-backend* #f
  "Optional custom backend `(lambda (prompt) -> code-string)` overriding `agy` (useful for testing).")

(define *dwim-extra-context* ""
  "Optional extra reference text appended to every `dwim` prompt.")

(define *dwim-last-ast* #f)
(define *dwim-sources* (make-dict))
(define *dwim-history-list* '())
(define %dwim-tmp-seq 0)

;; ==================== Internal Helpers ====================

(define (%dwim-trim s)
  (let ((n (string-length s)))
    (let* ((start (let loop ((i 0))
                    (if (or (>= i n)
                            (not (memq (string-ref s i) '(#\space #\tab #\newline #\return))))
                        i
                        (loop (+ i 1)))))
           (end   (let loop ((i (- n 1)))
                    (if (or (< i start)
                            (not (memq (string-ref s i) '(#\space #\tab #\newline #\return))))
                        (+ i 1)
                        (loop (- i 1))))))
      (substring s start end))))

(define (%dwim-find-substr hay needle start-idx)
  (let ((hlen (string-length hay))
        (nlen (string-length needle)))
    (let loop ((i start-idx))
      (cond ((> (+ i nlen) hlen) #f)
            ((equal? (substring hay i (+ i nlen)) needle) i)
            (else (loop (+ i 1)))))))

(define (%dwim-extract-code raw)
  "Strip optional markdown ```scheme ... ``` code fences and surrounding whitespace."
  (let* ((s (%dwim-trim raw))
         (f1 (%dwim-find-substr s "```" 0)))
    (if (not f1)
        s
        (let* ((after-open (+ f1 3))
               (nl (%dwim-find-substr s "\n" after-open))
               (code-start (if nl (+ nl 1) after-open))
               (f2 (%dwim-find-substr s "```" code-start)))
          (if f2
              (%dwim-trim (substring s code-start f2))
              (%dwim-trim (substring s code-start (string-length s))))))))

(define (%dwim-split-path s sep)
  (let ((n (string-length s)))
    (let loop ((i 0) (st 0) (acc '()))
      (cond ((>= i n)
             (reverse (if (< st i) (cons (substring s st i) acc) acc)))
            ((eq? (string-ref s i) sep)
             (loop (+ i 1) (+ i 1) (if (< st i) (cons (substring s st i) acc) acc)))
            (else (loop (+ i 1) st acc))))))

(define (%dwim-find-agy)
  (cond
    ((and *dwim-cmd* (string? *dwim-cmd*)) *dwim-cmd*)
    (else
     (let* ((plat    (try (os-platform) (catch _ 'linux)))
            (win?    (eq? plat 'windows))
            (sep     (if win? #\; #\:))
            (names   (if win? '("agy.exe" "agy.cmd" "agy.bat" "agy") '("agy")))
            (path-v  (or (getenv "PATH") ""))
            (dirs    (%dwim-split-path path-v sep))
            (home    (or (getenv "HOME") (getenv "USERPROFILE") ""))
            (all-d   (if (> (string-length home) 0)
                         (append dirs (list (%path-join home ".local/bin")))
                         dirs)))
       (let loop ((ds all-d))
         (if (null? ds)
             (error "dwim: Antigravity CLI `agy` not found in PATH or ~/.local/bin/agy. Set *dwim-cmd* or install `agy`.")
             (let nloop ((ns names))
               (if (null? ns)
                   (loop (cdr ds))
                   (let ((cand (%path-join (car ds) (car ns))))
                     (if (regular-file? cand)
                         cand
                         (nloop (cdr ns))))))))))))

(define (%dwim-call-agy prompt model effort timeout)
  (if (procedure? *dwim-backend*)
      (*dwim-backend* prompt)
      (let* ((agy-bin (%dwim-find-agy))
             (argv    (append
                        (list agy-bin "-p" prompt "--output-format" "text" "--disable-slash-commands")
                        (if (and model (string? model) (> (string-length model) 0))
                            (list "--model" model)
                            '())
                        (if (and effort (string? effort) (> (string-length effort) 0))
                            (list "--effort" effort)
                            '())
                        (if (and timeout (string? timeout) (> (string-length timeout) 0))
                            (list "--print-timeout" timeout)
                            '())))
             (res     (exec-argv argv)))
        (if (not (= (car res) 0))
            (error (format "dwim: Antigravity CLI failed (exit ~a): ~a" (car res) (cadr res)))
            (cadr res)))))

(define (%dwim-format-sym-list syms)
  (if (null? syms)
      "none"
      (string-join (map symbol->string syms) " ")))

(define (%dwim-ident-char? ch)
  (not (memq ch '(#\space #\tab #\newline #\return #\( #\) #\[ #\] #\" #\' #\` #\, #\; #\. #\:))))

(define (%dwim-extract-tokens s)
  (let ((n (string-length s)))
    (let loop ((i 0) (start #f) (acc '()))
      (cond
        ((>= i n)
         (reverse (if start (cons (substring s start n) acc) acc)))
        ((%dwim-ident-char? (string-ref s i))
         (loop (+ i 1) (if start start i) acc))
        (else
         (loop (+ i 1) #f (if start (cons (substring s start i) acc) acc)))))))

(define (%dwim-truncate s max-len)
  (if (<= (string-length s) max-len)
      s
      (string-append (substring s 0 max-len) "\n    ...")))

(define (%dwim-indent-lines s prefix)
  (let ((n (string-length s)))
    (let loop ((i 0) (start 0) (lines '()))
      (cond
        ((>= i n)
         (let ((last (substring s start n)))
           (string-join (map (lambda (ln) (string-append prefix ln))
                             (reverse (cons last lines)))
                        "\n")))
        ((eq? (string-ref s i) #\newline)
         (loop (+ i 1) (+ i 1) (cons (substring s start i) lines)))
        (else
         (loop (+ i 1) start lines))))))

(define (%dwim-ref-token-ok? tok)
  (let ((n (string-length tok)))
    (and (> n 0)
         (let loop ((i 0))
           (if (>= i n)
               #t
               (let ((ch (string-ref tok i)))
                 (if (memq ch '(#\space #\tab #\newline #\return #\( #\) #\[ #\] #\{ #\} #\" #\' #\` #\, #\;))
                     #f
                     (loop (+ i 1)))))))))

(define (%dwim-extract-backtick-refs spec)
  "Extract unique identifier/dotted-identifier references enclosed in single backticks `` `name` ``."
  (let ((n (string-length spec)))
    (let loop ((i 0) (acc '()))
      (cond
        ((or (>= i n) (>= (length acc) 12))
         (reverse acc))
        ;; Skip triple-backtick code fences ```...```
        ((and (<= (+ i 3) n)
              (equal? (substring spec i (+ i 3)) "```"))
         (let ((end (%dwim-find-substr spec "```" (+ i 3))))
           (if end (loop (+ end 3) acc) (reverse acc))))
        ((eq? (string-ref spec i) #\`)
         (let ((close (%dwim-find-substr spec "`" (+ i 1))))
           (if (not close)
               (reverse acc)
               (let ((tok (%dwim-trim (substring spec (+ i 1) close))))
                 (if (and (%dwim-ref-token-ok? tok) (not (member tok acc)))
                     (loop (+ close 1) (cons tok acc))
                     (loop (+ close 1) acc))))))
        (else
         (loop (+ i 1) acc))))))

(define (%dwim-read-header-comments path max-chars)
  "Read leading `;;` comment header lines from a .scm file (up to max-chars)."
  (try
    (let* ((raw (read-file path))
           (n   (string-length raw)))
      (let loop ((i 0) (start 0) (lines '()) (total 0))
        (cond
          ((or (>= i n) (>= total max-chars))
           (%dwim-truncate (string-join (reverse lines) "\n") max-chars))
          ((eq? (string-ref raw i) #\newline)
           (let* ((ln (%dwim-trim (substring raw start i)))
                  (len (string-length ln)))
             (cond
               ((= len 0)
                (loop (+ i 1) (+ i 1) lines total))
               ((eq? (string-ref ln 0) #\;)
                (loop (+ i 1) (+ i 1) (cons ln lines) (+ total len 1)))
               (else
                (%dwim-truncate (string-join (reverse lines) "\n") max-chars)))))
          (else
           (loop (+ i 1) start lines total)))))
    (catch _ "")))

(define (%dwim-describe-package name)
  "If `name` corresponds to an installed/bundled package or lib file, return a compact API summary."
  (let* ((root (if (try *litorch-root* (catch _ #f)) *litorch-root* "."))
         (pkg-dir (string-append root "/packages/" name))
         (pkg-meta (string-append pkg-dir "/package.scm"))
         (pkg-init (string-append pkg-dir "/init.scm"))
         (lib-path (try (resolve-load-path name) (catch _ #f)))
         (doc-s    (try (let ((d (eval (list 'doc (string->symbol name)))))
                          (if (and (string? d) (> (string-length d) 0)) d ""))
                        (catch _ "")))
         (parts '()))
    (when (regular-file? pkg-meta)
      (let ((desc (try (let* ((forms (read-all-string (read-file pkg-meta)))
                              (alist (if (pair? forms) (car forms) '()))
                              (entry (assoc 'description alist)))
                         (if (and entry (string? (cdr entry))) (cdr entry) ""))
                       (catch _ ""))))
        (when (> (string-length desc) 0)
          (set! parts (cons (string-append "Description: " desc) parts)))))
    (when (> (string-length doc-s) 0)
      (set! parts (cons (%dwim-truncate doc-s 450) parts)))
    (cond
      ((regular-file? pkg-init)
       (let ((hdr (%dwim-read-header-comments pkg-init 950)))
         (when (> (string-length hdr) 0)
           (set! parts (cons hdr parts)))))
      ((and (string? lib-path) (regular-file? lib-path))
       (let ((hdr (%dwim-read-header-comments lib-path 950)))
         (when (> (string-length hdr) 0)
           (set! parts (cons hdr parts))))))
    (if (null? parts)
        #f
        (string-join (reverse parts) "\n"))))

(define (%dwim-describe-ref name ctx)
  "Resolve and describe a single backticked Lisp reference `` `name` `` for the DWIM prompt."
  (let* ((sym      (string->symbol name))
         (sentinel (list 'dwim-unbound))
         (val      (try (eval sym) (catch _ sentinel))))
    (cond
      ;; 1. Live bound Lisp object (function, tensor, module, class, instance, data, dotted attr...)
      ((not (eq? val sentinel))
       (let* ((ty    (type-of val))
              (doc-s (try (let ((d (eval (list 'doc sym))))
                            (if (and (string? d) (> (string-length d) 0)) d ""))
                          (catch _ "")))
              (repr  (try (if (procedure? pretty-string)
                              (pretty-string val 80 sym)
                              (format "~s" val))
                          (catch _ (format "~s" val))))
              (body  (%dwim-truncate repr 650))
              (full  (if (and (> (string-length doc-s) 0)
                              (not (%dwim-find-substr body (substring doc-s 0 (min 24 (string-length doc-s))) 0)))
                         (string-append "Doc: " (%dwim-truncate doc-s 300) "\n" body)
                         body)))
         (format "  - `~a` (~a, already bound in environment — refer to it directly as `~a`):\n~a"
                 name ty name (%dwim-indent-lines full "      "))))
      ;; 2. Local variable or parameter in the enclosing compile context
      ((and (dict? ctx)
            (or (memq sym (dict-ref ctx 'locals '()))
                (memq sym (dict-ref ctx 'params '()))
                (eq? sym (dict-ref ctx 'rest-param #f))))
       (format "  - `~a` (already bound local/parameter in scope — refer to it directly as `~a`)"
               name name))
      ;; 3. Unimported package / library / documented topic (e.g. `plot`, `nnlib`, `nummath`)
      (else
       (let ((pkg-info (%dwim-describe-package name)))
         (if pkg-info
             (format "  - `~a` (LiTorch package/library — import with `(import \"~a\")` or `(import \"~a\" as '<alias>)`):\n~a"
                     name name name (%dwim-indent-lines pkg-info "      "))
             #f))))))

(define (%dwim-collect-backtick-refs spec ctx)
  "Build prompt block describing all backticked Lisp object/package references in `spec`."
  (let* ((refs (list))
         (names (%dwim-extract-backtick-refs spec)))
    (for-each
      (lambda (nm)
        (let ((desc (%dwim-describe-ref nm ctx)))
          (when desc
            (set! refs (cons desc refs)))))
      names)
    (if (null? refs)
        ""
        (string-append
         "\nREFERENCED LISP OBJECTS (backticked in specification — use these exact identifiers directly; do NOT redefine bound objects):\n"
         (string-join (reverse refs) "\n") "\n"))))

(define (%dwim-collect-live-docs spec . rest)
  "Inspect symbols mentioned in `spec` that exist in the current LiTorch runtime and return their docstrings."
  (let ((toks (%dwim-extract-tokens spec))
        (seen (if (pair? rest) (car rest) '()))
        (entries '()))
    (for-each
      (lambda (tok)
        (when (and (> (string-length tok) 1)
                   (< (length entries) 8)
                   (not (member tok seen)))
          (set! seen (cons tok seen))
          (let ((d (try (let* ((sym (string->symbol tok))
                               (val (eval sym))
                               (ds  (eval (list 'doc sym))))
                          (if (and (string? ds) (> (string-length ds) 0))
                              (let ((short (if (> (string-length ds) 380)
                                               (string-append (substring ds 0 380) "...")
                                               ds)))
                                (format "  - ~a (~a): ~a" tok (type-of val) short))
                              #f))
                        (catch _ #f))))
            (when d
              (set! entries (cons d entries))))))
      toks)
    (if (null? entries)
        ""
        (string-append "\nLIVE RUNTIME DOCS FOR REFERENCED SYMBOLS:\n"
                       (string-join (reverse entries) "\n") "\n"))))

(define *dwim-litorch-reference*
  (string-append
   "LITORCH LANGUAGE & LIBRARY REFERENCE (LiTorch is Scheme+OOP+PyTorch, NOT Lush!):\n"
   "- NEVER use Lush syntax: NO `defclass`, `defmethod`, `==>`, `de`, `df`, `dm`, `idx-*`, `new-object`, or `:slot`.\n"
   "- Core Scheme: `define`, `lambda`, `let`, `let*`, `letrec`, `set!`, `setq`, `if`, `cond`, `case`, `when`, `unless`, `begin`, `do`, `try`/`catch`, `import` (e.g. `(import \"nnlib\")`).\n"
   "- Loops: `(for (i start end [step]) body...)` (inclusive), `(for* (i start end [step]) body...)` (exclusive), `(while cond body...)`, `(repeat n body...)`.\n"
   "- Truthiness: ONLY `#f` is false (`0` and `'()` are truthy).\n"
   "- OOP Classes (single inheritance, direct field scope inside methods, `setq` mutates fields, callable via `call`/`forward`):\n"
   "    (define-class MyNet (Module)\n"
   "      \"Optional docstring.\"\n"
   "      (fields c1 c2 fc (dropout-p 0.0))\n"
   "      (constructor args\n"
   "        (setq c1 (Conv2d 1 6 5 1 2)\n"
   "              c2 (Conv2d 6 16 5 1 0)\n"
   "              fc (Linear 400 10)))\n"
   "      (method (submodules) (list c1 c2 fc))\n"
   "      (method (forward x)\n"
   "        (let* ((h1 (nn-max-pool2d (nn-relu (c1 x)) 2 2))\n"
   "               (h2 (nn-max-pool2d (nn-relu (c2 h1)) 2 2)))\n"
   "          (fc (h2 'flatten 1)))))\n"
   "  Instantiate with `(MyNet arg...)`, call methods with `(obj 'method arg...)`, call superclass with `(super 'init ...)`.\n"
   "- `lib/nnlib` classes (all inherit `Module`; callable `(layer x)` invokes `forward`; composite modules MUST define `(method (submodules) (list ...))`):\n"
   "  * Containers: `(Sequential m1 m2 ...)`, `(ModuleList m1 ...)`, `(Residual inner [shortcut])`, `(Identity)`, `(Flatten [start-dim=1])`\n"
   "  * Layers: `(Linear in out ['bias #t] ['device 'cpu])`, `(Conv1d in out k [stride=1] [pad=0])`, `(Conv2d in out k [stride=1] [pad=0])`, `(Conv3d in out k [stride=1] [pad=0])`, `(ConvTranspose2d in out k [stride=1] [pad=0])`, `(Embedding num dim)`, `(Dropout [p=0.5])`\n"
   "  * Activations: `(ReLU)`, `(LeakyReLU [slope])`, `(GELU)`, `(SiLU)`, `(ELU [alpha])`, `(Tanh)`, `(Sigmoid)`, `(Softmax [dim=-1])`, `(LogSoftmax [dim=-1])`, `(Softplus)`\n"
   "  * Pooling: `(MaxPool1d k [s] [p])`, `(AvgPool1d k [s] [p])`, `(MaxPool2d k [s] [p])`, `(AvgPool2d k [s] [p])`, `(AdaptiveAvgPool2d out-sz)`, `(MaxPool3d k [s] [p])`, `(AvgPool3d k [s] [p])`\n"
   "  * Norm: `(LayerNorm dim)`, `(RMSNorm dim)`, `(BatchNorm1d ch)`, `(BatchNorm2d ch)`, `(GroupNorm groups ch)`\n"
   "  * Attention & EBM & Training: `(MultiHeadAttention embd heads)`, `(CausalSelfAttention embd heads)`, `(MLP embd)`, `(SwiGLUMLP embd)`, `(TransformerBlock embd heads)`, `(EBM [fn] ...)`, `(LatentEBM ...)`, `(JointEmbeddingEBM enc-x enc-y ...)`, `(DataLoader X Y 'batch-size 64)`, `(Trainer model 'lr 1e-3)`\n"
   "- PyTorch Tensor & functional ops: `(tensor data)`, `(tensor-zeros shape)`, `(tensor-ones shape)`, `(tensor-randn shape)`, `(tensor-cat lst dim)`, `(tensor-stack lst dim)`, `(t 'shape)`, `(t 'reshape sh)`, `(t 'flatten 1)`, `(t 'transpose d0 d1)`, `(t 'matmul b)`, `(t 'add b)`, `(t 'sub b)`, `(t 'mul b)`, `(t 'sum dim)`, `(t 'mean dim)`, `(nn-relu x)`, `(nn-tanh x)`, `(nn-gelu x)`, `(nn-silu x)`, `(nn-sigmoid x)`, `(nn-max-pool2d x k [s] [p])`, `(nn-avg-pool2d x k [s] [p])`, `(nn-conv2d x w b [s] [p])`, `(nn-linear x w b)`, `(nn-cross-entropy logits targets)`, `(nn-mse-loss pred target)`.\n"))

(define (%dwim-build-prompt spec ctx prev-error refs-block)
  (let* ((in-fn?    (and (dict? ctx)
                         (let ((ps (dict-ref ctx 'params '()))
                               (rp (dict-ref ctx 'rest-param #f))
                               (fn (dict-ref ctx 'fn-name "")))
                           (or (not (null? ps)) rp (> (string-length fn) 0)))))
         (fn-name   (if (dict? ctx) (dict-ref ctx 'fn-name "") ""))
         (params    (if (dict? ctx) (dict-ref ctx 'params '()) '()))
         (rest-p    (if (dict? ctx) (dict-ref ctx 'rest-param #f) #f))
         (locals    (if (dict? ctx) (dict-ref ctx 'locals '()) '()))
         (is-meth?  (if (dict? ctx) (dict-ref ctx 'is-method #f) #f))
         (sig-str   (if in-fn?
                        (let ((nm (if (> (string-length fn-name) 0) fn-name "lambda"))
                              (ps (map symbol->string params)))
                          (if rest-p
                              (format "(~a~a . ~a)"
                                      nm
                                      (if (null? ps) "" (string-append " " (string-join ps " ")))
                                      (symbol->string rest-p))
                              (format "(~a~a)"
                                      nm
                                      (if (null? ps) "" (string-append " " (string-join ps " "))))))
                        ""))
         (bt-names  (%dwim-extract-backtick-refs spec))
         (live-docs (%dwim-collect-live-docs spec bt-names))
         (extra-ctx (if (and (string? *dwim-extra-context*) (> (string-length *dwim-extra-context*) 0))
                        (string-append "\nEXTRA CONTEXT:\n" *dwim-extra-context* "\n")
                        ""))
         (base-rules
          (string-append
           "You are a LiTorch Scheme code synthesizer.\n"
           "CRITICAL RULES:\n"
           "- Do NOT use any tools, do NOT inspect files, and do NOT run commands.\n"
           "- Reply with ONLY a single valid LiTorch Scheme S-expression.\n"
           "- Do NOT include markdown code fences, comments outside the expression, or any explanation prose.\n"
           "- Backticked names like `f` in the specification refer to existing LiTorch objects, variables, or packages listed under REFERENCED LISP OBJECTS; use those exact identifiers directly and do NOT redefine already-bound objects.\n\n"
           *dwim-litorch-reference*
           refs-block
           live-docs
           extra-ctx))
         (task-block
          (if in-fn?
              (string-append
               "\nCONTEXT:\n"
               (format "- You are writing the BODY expression of ~a ~a.\n"
                       (if is-meth? "OOP method" "function") sig-str)
               (format "- Already bound variables in scope: ~a\n" (%dwim-format-sym-list locals))
               "- The parameters are ALREADY bound in scope. Return ONLY the body expression that computes the result directly using those variables.\n"
               "- Do NOT wrap your answer in `(define ...)` or `(lambda ...)`.\n"
               (format "\nSPECIFICATION:\n~a\n" spec))
              (string-append
               "\nCONTEXT:\n"
               "- Top-level expression (no enclosing function parameters).\n"
               "- If the specification asks for a function, return a `(lambda (...) ...)` expression (do NOT wrap in `(define ...)`).\n"
               "- If the specification asks for a class/subclass, return a `(define-class Name (Parent) ...)` expression.\n"
               (format "\nSPECIFICATION:\n~a\n" spec))))
         (retry-block
          (if prev-error
              (format "\nYour previous response failed to parse with error: ~a\nPlease reply with ONLY a single valid LiTorch Scheme S-expression.\n" prev-error)
              "")))
    (string-append base-rules task-block retry-block)))

(define (%dwim-normalize-ast forms ctx)
  "Normalize parsed forms according to whether we are inside an enclosing function body or at top level."
  (let* ((expr    (cond ((null? forms) (error "dwim: empty response from Antigravity"))
                        ((null? (cdr forms)) (car forms))
                        (else (cons 'begin forms))))
         (in-fn?  (and (dict? ctx)
                       (let ((ps (dict-ref ctx 'params '()))
                             (rp (dict-ref ctx 'rest-param #f))
                             (fn (dict-ref ctx 'fn-name "")))
                         (or (not (null? ps)) rp (> (string-length fn) 0)))))
         (params  (if (dict? ctx) (dict-ref ctx 'params '()) '()))
         (rest-p  (if (dict? ctx) (dict-ref ctx 'rest-param #f) #f)))
    (if in-fn?
        ;; Inside `(define (f a b) (dwim "..."))`: defensively unwrap if LLM still wrapped in define/lambda
        (cond
          ;; (define (f args...) body...) -> apply lambda to enclosing params (or direct begin if same params)
          ((and (pair? expr) (eq? (car expr) 'define) (pair? (cdr expr)) (pair? (cadr expr)))
           (let* ((def-args (cdadr expr))
                  (def-body (cddr expr))
                  (body-e   (if (= (length def-body) 1) (car def-body) (cons 'begin def-body))))
             (if (and (not rest-p) (equal? def-args params))
                 body-e
                 (if (not rest-p)
                     (cons (cons 'lambda (cons def-args def-body)) params)
                     body-e))))
          ;; (define f (lambda ...)) -> recurse on the RHS
          ((and (pair? expr) (eq? (car expr) 'define) (pair? (cdr expr)) (symbol? (cadr expr))
                (pair? (cddr expr)))
           (%dwim-normalize-ast (list (caddr expr)) ctx))
          ;; (lambda (p1 ...) body...) with exact same parameter names as enclosing function -> unwrap!
          ((and (pair? expr) (or (eq? (car expr) 'lambda) (eq? (car expr) 'λ))
                (pair? (cdr expr)) (not rest-p) (not (null? params))
                (equal? (cadr expr) params))
           (let ((lbody (cddr expr)))
             (if (= (length lbody) 1) (car lbody) (cons 'begin lbody))))
          (else expr))
        ;; Top-level `(define f (dwim "..."))` or `(dwim "...")`:
        (cond
          ;; (define-class Name (Parent) ...) -> return the ClassObj so `(define ln5 (dwim "..."))` binds the class!
          ((and (pair? expr) (eq? (car expr) 'define-class) (pair? (cdr expr)) (symbol? (cadr expr)))
           (list 'begin expr (cadr expr)))
          ;; (begin ... (define-class Name ...)) -> ensure it returns Name if last form is define-class
          ((and (pair? expr) (eq? (car expr) 'begin) (pair? (cdr expr)))
           (let ((last-f (list-ref (cdr expr) (- (length (cdr expr)) 1))))
             (if (and (pair? last-f) (eq? (car last-f) 'define-class) (pair? (cdr last-f)) (symbol? (cadr last-f)))
                 (append expr (list (cadr last-f)))
                 expr)))
          ((and (pair? expr) (eq? (car expr) 'define) (pair? (cdr expr)) (pair? (cadr expr)))
           (cons 'lambda (cons (cdadr expr) (cddr expr))))
          ((and (pair? expr) (eq? (car expr) 'define) (pair? (cdr expr)) (symbol? (cadr expr))
                (pair? (cddr expr)))
           (caddr expr))
          (else expr)))))

(define (%dwim-unquote v)
  (if (and (pair? v) (eq? (car v) 'quote) (pair? (cdr v)) (null? (cddr v)))
      (cadr v)
      v))

(define (%dwim-parse-opts opts)
  (let ((d (make-dict)))
    (dict-set! d 'model   *dwim-model*)
    (dict-set! d 'effort  *dwim-effort*)
    (dict-set! d 'timeout *dwim-timeout*)
    (dict-set! d 'fresh   #f)
    (dict-set! d 'verbose *dwim-verbose*)
    (let loop ((xs opts))
      (when (not (null? xs))
        (when (null? (cdr xs))
          (error "dwim: option missing value:" (car xs)))
        (dict-set! d (%dwim-unquote (car xs)) (%dwim-unquote (cadr xs)))
        (loop (cddr xs))))
    d))

(define (%dwim-context-key ctx)
  (if (not (dict? ctx))
      "toplevel"
      (format "fn=~a|m=~a|p=~s|r=~s|l=~s"
              (dict-ref ctx 'fn-name "")
              (dict-ref ctx 'is-method #f)
              (dict-ref ctx 'params '())
              (dict-ref ctx 'rest-param #f)
              (dict-ref ctx 'locals '()))))

(define (%dwim-synthesize spec ctx opts)
  (when (not (string? spec))
    (error "dwim: specification must be a string, got:" spec))
  (let* ((cfg      (%dwim-parse-opts opts))
         (model    (dict-ref cfg 'model   *dwim-model*))
         (effort   (dict-ref cfg 'effort  *dwim-effort*))
         (timeout  (dict-ref cfg 'timeout *dwim-timeout*))
         (fresh?   (dict-ref cfg 'fresh   #f))
         (verbose? (dict-ref cfg 'verbose *dwim-verbose*))
         (use-cache? (and *dwim-cache-dir* (string? *dwim-cache-dir*) (not (procedure? *dwim-backend*))))
         (ctx-key  (%dwim-context-key ctx))
         (refs-block (%dwim-collect-backtick-refs spec ctx))
         (cache-key (hash-string (format "v3|~a|~a|~a|~a|~a|~a" spec ctx-key model effort *dwim-extra-context* refs-block)))
         (cache-file (if use-cache?
                         (format "~a/dwim_~a.scm" *dwim-cache-dir* cache-key)
                         #f))
         (fn-label (if (and (dict? ctx) (> (string-length (dict-ref ctx 'fn-name "")) 0))
                       (dict-ref ctx 'fn-name "")
                       "expression")))
    (let ((ast
           (if (and use-cache? (not fresh?) (regular-file? cache-file))
               (let ((cached-code (read-file cache-file)))
                 (when verbose?
                   (println (format "[dwim] Loaded cached code for ~a:\n  ~a" fn-label cached-code)))
                 (car (read-all-string cached-code)))
               (begin
                 (when verbose?
                   (println (format "[dwim] Asking Antigravity to synthesize ~a..." fn-label)))
                 (let retry ((attempt 0) (prev-err #f))
                   (let* ((prompt   (%dwim-build-prompt spec ctx prev-err refs-block))
                          (raw      (%dwim-call-agy prompt model effort timeout))
                          (code-str (%dwim-extract-code raw))
                          (parsed   (try (list #t (read-all-string code-str))
                                         (catch err (list #f err)))))
                     (if (car parsed)
                         (let* ((forms (cadr parsed))
                                (norm  (try (list #t (%dwim-normalize-ast forms ctx))
                                            (catch err (list #f err)))))
                           (if (car norm)
                               (let ((result-ast (cadr norm)))
                                 (when use-cache?
                                   (mkdir-p *dwim-cache-dir*)
                                   (write-file cache-file (format "~s\n" result-ast)))
                                 (when verbose?
                                   (println (format "[dwim] Generated for ~a:\n  ~s" fn-label result-ast)))
                                 result-ast)
                               (if (< attempt 1)
                                   (retry (+ attempt 1) (cadr norm))
                                   (error "dwim: failed to normalize generated code:" (cadr norm)))))
                         (if (< attempt 1)
                             (retry (+ attempt 1) (cadr parsed))
                             (error (format "dwim: failed to parse generated code (~a):\n~a"
                                            (cadr parsed) code-str))))))))))
      ;; Record for inspection via (dwim-last), (dwim-source 'name), (dwim-history)
      (set! *dwim-last-ast* ast)
      (when (and (dict? ctx) (> (string-length (dict-ref ctx 'fn-name "")) 0))
        (dict-set! *dwim-sources* (string->symbol (dict-ref ctx 'fn-name "")) ast))
      (set! *dwim-history-list* (cons (list fn-label spec ast) *dwim-history-list*))
      ast)))

;; ==================== Public DWIM Macros & Inspection API ====================

(define-macro (dwim spec . opts)
  "Do What I Mean: call Antigravity (`agy`) to synthesize LiTorch Scheme code from natural language.

Usage:
  ;; Inside a function definition (synthesizes ONCE at define/compile time, compiles to VM bytecode!):
  (define (fibo n)
    (dwim \"a function that returns the n-th Fibonacci number using a loop, not recursion\"))

  ;; As a standalone lambda or expression:
  (define fibo (dwim \"a function that returns the n-th Fibonacci number using a loop\"))
  (dwim \"list of all prime numbers under 30\")

  ;; Refer to live Lisp objects, variables, or packages inline using backticks:
  (define (f x) (* x x))
  (dwim \"using the `plot` package, plot function `f` on [-5, 5]\")

Optional keyword args:
  'fresh #t         ; bypass disk cache and re-synthesize
  'effort \"medium\" ; override reasoning effort (\"low\" | \"medium\" | \"high\")
  'model \"...\"     ; override Antigravity model
  'timeout \"90s\"   ; override CLI timeout
  'verbose #f       ; suppress generated-code printout

See also: `define-dwim`, `dwim-expand`, `dwim-last`, `dwim-source`, `dwim-clear-cache!`."
  (%dwim-synthesize spec (%compile-context) opts))

(define-macro (define-dwim sig spec . opts)
  "Define a function synthesized by Antigravity and attach its spec as online documentation.
Usage: `(define-dwim (fibo n) \"return the n-th Fibonacci number using a loop\")`."
  (when (or (not (pair? sig)) (not (symbol? (car sig))))
    (error "define-dwim: expects (define-dwim (name args...) \"spec\" [opts...])"))
  `(define ,sig
     ,(format "DWIM-synthesized function: ~a" spec)
     (dwim ,spec ,@opts)))

(define (dwim-expand spec . opts)
  "Synthesize and return the S-expression AST for `spec` via Antigravity without evaluating it."
  (%dwim-synthesize spec #f opts))

(define (dwim-last)
  "Return the S-expression AST most recently synthesized by `dwim`."
  *dwim-last-ast*)

(define (dwim-source name)
  "Return the S-expression AST synthesized for function `name` (symbol or string), or `#f`."
  (let ((sym (if (string? name) (string->symbol name) name)))
    (dict-ref *dwim-sources* sym #f)))

(define (dwim-history)
  "Return list of `(fn-label spec ast)` entries synthesized in this session (newest first)."
  *dwim-history-list*)

(define (dwim-clear-cache!)
  "Delete all cached synthesized code files in `*dwim-cache-dir*`."
  (when (and *dwim-cache-dir* (string? *dwim-cache-dir*))
    (remove-path! *dwim-cache-dir*))
  #t)
