;; ============================================================================
;; examples/deep-learning/llm_chatbot_demo.scm — Interactive Qwen3-0.6B Chatbot Demo
;; ============================================================================
;;
;; Runs a local, multi-turn streaming chatbot powered natively by `packages/llm`
;; (PyTorch/libtorch + Intel Arc XPU / CUDA / MPS / CPU, zero Python required!).
;;
;; Usage:
;;   ./litorch examples/deep-learning/llm_chatbot_demo.scm                      # Interactive terminal chat (Qwen/Qwen3-0.6B)
;;   ./litorch examples/deep-learning/llm_chatbot_demo.scm --gui                # Sleek Qt 6 GUI chat window!
;;   ./litorch examples/deep-learning/llm_chatbot_demo.scm --think              # Enable Qwen3 <think> reasoning
;;   ./litorch examples/deep-learning/llm_chatbot_demo.scm --model Qwen/Qwen3-4B
;;   ./litorch examples/deep-learning/llm_chatbot_demo.scm --once "What is a tensor?"
;;   ./litorch examples/deep-learning/llm_chatbot_demo.scm --cpu --temp 0.0
;;
;; Interactive terminal commands:
;;   /reset           Clear conversation history
;;   /think           Toggle Qwen3 <think>...</think> reasoning mode
;;   /temp <val>      Set sampling temperature (0.0 = greedy, default 0.7)
;;   /max <n>         Set max tokens per reply (default 256)
;;   /system <text>   Change system prompt and reset conversation
;;   /history         Print conversation turns
;;   /help            Show commands
;;   /quit            Exit chatbot (or press Ctrl-D)

(import "llm")

;; -------------------- CLI Argument Parsing --------------------

(define *chat-model-id*    "Qwen/Qwen3-0.6B")
(define *chat-device*      (torch-default-device))
(define *chat-dtype*       (if (eq? *chat-device* 'cpu) 'float32 'bfloat16))
(define *chat-gui?*        #f)
(define *chat-think?*      #f)
(define *chat-temp*        0.7)
(define *chat-top-k*       40)
(define *chat-top-p*       0.9)
(define *chat-rep-pen*     1.08)
(define *chat-max-tokens*  256)
(define *chat-once-prompt* #f)
(define *chat-system*      "You are a concise, helpful AI assistant running natively inside LiTorch.")

(let lp ((xs *args*))
  (when (pair? xs)
    (let ((a (car xs)))
      (cond
        ((and (string=? a "--model") (pair? (cdr xs)))
         (setq *chat-model-id* (cadr xs))
         (lp (cddr xs)))
        ((string=? a "--gui")
         (setq *chat-gui?* #t)
         (lp (cdr xs)))
        ((string=? a "--think")
         (setq *chat-think?* #t)
         (lp (cdr xs)))
        ((string=? a "--cpu")
         (setq *chat-device* 'cpu *chat-dtype* 'float32)
         (lp (cdr xs)))
        ((and (string=? a "--temp") (pair? (cdr xs)))
         (setq *chat-temp* (string->number (cadr xs)))
         (lp (cddr xs)))
        ((and (string=? a "--max") (pair? (cdr xs)))
         (setq *chat-max-tokens* (inexact->exact (string->number (cadr xs))))
         (lp (cddr xs)))
        ((and (string=? a "--system") (pair? (cdr xs)))
         (setq *chat-system* (cadr xs))
         (lp (cddr xs)))
        ((and (string=? a "--once") (pair? (cdr xs)))
         (setq *chat-once-prompt* (cadr xs))
         (lp (cddr xs)))
        ((or (string=? a "-h") (string=? a "--help"))
         (println "Usage: ./litorch examples/deep-learning/llm_chatbot_demo.scm [options]")
         (println "  --model <repo|alias>   HF repo or alias (default: Qwen/Qwen3-0.6B)")
         (println "  --gui                  Open interactive Qt 6 chat window")
         (println "  --think                Enable Qwen3 <think>...</think> reasoning")
         (println "  --cpu                  Force CPU float32 inference")
         (println "  --temp <float>         Sampling temperature (default: 0.7; 0 = greedy)")
         (println "  --max <int>            Max new tokens per reply (default: 256)")
         (println "  --system <text>        Custom system prompt")
         (println "  --once <prompt>        Run a single prompt and exit")
         (exit 0))
        (else (lp (cdr xs)))))))

;; -------------------- String Helpers --------------------

(define (%chat-trim s)
  (let ((n (string-length s)))
    (let* ((st (let lp ((i 0))
                 (if (or (>= i n) (not (memq (string-ref s i) '(#\space #\tab #\newline #\return))))
                     i (lp (+ i 1)))))
           (en (let lp ((i (- n 1)))
                 (if (or (< i st) (not (memq (string-ref s i) '(#\space #\tab #\newline #\return))))
                     (+ i 1) (lp (- i 1))))))
      (substring s st en))))

(define (%chat-starts-with? s pfx)
  (let ((ns (string-length s)) (np (string-length pfx)))
    (and (>= ns np) (string=? (substring s 0 np) pfx))))

;; -------------------- Load Model & Tokenizer --------------------

(println (format "=== LiTorch Native LLM Chatbot (~a on ~a / ~a) ==="
                 *chat-model-id* *chat-device* *chat-dtype*))
(define *chat-bundle*
  (llm-load *chat-model-id* 'device *chat-device* 'dtype *chat-dtype*))
(define *chat-model* (dict-ref *chat-bundle* 'model))
(define *chat-tok*   (dict-ref *chat-bundle* 'tokenizer))

;; Conversation history as list of `(role . content)` pairs
(define *chat-history* (list (cons 'system *chat-system*)))

(define (chat-reset!)
  (setq *chat-history* (list (cons 'system *chat-system*))))

(define (chat-turn! user-text on-chunk)
  "Append `user-text`, run KV-cached generation streaming chunks to `(on-chunk str)`,
append assistant reply to `*chat-history*`, and return `(list reply n-tokens elapsed-ms)`."
  (setq *chat-history* (append *chat-history* (list (cons 'user user-text))))
  (let* ((arch   (field *chat-model* 'arch))
         (tmpl   (cond ((string=? arch "llama") 'llama3)
                       ((or (string=? arch "mistral") (string=? arch "mistral3")) 'mistral)
                       (else 'chatml)))
         (prompt (llm-format-chat *chat-history* 'template tmpl 'thinking? *chat-think?*))
         (p-ids  (*chat-tok* 'encode prompt))
         (n-p    (length p-ids))
         (eoses  (*chat-tok* 'eos-ids))
         (n-gen  0)
         (t0     (time-ms))
         (out-ids
           (*chat-model* 'generate p-ids
                         'max-new-tokens     *chat-max-tokens*
                         'temperature        *chat-temp*
                         'top-k              *chat-top-k*
                         'top-p              *chat-top-p*
                         'repetition-penalty *chat-rep-pen*
                         'eos-ids            eoses
                         'on-token           (lambda (tid)
                                               (setq n-gen (+ n-gen 1))
                                               (when (procedure? on-chunk)
                                                 (on-chunk (*chat-tok* 'decode (list tid) #f))))))
         (dt-ms  (max 1.0 (- (time-ms) t0)))
         (new-ids (let lp ((xs out-ids) (k n-p))
                    (if (or (<= k 0) (null? xs)) xs (lp (cdr xs) (- k 1)))))
         (reply  (%chat-trim (*chat-tok* 'decode new-ids #t))))
    (setq *chat-history* (append *chat-history* (list (cons 'assistant reply))))
    (list reply n-gen dt-ms)))

;; -------------------- Mode 1: Single-Shot CLI (`--once`) --------------------

(define (run-once-mode! prompt)
  (display "\nAssistant> ")
  (let* ((res   (chat-turn! prompt (lambda (chunk) (display chunk))))
         (ntok  (cadr res))
         (dt-ms (caddr res))
         (tps   (/ (* 1000.0 ntok) dt-ms)))
    (newline)
    (println (format "[~a tokens in ~a ms (~a tok/s)]"
                     ntok (inexact->exact (round dt-ms)) (/ (round (* tps 10.0)) 10.0)))))

;; -------------------- Mode 2: Interactive Terminal Chat --------------------

(define (print-chat-help)
  (println "Commands:")
  (println "  /reset          Clear conversation history")
  (println "  /think          Toggle Qwen3 <think> reasoning (currently:" *chat-think?* ")")
  (println "  /temp <val>     Set temperature (currently:" *chat-temp* "; 0 = greedy)")
  (println "  /max <n>        Set max tokens per reply (currently:" *chat-max-tokens* ")")
  (println "  /system <text>  Update system prompt & reset")
  (println "  /history        Show conversation history")
  (println "  /quit           Exit (or Ctrl-D)"))

(define (run-terminal-chat!)
  (println "Type a message and press Enter. Type /help for commands, /quit or Ctrl-D to exit.\n")
  (let loop ()
    (let ((raw (read-line "You> ")))
      (when (string? raw)
        (let ((line (%chat-trim raw)))
          (cond
            ((= (string-length line) 0) (loop))
            ((or (string=? line "/quit") (string=? line "/exit") (string=? line ":q"))
             (println "Bye!"))
            ((string=? line "/help")
             (print-chat-help)
             (loop))
            ((string=? line "/reset")
             (chat-reset!)
             (println "[Conversation reset]\n")
             (loop))
            ((string=? line "/think")
             (setq *chat-think?* (not *chat-think?*))
             (println "[Thinking mode:" *chat-think?* "]\n")
             (loop))
            ((%chat-starts-with? line "/temp ")
             (let ((v (string->number (%chat-trim (substring line 6 (string-length line))))))
               (if (number? v)
                   (begin (setq *chat-temp* (* 1.0 v)) (println "[Temperature:" *chat-temp* "]\n"))
                   (println "[Invalid temperature]\n")))
             (loop))
            ((%chat-starts-with? line "/max ")
             (let ((v (string->number (%chat-trim (substring line 5 (string-length line))))))
               (if (and (number? v) (> v 0))
                   (begin (setq *chat-max-tokens* (inexact->exact (round v)))
                          (println "[Max new tokens:" *chat-max-tokens* "]\n"))
                   (println "[Invalid max tokens]\n")))
             (loop))
            ((%chat-starts-with? line "/system ")
             (setq *chat-system* (%chat-trim (substring line 8 (string-length line))))
             (chat-reset!)
             (println "[System prompt updated and conversation reset]\n")
             (loop))
            ((string=? line "/history")
             (for-each (lambda (m) (println (format "  [~a] ~a" (car m) (cdr m)))) *chat-history*)
             (newline)
             (loop))
            (else
             (display "Assistant> ")
             (let* ((res   (chat-turn! line (lambda (chunk) (display chunk))))
                    (ntok  (cadr res))
                    (dt-ms (caddr res))
                    (tps   (/ (* 1000.0 ntok) dt-ms)))
               (println (format "\n[~a tok | ~a ms | ~a tok/s]\n"
                                ntok (inexact->exact (round dt-ms))
                                (/ (round (* tps 10.0)) 10.0))))
             (loop))))))))

;; -------------------- Mode 3: Sleek Qt 6 GUI Chat Window (`--gui`) --------------------

(define (run-gui-chat!)
  (import "gui")
  (let* ((app       (Application))
         (win       (Window (format "LiTorch LLM Chat — ~a (~a)" *chat-model-id* *chat-device*) 760 580))
         (log       (TextEdit))
         (input     (LineEdit))
         (btn-send  (Button "Send"))
         (chk-think (CheckBox "Think"))
         (btn-clear (Button "Reset"))
         (status    (Label (format "Ready | ~a on ~a (~a)" *chat-model-id* *chat-device* *chat-dtype*)))
         (busy?     #f))
    (win 'set-style!
      "QWidget { background: #0f172a; color: #f1f5f9; font-family: 'DejaVu Sans', sans-serif; font-size: 13px; }
       QTextEdit { background: #111827; color: #e2e8f0; border: 1px solid #334155; border-radius: 6px; padding: 8px; }
       QLineEdit { background: #1e293b; color: #f8fafc; border: 1px solid #475569; border-radius: 6px; padding: 7px 10px; }
       QPushButton { background: #2563eb; color: #ffffff; border: none; border-radius: 6px; padding: 7px 14px; font-weight: bold; }
       QPushButton:hover { background: #3b82f6; }
       QCheckBox { color: #cbd5e1; spacing: 6px; }")
    (log 'set-readonly! #t)
    (log 'append! (format "[System] Loaded ~a on ~a (~a). Ask anything!\n"
                          *chat-model-id* *chat-device* *chat-dtype*))
    (input 'set-placeholder! "Ask Qwen3 anything and press Enter...")
    (chk-think 'set-checked! *chat-think?*)
    (chk-think 'on-toggle (lambda (b) (setq *chat-think?* b)))
    (btn-clear 'set-style! "QPushButton { background: #334155; color: #e2e8f0; } QPushButton:hover { background: #475569; }")
    (status 'set-style! "color: #94a3b8; font-size: 11px; padding: 2px 4px;")

    (define (send-current!)
      (unless busy?
        (let ((msg (%chat-trim (input 'text))))
          (when (> (string-length msg) 0)
            (setq busy? #t)
            (input 'set-text! "")
            (log 'append! (format "You: ~a\n" msg))
            (status 'set-text! "Generating...")
            (app 'process-events)
            (let* ((res   (chat-turn! msg (lambda (_c) (app 'process-events))))
                   (reply (car res))
                   (ntok  (cadr res))
                   (dt-ms (caddr res))
                   (tps   (/ (* 1000.0 ntok) dt-ms)))
              (log 'append! (format "Assistant: ~a\n" reply))
              (status 'set-text! (format "Done | ~a tokens in ~a ms (~a tok/s)"
                                         ntok (inexact->exact (round dt-ms))
                                         (/ (round (* tps 10.0)) 10.0))))
            (setq busy? #f)))))

    (btn-send 'on-click send-current!)
    (input 'on-return send-current!)
    (btn-clear 'on-click
      (lambda ()
        (chat-reset!)
        (log 'set-text! "[System] Conversation reset.\n")
        (status 'set-text! "Conversation reset")))

    (let* ((row  (HBox input btn-send chk-think btn-clear))
           (root (VBox log row status)))
      (row 'set-spacing! 8)
      (root 'set-spacing! 8)
      (root 'set-margins! 12)
      (win 'set-layout! root))
    (win 'show)
    (unless *interactive*
      (app 'run))
    win))

;; -------------------- Entry Point --------------------

(cond
  (*chat-once-prompt* (run-once-mode! *chat-once-prompt*))
  (*chat-gui?*        (run-gui-chat!))
  (else               (run-terminal-chat!)))
