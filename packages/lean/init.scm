;; ============================================================================
;; lib/lean.scm — Persistent Lean 4 Interactive Theorem-Proving & Proof-MDP Bridge
;; ============================================================================
;;
;; Load via: (import "lean")
;;
;; Connects LiTorch over a sub-millisecond persistent POSIX pipe to the native
;; Lean 4 tactic JSON-RPC server (`build/lean_tactic_server`, built via
;; `./scripts/setup_lean.sh`).
;;
;; Provides:
;;   LeanServer              — Persistent Lean 4 kernel server (`start`, `tactic`, `ping`, `clear!`, `close!`)
;;   ProofState              — Immutable branching proof-state handle (`goals`, `goal-text`, `solved?`, `step`, `tactic-history`)
;;   lean-best-first-search  — Pluggable neural/world-model-guided Best-First proof search
;;   lean-transition->jsonl  — Export `(state_t, tactic, state_t1)` transitions to CWM-style JSONL
;;
;; Quick start:
;;   (import "lean")
;;   (define L  (LeanServer))
;;   (define s0 (L 'start "∀ a b : Nat, a + b = b + a"))
;;   (define s1 (s0 'step "intro a b"))
;;   (define s2 (s1 'step "exact Nat.add_comm a b"))
;;   (println "Solved?" (s2 'solved?) "Proof:" (s2 'tactic-history))
;;   (L 'close!)

;; ==================== 1. Native POSIX Persistent Pipe Bridge ====================

(define-native-module
  (c-include "<unistd.h>" "<sys/wait.h>" "<cstdio>" "<cstdlib>" "<cstring>" "<unordered_map>")
  ((%lean-ipc-cmd (op int) (handle int) (arg1 string) (arg2 string) -> string)
   "Unified native POSIX pipe IPC for persistent Lean 4 tactic server (op: 0=open, 1=rpc, 2=close)."
   (c-inline
     "[&]() -> std::string {
        struct LeanProc {
            pid_t pid = -1;
            FILE* to_child = nullptr;
            FILE* from_child = nullptr;
        };
        static std::unordered_map<int64_t, LeanProc> g_procs;
        static int64_t g_next_id = 1;

        if (v_op == 0) {
            int p_in[2], p_out[2];
            if (pipe(p_in) != 0) throw litorch::LispError(\"lean: pipe(in) failed\");
            if (pipe(p_out) != 0) { close(p_in[0]); close(p_in[1]); throw litorch::LispError(\"lean: pipe(out) failed\"); }
            pid_t pid = fork();
            if (pid < 0) {
                close(p_in[0]); close(p_in[1]); close(p_out[0]); close(p_out[1]);
                throw litorch::LispError(\"lean: fork() failed\");
            }
            if (pid == 0) {
                dup2(p_in[0], 0);
                dup2(p_out[1], 1);
                close(p_in[0]); close(p_in[1]); close(p_out[0]); close(p_out[1]);
                if (!v_arg2.empty()) {
                    setenv(\"ELAN_HOME\", v_arg2.c_str(), 1);
                    std::string old_path = getenv(\"PATH\") ? getenv(\"PATH\") : \"\";
                    std::string new_path = v_arg2 + \"/bin:\" + old_path;
                    setenv(\"PATH\", new_path.c_str(), 1);
                }
                execl(v_arg1.c_str(), v_arg1.c_str(), (char*)nullptr);
                _exit(127);
            }
            close(p_in[0]);
            close(p_out[1]);
            LeanProc lp;
            lp.pid = pid;
            lp.to_child = fdopen(p_in[1], \"w\");
            lp.from_child = fdopen(p_out[0], \"r\");
            int64_t id = g_next_id++;
            g_procs[id] = lp;
            return std::to_string(id);
        } else if (v_op == 1) {
            auto it = g_procs.find(v_handle);
            if (it == g_procs.end() || !it->second.to_child || !it->second.from_child) {
                throw litorch::LispError(\"lean: server process is closed\");
            }
            LeanProc& lp = it->second;
            std::string line = v_arg1 + \"\\n\";
            if (std::fwrite(line.data(), 1, line.size(), lp.to_child) != line.size() ||
                std::fflush(lp.to_child) != 0) {
                throw litorch::LispError(\"lean: failed writing to Lean tactic server\");
            }
            char* buf = nullptr;
            size_t cap = 0;
            long nread = getline(&buf, &cap, lp.from_child);
            if (nread <= 0) {
                if (buf) std::free(buf);
                throw litorch::LispError(\"lean: EOF reading from Lean tactic server\");
            }
            std::string resp(buf, static_cast<size_t>(nread));
            std::free(buf);
            while (!resp.empty() && (resp.back() == '\\n' || resp.back() == '\\r')) resp.pop_back();
            return resp;
        } else {
            auto it = g_procs.find(v_handle);
            if (it != g_procs.end()) {
                LeanProc& lp = it->second;
                if (lp.to_child) {
                    const char* q = \"{\\\"cmd\\\":\\\"quit\\\"}\\n\";
                    (void)std::fwrite(q, 1, std::strlen(q), lp.to_child);
                    std::fflush(lp.to_child);
                    if (lp.from_child) {
                        char* buf = nullptr; size_t cap = 0;
                        (void)getline(&buf, &cap, lp.from_child);
                        if (buf) std::free(buf);
                    }
                    std::fclose(lp.to_child);
                }
                if (lp.from_child) std::fclose(lp.from_child);
                if (lp.pid > 0) {
                    int st = 0;
                    waitpid(lp.pid, &st, 0);
                }
                g_procs.erase(it);
            }
            return \"ok\";
        }
      }()")))

;; ==================== 2. Minimal JSON Encoder & Parser ====================

(define (%lean-json-escape s)
  (let ((n (string-length s)) (out "\""))
    (for* (i 0 n)
      (let ((c (string-ref s i)))
        (cond
          ((eq? c #\\)       (setq out (string-append out "\\\\")))
          ((eq? c #\")       (setq out (string-append out "\\\"")))
          ((eq? c #\newline) (setq out (string-append out "\\n")))
          ((eq? c #\tab)     (setq out (string-append out "\\t")))
          ((eq? c #\return)  (setq out (string-append out "\\r")))
          (else              (setq out (string-append out (substring s i (+ i 1))))))))
    (string-append out "\"")))

(define (%lean-json-parse s)
  "Parse a JSON string into LiTorch Dicts, lists, strings, numbers, #t/#f."
  (let ((n (string-length s)) (pos 0))
    (define (skip-ws)
      (while (and (< pos n)
                  (let ((c (string-ref s pos)))
                    (or (eq? c #\space) (eq? c #\tab) (eq? c #\newline) (eq? c #\return))))
        (setq pos (+ pos 1))))
    (define (parse-str)
      (setq pos (+ pos 1)) ; skip opening "
      (let ((out ""))
        (while (and (< pos n) (not (eq? (string-ref s pos) #\")))
          (let ((c (string-ref s pos)))
            (if (and (eq? c #\\) (< (+ pos 1) n))
                (let ((nxt (string-ref s (+ pos 1))))
                  (setq pos (+ pos 2))
                  (cond
                    ((eq? nxt #\n) (setq out (string-append out "\n")))
                    ((eq? nxt #\t) (setq out (string-append out "\t")))
                    ((eq? nxt #\r) (setq out (string-append out "\r")))
                    ((eq? nxt #\") (setq out (string-append out "\"")))
                    ((eq? nxt #\\) (setq out (string-append out "\\")))
                    ((eq? nxt #\/) (setq out (string-append out "/")))
                    ((and (eq? nxt #\u) (<= (+ pos 4) n))
                     ;; Keep unicode escape readable or decode basic ASCII
                     (setq pos (+ pos 4) out (string-append out "?")))
                    (else (setq out (string-append out (substring s (- pos 1) pos))))))
                (begin
                  (setq out (string-append out (substring s pos (+ pos 1)))
                        pos (+ pos 1))))))
        (when (< pos n) (setq pos (+ pos 1))) ; skip closing "
        out))
    (define (parse-val)
      (skip-ws)
      (if (>= pos n)
          #f
          (let ((c (string-ref s pos)))
            (cond
              ((eq? c #\") (parse-str))
              ((eq? c #\{)
               (setq pos (+ pos 1))
               (let ((d (make-dict)))
                 (skip-ws)
                 (if (and (< pos n) (eq? (string-ref s pos) #\}))
                     (begin (setq pos (+ pos 1)) d)
                     (let loop ()
                       (skip-ws)
                       (let ((k (parse-str)))
                         (skip-ws)
                         (when (and (< pos n) (eq? (string-ref s pos) #\:)) (setq pos (+ pos 1)))
                         (let ((v (parse-val)))
                           (dict-set! d k v))
                         (skip-ws)
                         (cond
                           ((and (< pos n) (eq? (string-ref s pos) #\,))
                            (setq pos (+ pos 1)) (loop))
                           ((and (< pos n) (eq? (string-ref s pos) #\}))
                            (setq pos (+ pos 1)) d)
                           (else d)))))))
              ((eq? c #\[)
               (setq pos (+ pos 1))
               (let ((acc '()))
                 (skip-ws)
                 (if (and (< pos n) (eq? (string-ref s pos) #\]))
                     (begin (setq pos (+ pos 1)) '())
                     (let loop ()
                       (setq acc (cons (parse-val) acc))
                       (skip-ws)
                       (cond
                         ((and (< pos n) (eq? (string-ref s pos) #\,))
                          (setq pos (+ pos 1)) (loop))
                         ((and (< pos n) (eq? (string-ref s pos) #\]))
                          (setq pos (+ pos 1)) (reverse acc))
                         (else (reverse acc)))))))
              ((and (<= (+ pos 4) n) (string=? (substring s pos (+ pos 4)) "true"))
               (setq pos (+ pos 4)) #t)
              ((and (<= (+ pos 5) n) (string=? (substring s pos (+ pos 5)) "false"))
               (setq pos (+ pos 5)) #f)
              ((and (<= (+ pos 4) n) (string=? (substring s pos (+ pos 4)) "null"))
               (setq pos (+ pos 4)) #f)
              (else
               (let ((start pos))
                 (while (and (< pos n)
                             (let ((ch (string-ref s pos)))
                               (not (or (eq? ch #\,) (eq? ch #\}) (eq? ch #\])
                                        (eq? ch #\space) (eq? ch #\tab)
                                        (eq? ch #\newline) (eq? ch #\return)))))
                   (setq pos (+ pos 1)))
                 (string->number (substring s start pos))))))))
    (parse-val)))

;; ==================== 3. ProofState & LeanServer OOP Classes ====================

(define-class ProofState ()
  "Immutable handle to a Lean 4 tactic proof state (supports O(1) branching & backtracking)."
  (fields
    (server #f)
    (state-id -1)
    (goals '())
    (num-goals 0)
    (solved? #f)
    (valid? #t)
    (error-msg "")
    (parent #f)
    (tactic #f)
    (depth 0))

  (constructor (srv sid gs slv val? err par tac dep)
    (setq server srv state-id sid goals gs num-goals (length gs)
          solved? slv valid? val? error-msg err parent par tactic tac depth dep))

  (method (goals) goals)
  (method (num-goals) num-goals)
  (method (solved?) solved?)
  (method (valid?) valid?)
  (method (error) error-msg)
  (method (depth) depth)

  (method (goal-text)
    "Return a single clean text string representing all open Lean goals (or \"QED\" if solved)."
    (cond
      (solved? "QED")
      ((null? goals) "QED")
      (else (string-join goals "\n---\n"))))

  (method (step tactic-str)
    "Apply Lean 4 tactic `tactic-str` to this proof state and return a new `ProofState`."
    (server 'tactic self tactic-str))

  (method (tactic-history)
    "Return the ordered list of tactics from the initial goal to this state."
    (let loop ((cur self) (acc '()))
      (if (or (not cur) (not (field cur 'tactic)))
          acc
          (loop (field cur 'parent) (cons (field cur 'tactic) acc))))))

(define (%lean-default-binary)
  (or (resolve-load-path "build/lean_tactic_server")
      (and (file-exists? "build/lean_tactic_server") "build/lean_tactic_server")
      (error "lib/lean.scm: build/lean_tactic_server not found — run `./scripts/setup_lean.sh`")))

(define (%lean-default-elan)
  (or (resolve-load-path ".opt/elan")
      (and (file-exists? ".opt/elan/bin/lean") ".opt/elan")
      ""))

(define-class LeanServer ()
  "Persistent Lean 4 interactive tactic JSON-RPC server."
  (fields
    (handle -1)
    (binary "")
    (elan-home "")
    (alive? #f))

  (constructor args
    (let ((bin (%lean-default-binary))
          (eh  (%lean-default-elan)))
      (let loop ((xs args))
        (when (and (pair? xs) (pair? (cdr xs)))
          (cond ((eq? (car xs) 'binary)    (setq bin (cadr xs)))
                ((eq? (car xs) 'elan-home) (setq eh (cadr xs))))
          (loop (cddr xs))))
      (setq binary bin elan-home eh)
      (let ((hid (string->number (%lean-ipc-cmd 0 0 bin eh))))
        (setq handle hid alive? #t))))

  (method (%rpc json-str)
    (unless alive? (error "LeanServer: server is closed"))
    (%lean-json-parse (%lean-ipc-cmd 1 handle json-str "")))

  (method (ping)
    "Verify the Lean 4 server is responsive and return its Lean version string."
    (let ((r (self '%rpc "{\"cmd\":\"ping\"}")))
      (dict-ref r "lean_version" "unknown")))

  (method (start goal-str)
    "Open a new theorem goal (e.g. `\"∀ a b : Nat, a + b = b + a\"`) and return its root `ProofState`."
    (let* ((req (format "{\"cmd\":\"start\",\"goal\":~a}" (%lean-json-escape goal-str)))
           (r   (self '%rpc req)))
      (if (dict-ref r "ok" #f)
          (ProofState self (dict-ref r "state_id") (dict-ref r "goals" '())
                      (dict-ref r "solved" #f) #t "" #f #f 0)
          (ProofState self -1 '() #f #f (dict-ref r "error" "start failed") #f #f 0))))

  (method (tactic state tactic-str)
    "Apply `tactic-str` to `ProofState` `state` (non-destructively) and return the resulting `ProofState`."
    (let* ((sid (if (is-a? state ProofState) (field state 'state-id) state))
           (dep (if (is-a? state ProofState) (+ (field state 'depth) 1) 1))
           (req (format "{\"cmd\":\"tactic\",\"state_id\":~a,\"tactic\":~a}"
                        sid (%lean-json-escape tactic-str)))
           (r   (self '%rpc req)))
      (if (dict-ref r "ok" #f)
          (ProofState self (dict-ref r "state_id") (dict-ref r "goals" '())
                      (dict-ref r "solved" #f) #t "" state tactic-str dep)
          (ProofState self -1 (if (is-a? state ProofState) (field state 'goals) '())
                      #f #f (dict-ref r "error" "tactic failed") state tactic-str dep))))

  (method (clear!)
    "Clear saved states on the Lean 4 server to reclaim memory between theorem episodes."
    (self '%rpc "{\"cmd\":\"clear\"}")
    self)

  (method (close!)
    "Shut down the persistent Lean 4 tactic server cleanly."
    (when alive?
      (%lean-ipc-cmd 2 handle "" "")
      (setq alive? #f handle -1))
    self))

;; ==================== 4. Proof-Transition JSONL Recorder ====================

(define (lean-transition->jsonl episode step-idx state-t tactic-str state-t1)
  "Serialize one kernel-verified `(state_t, tactic, state_t1)` transition to a CWM-style JSONL line."
  (format "{\"episode\":~a,\"t\":~a,\"state_t\":~a,\"num_goals_t\":~a,\"tactic\":~a,\"valid\":~a,\"solved\":~a,\"num_goals_t1\":~a,\"state_t1\":~a,\"error\":~a}"
          (%lean-json-escape (format "~a" episode))
          step-idx
          (%lean-json-escape (state-t 'goal-text))
          (state-t 'num-goals)
          (%lean-json-escape tactic-str)
          (if (state-t1 'valid?) "true" "false")
          (if (state-t1 'solved?) "true" "false")
          (state-t1 'num-goals)
          (%lean-json-escape (if (state-t1 'valid?) (state-t1 'goal-text) (state-t 'goal-text)))
          (%lean-json-escape (state-t1 'error))))

;; ==================== 5. Pluggable Best-First Proof Search ====================

(define (lean-best-first-search server goal-str tactics scorer . opts)
  "Search for a kernel-verified Lean 4 proof of `goal-str` using Best-First Search guided by `scorer`.
  `tactics` : list of candidate tactic strings OR `(lambda (proof-state) -> list-of-tactics)`
  `scorer`  : `(lambda (proof-state tactic-str) -> numeric score)` (higher = try sooner!)
Options: `['max-expansions 48]` `['max-depth 6]` `['on-transition (lambda (s0 tac s1) ...)]`.
Returns a Dict with `'solved?`, `'proof` (tactic list), `'expansions`, `'final-state`, `'error`."
  (let ((max-exp 48) (max-dep 6) (on-trans #f))
    (let loop ((xs opts))
      (when (and (pair? xs) (pair? (cdr xs)))
        (cond ((eq? (car xs) 'max-expansions) (setq max-exp (cadr xs)))
              ((eq? (car xs) 'max-depth)      (setq max-dep (cadr xs)))
              ((eq? (car xs) 'on-transition)  (setq on-trans (cadr xs))))
        (loop (cddr xs))))
    (let ((root (server 'start goal-str))
          (res  (make-dict)))
      (if (not (root 'valid?))
          (begin
            (dict-set! res 'solved? #f)
            (dict-set! res 'proof '())
            (dict-set! res 'expansions 0)
            (dict-set! res 'error (root 'error))
            res)
          (let ((visited (make-dict))
                (expansions 0)
                (solved-state #f))
            (define (insert-desc item q)
              (if (or (null? q) (>= (car item) (caar q)))
                  (cons item q)
                  (cons (car q) (insert-desc item (cdr q)))))
            (define (enqueue-children st q)
              (if (>= (st 'depth) max-dep)
                  q
                  (let ((cands (if (procedure? tactics) (tactics st) tactics)))
                    (fold-left
                      (lambda (acc tac)
                        (insert-desc (list (scorer st tac) st tac) acc))
                      q cands))))
            (dict-set! visited (root 'goal-text) #t)
            (let loop ((open (enqueue-children root '())))
              (when (and (pair? open) (< expansions max-exp) (not solved-state))
                (let* ((item (car open))
                       (st   (cadr item))
                       (tac  (caddr item))
                       (rest (cdr open))
                       (nxt  (st 'step tac)))
                  (setq expansions (+ expansions 1))
                  (when on-trans (on-trans st tac nxt))
                  (cond
                    ((and (nxt 'valid?) (nxt 'solved?))
                     (setq solved-state nxt))
                    ((and (nxt 'valid?) (not (dict-has? visited (nxt 'goal-text))))
                     (dict-set! visited (nxt 'goal-text) #t)
                     (loop (enqueue-children nxt rest)))
                    (else
                     (loop rest))))))
            (dict-set! res 'solved? (and solved-state #t))
            (dict-set! res 'proof (if solved-state (solved-state 'tactic-history) '()))
            (dict-set! res 'expansions expansions)
            (dict-set! res 'final-state (or solved-state root))
            res)))))
