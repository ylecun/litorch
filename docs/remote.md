# Remote Interpreters & Parallel RPC (`lib/remote.scm`)

Inspired by Lush's `RemoteLush` (`remote-lush`), LiTorch provides a built-in binary RPC layer (`src/remote.{hpp,cpp}`) and a Scheme OOP library (`lib/remote.scm`) for spawning and communicating with other LiTorch interpreter processes — locally, over SSH on remote machines, or over TCP sockets.

Unlike text-only RPC protocols, LiTorch's binary wire format transfers **every Lisp value AND PyTorch `Tensor`s natively with bit-exact fidelity**, including tensors embedded directly inside quasiquoted expressions.

---

## Quick Start

Load the library with `(import "remote")` (or `(libload "remote")`):

```scheme
(import "remote")

;; 1. Spawn a local child interpreter (`litorch --worker`)
(define r (RemoteLiTorch))        ; alias: (remote-litorch)

(r 'eval '(+ 1 2 3))              ; => 6
(r 'eval "(map (lambda (x) (* x x)) '(1 2 3 4))") ; => (1 4 9 16)

;; 2. Transfer PyTorch Tensors with exact binary fidelity
(define A (tensor '((1.0 2.0) (3.0 4.0))))
(define B (tensor '((5.0 6.0) (7.0 8.0))))
(r 'eval `(tensor-matmul ,A ,B))  ; => 2x2 Tensor ((19 22) (43 50))

;; 3. Remote state & function calls
(r 'set! 'weights (tensor-randn '(64 64)))
(r 'exec '(define (scale-w k) (tensor-mul weights k)))
(define scaled (r 'call 'scale-w 0.5))

(r 'close)
```

---

## Transports

### 1. Local Child Process (POSIX Pipes)
Spawns the current `litorch` binary (or a custom executable) with `--worker` connected over bidirectional POSIX pipes (`pipe` + `fork` + `execvp`):

```scheme
(define r (RemoteLiTorch))
(define r2 (RemoteLiTorch 'cmd "/path/to/litorch"))
```

### 2. Remote Machine over SSH
Spawns `ssh -T [ssh-opts...] <host> "<cmd> --worker"` using your SSH keys/agent (with TTY allocation disabled so the binary RPC stream stays clean):

```scheme
(define gpu (RemoteLiTorch 'host "user@gpu-box.example.com"
                           'cmd  "/home/user/litorch/litorch"
                           'ssh-opts '("-p" "2222")))

(gpu 'eval '(torch-devices))          ; => (cpu cuda) or (cpu xpu)
(gpu 'import "nnlib")
(gpu 'close)
```

### 3. Persistent TCP Server (`--serve`) & Client (`'connect`)
Start a LiTorch interpreter listening on a TCP port on a remote (or local) machine:

```bash
# Listen on all interfaces, port 9999 (handles sequential clients)
./litorch --serve 9999

# Bind to a specific interface/address
./litorch --serve 127.0.0.1:9999

# Serve a single client connection and exit cleanly
./litorch --serve-once 127.0.0.1:9999
```

You can also start a TCP server from inside a running LiTorch script or REPL:

```scheme
(remote-serve "0.0.0.0" 9999)        ; serve forever
(remote-serve "127.0.0.1" 9999 #t)   ; once?=#t: serve 1 client then return
```

Then connect from any client machine:

```scheme
(define srv (RemoteLiTorch 'connect "192.168.1.10" 9999))
(srv 'eval '(+ 40 2))                ; => 42
(srv 'close)
```

> **Note:** TCP mode uses unencrypted binary frames (`TCP_NODELAY` enabled). Over untrusted networks, prefer SSH transport (`'host "user@box"`) or an SSH port-forward tunnel (`ssh -L 9999:127.0.0.1:9999 user@box`).

---

## `RemoteLiTorch` API (`lib/remote.scm`)

`remote-litorch` is provided as a Lush-style alias for `RemoteLiTorch`.

| Method | Description |
|---|---|
| `(r 'eval expr-or-str)` | Synchronously evaluate a Scheme AST (which may contain embedded `Tensor`s via quasiquote) or a source string on the remote interpreter and return the decoded result. |
| `(r 'exec expr-or-str)` | Same as `'eval`, discarding the return value and returning `#<void>` (Lush-style). |
| `(r 'set! 'sym val)` | Bind global symbol `sym` on the remote interpreter to `val` (any serializable Lisp value or `Tensor`). |
| `(r 'get 'sym)` | Fetch global symbol `sym` from the remote interpreter. |
| `(r 'call 'fn arg1 ...)` | Call remote function `fn` with binary-serialized arguments and return the result. |
| `(r 'load "path")` | Evaluate `(load "path")` on the remote interpreter using its `*load-path*`. |
| `(r 'import "lib")` | Evaluate `(import "lib")` on the remote interpreter (load-once). |
| `(r 'send-eval expr-or-str)` | Asynchronous non-blocking eval dispatch (returns `r`). |
| `(r 'send-set! 'sym val)` | Asynchronous non-blocking `set!` dispatch (returns `r`). |
| `(r 'send-get! 'sym)` | Asynchronous non-blocking `get` dispatch (returns `r`). |
| `(r 'send-call 'fn arg1 ...)` | Asynchronous non-blocking function call dispatch (returns `r`). |
| `(r 'ready? [timeout-ms=0])` | Non-blocking `poll()` check returning `#t` if a response frame is ready to read. |
| `(r 'recv)` | Block until the next queued async response arrives and return its decoded value. |
| `(r 'ping)` | Measure round-trip RPC latency in milliseconds. |
| `(r 'alive?)` | Return `#t` if the connection is open. |
| `(r 'label)` | Return connection description (e.g. `"local:/path/to/litorch"`, `"ssh:gpu-box"`, `"127.0.0.1:9999"`). |
| `(r 'close)` | Send graceful shutdown frame, close file descriptors, and reap local child process. |

### Asynchronous Pipelining

Because `send-*` and `recv` are decoupled, you can pipeline multiple requests to one worker or fan out computations concurrently across many workers:

```scheme
(r 'send-eval '(heavy-job-1))
(r 'send-eval '(heavy-job-2))
;; ... do local work while remote executes ...
(when (r 'ready? 500)
  (define res1 (r 'recv))
  (define res2 (r 'recv)))
```

---

## `WorkerPool` — Parallel Multi-Process / Multi-Machine Execution

`WorkerPool` orchestrates a group of `RemoteLiTorch` workers in parallel by dispatching requests asynchronously to all workers before collecting their responses.

### Constructors
```scheme
;; 4 local worker processes
(define pool (WorkerPool 4))

;; Remote SSH cluster
(define cluster (WorkerPool 'hosts '("user@node1" "user@node2" "user@node3")
                            'cmd   "/path/to/litorch"))

;; Wrap existing RemoteLiTorch handles (e.g., mixed local + SSH + TCP)
(define mixed (WorkerPool 'workers (list r-local r-ssh r-tcp)))
```

### Methods
| Method | Description |
|---|---|
| `(pool 'size)` | Number of workers in the pool. |
| `(pool 'worker i)` | Return the `i`-th `RemoteLiTorch` handle. |
| `(pool 'broadcast expr-or-str)` | Evaluate `expr-or-str` on all workers in parallel and return the list of results. |
| `(pool 'import "nnlib")` | Import a library on all workers in parallel. |
| `(pool 'load "file.scm")` | Load a file on all workers in parallel. |
| `(pool 'scatter-call 'fn args-list)` | Dispatch `(call fn arg...)` to each worker `i` with `(list-ref args-list i)` in parallel and return the list of results. |
| `(pool 'pmap 'fn items)` | Map remote function `fn` over `items` across all workers in parallel batches, preserving exact input order. |
| `(pool 'close)` | Gracefully shut down all workers. |

See [examples/system/remote_demo.scm](../examples/system/remote_demo.scm) for a complete example demonstrating binary Tensor throughput (~400 MB/s over local pipes) and 4-worker distributed data-parallel gradient averaging.

---

## Binary Wire Protocol & Implementation Notes

- **Framing**: Length-prefixed binary packets (`magic = "LTRP"`, `uint8 op`, `uint32 payload_len`, `payload`) over stdio pipes (`--worker`) or TCP sockets (`--serve`).
- **Worker `stdout` Isolation**: In `--worker` mode, `litorch` duplicates `STDOUT_FILENO` to a private RPC descriptor and redirects `STDOUT_FILENO` → `STDERR_FILENO` *before* initializing the interpreter or `libtorch`. As a result, remote `(println ...)` calls or C++ diagnostic logs go cleanly to stderr and never corrupt the binary RPC stream.
- **Supported Types**:
  - Primitives: `nil`, `void`, `bool`, `int64`, `float64`, `char`, `symbol`, `string`
  - Containers: proper lists (encoded iteratively — stack-safe on deep lists), dotted pairs, `vector`, `dict`
  - **PyTorch `Tensor`**: serialized with exact `dtype` (`uint8`, `int8`, `int16`, `int32`, `int64`, `float16`, `bfloat16`, `float32`, `float64`, `bool`, `complex64`, `complex128`), shape, and raw contiguous bytes (GPU/XPU tensors are automatically moved to CPU contiguous memory during transfer).
- **Error Propagation**: Any uncaught Lisp or PyTorch exception on the remote worker is returned as an error frame and re-thrown locally as a catchable `LispError` (`(try ... (catch err ...))`), leaving the remote worker alive and healthy for subsequent RPCs.

### Low-Level C++ Builtins

`lib/remote.scm` is built on these native C++ builtins registered in `src/remote.cpp`:

- `(remote-spawn-local [exe-path] [extra-args])`
- `(remote-spawn-ssh host [remote-cmd] [ssh-opts])`
- `(remote-connect host port)`
- `(remote-serve [bind-addr] port [once?])`
- `(remote-alive? conn)`, `(remote-label conn)`, `(remote-close! conn)`
- `(remote-send-eval! conn expr-or-str)`, `(remote-send-set! conn sym val)`, `(remote-send-get! conn sym)`, `(remote-send-call! conn fn-sym args-list)`, `(remote-send-ping! conn)`
- `(remote-ready? conn [timeout-ms])`, `(remote-recv! conn)`

<!-- doc-nav -->
---

← Previous: [Audio & Speech DSP](audio.md) · [Documentation Index](README.md) · Next: [Homoiconic DL Compiler](dl_compiler.md) →
