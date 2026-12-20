# Remote Interactive Sessions & Cluster Monitor (`packages/remote_session`)

`packages/remote_session` lets you launch and control a **remote LiTorch compute session** (on a GPU workstation, SSH server, or Slurm HPC cluster) directly from your **local Live LiTorch REPL**, while rendering **local interactive Qt 6 graphics, live metric curves, streamed 2D PyTorch tensor/simulation frames, and live parameter controls** on your laptop or desktop.

```scheme
(import "remote_session" as 'rs)
```

Try the end-to-end interactive demo (remote neural network training + live 2D decision-boundary streaming + live learning-rate slider):
```bash
./litorch examples/system/remote_session_demo.scm
```

---

## Connecting to Remote Machines

### 1. SSH GPU Workstation / Cloud VM
```scheme
(define s (rs.connect 'host "user@gpu-box.lab.org"
                      'workdir "~/Projects/litorch"
                      'cmd "./litorch"
                      'gpu 0                          ; sets CUDA_VISIBLE_DEVICES=0 / ZE_AFFINITY_MASK=0
                      'env '(("OMP_NUM_THREADS" . "8"))
                      'setup "source ~/.bashrc"       ; optional conda / module load
                      'port 22
                      'identity "~/.ssh/id_ed25519"
                      'jump "user@bastion.lab.org"    ; optional SSH ProxyJump (-J)
                      'keepalive 30))
```

### 2. Slurm HPC GPU Cluster
Automatically wraps the worker inside `srun --unbuffered ...` over SSH:
```scheme
(define s (rs.connect 'host "user@login.cluster.edu"
                      'slurm '((partition . "gpu")
                               (gres      . "gpu:1")
                               (cpus      . 8)
                               (mem       . "32G")
                               (time      . "04:00:00"))
                      'workdir "/scratch/user/litorch"
                      'cmd "./litorch"))
```

### 3. Direct TCP (`litorch --serve`) or SSH Port Forward
Start on the remote node: `./litorch --serve 9999`
```scheme
(define s (rs.connect 'tcp "192.168.1.42" 9999))
```

### 4. Local Subprocess (Zero-Friction Prototyping)
Runs an isolated child `litorch --worker` using the exact same binary RPC protocol:
```scheme
(define s (rs.connect 'local))
```

---

## Running a Remote Training or Simulation Job with Local Graphics

Upon connecting, `RemoteSession` automatically installs lightweight telemetry primitives on the remote machine:
- `(session-param 'name default)` — read a live parameter (updated in real time from local sliders or `(s 'set-param! 'name val)`!).
- `(session-log! 'loss 0.23 'acc 0.91 ...)` — stream scalar metrics for the current step.
- `(session-frame! tensor ['label])` — stream a 2D `[H, W]`, `[H, W, 3]`, or `[3, H, W]` PyTorch Tensor (auto-detached & moved off GPU to CPU float32!).
- `(session-print! "message")` — stream a console log line.
- `(session-done!)` — signal job completion.

```scheme
(s 'define-job!
  ;; 1. Setup code evaluated once on the remote GPU machine:
  '(begin
     (import "nnlib")
     (define dev (if (torch-cuda-available?) 'cuda 'cpu))
     (define net (Sequential (Linear 2 64) (Tanh) (Linear 64 1)))
     (net 'to! dev)
     (define opt (optim-adam (net 'parameters) 0.01)))

  ;; 2. Cooperative step function `(lambda (step) ...)`:
  '(lambda (step)
     (opt 'set-lr! (session-param 'lr 0.01))
     ;; ... forward / backward / step on remote GPU ...
     (session-log! 'loss loss-val 'acc acc-val)
     (when (= (modulo step 5) 0)
       (session-frame! prob-grid 'decision_boundary))))

;; Open local Qt 6 interactive monitor (stays 100% non-blocking in REPL!)
(define mon (s 'monitor 'title "Remote GPU Training" 'cmap 'coolwarm 'log-y? #t))
(mon 'add-param-slider! 'lr "Learning Rate" 0.0005 0.08 0.01 'log? #t)
(mon 'add-remote-button! "Halve LR" '(session-set-param! 'lr (* 0.5 (session-param 'lr 0.01))))

;; Start non-blocking background stepping (local REPL & GUI stay live!)
(s 'start! 'steps-per-tick 5 'interval-ms 30)
```

---

## Controlling the Remote Machine from Your Local REPL

Even while a remote job is actively streaming in the background, every local REPL method safely synchronizes with the in-flight RPC batch:

```scheme
(s 'status)                          ; device, state, step, steps/s, RTT ms
(s 'eval '(+ 1 2 3))                 ; evaluate arbitrary Scheme on remote
(s 'set-param! 'lr 0.002)            ; live-tune hyperparameter on remote
(s 'push! 'batch X-local)            ; binary-stream PyTorch Tensor to remote
(define W (s 'pull 'weights))        ; fetch remote GPU tensor to local CPU
(s 'load-local-file! "my_model.scm") ; run a local script directly on remote (no scp!)
(s 'upload-file! "a.scm" "/tmp/a.scm")
(s 'download-file! "/tmp/ckpt.pt" "ckpt.pt")
(s 'pause!) / (s 'resume!) / (s 'step! 10) / (s 'reset!) / (s 'stop!)
(s 'metric-history 'loss)            ; fetch full streamed metric history locally
(s 'latest-frame 'decision_boundary) ; inspect latest streamed frame tensor
(s 'repl)                            ; enter interactive `remote[cuda]>` sub-REPL (:q to exit)
(s 'close)
```

---

## Automated Tests

```bash
QT_QPA_PLATFORM=offscreen ./litorch tests/test_remote_session.scm
```
