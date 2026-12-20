# System, POSIX & Lisp Shell Library (`packages/os`)

`packages/os` provides a comprehensive, zero-dependency POSIX and OS interaction layer for Linux and macOS backed by a native C++17 extension ([`src/os_ext.cpp`](../src/os_ext.cpp) → `build/liblitorch_os.so`), paired with Pythonic OOP utilities (`Path`, `Process`, `CmdResult`, `TcpSocket`, `TcpServer`, `UdpSocket`) and **first-class Lisp versions of common POSIX shell commands** that return structured Lisp data and compose cleanly in pipelines.

---

## Quick Start

```scheme
;; Option 1 — Namespaced (recommended for scripts & libraries)
(import "os" as 'os)
(os.pwd)
(os.ls "packages" 'long? #t)

;; Option 2 — Global REPL shell mode (use shell commands directly at `litorch>`)
(import "os")
(ls "src")
(find "packages/os" 'name "*.scm" 'type 'file)
(|> "README.md" (grep "^## " _) (head 5))

;; Option 3 — Selective import
(from-import "os" Path ls cd pwd grep find run pipeline sh-pipe |> with-temp-dir)
```

Build the native extension (included automatically in `make` / `make all`):

```bash
make os     # builds build/liblitorch_os.so (~0.2s, zero external dependencies)
```

Run the showcase demo or automated test suite:

```bash
./litorch examples/system/os_shell_demo.scm
./litorch tests/test_os.scm
```

---

## 1. Lisp Versions of Common POSIX Shell Commands

Unlike traditional shells that communicate via untyped text streams, LiTorch's shell commands return structured Lisp values (lists, dicts, strings, integers) so they compose directly with `map`, `filter`, `fold-left`, and the `|>` pipeline macro.

### Directory Navigation & Inspection
| Command | Description |
|---|---|
| `(pwd)` | Current working directory string |
| `(cd [dir])` | Change directory (`(cd)` → `$HOME`, `(cd "-")` → `$OLDPWD`, supports `~`) |
| `(pushd dir)` / `(popd)` / `(dirs)` | Directory stack navigation |
| `(ls [path] ['all? #f] ['long? #f] ['sort 'name\|'size\|'mtime] ['reverse? #f] ['full-path? #f])` | List directory entries (strings or metadata dicts) |
| `(ll [path] ['all? #f] ['sort ...] ['print? #f])` | Long metadata listing (with optional formatted table output) |
| `(tree [path] ['max-depth N] ['all? #f] ['dirs-only? #f])` | Render Unicode ASCII directory tree |
| `(stat path)` / `(lstat path)` | Full POSIX metadata dict (`size`, `mode`, `perms`, `type`, `uid`, `gid`, `user`, `group`, `nlink`, `ino`, `atime`, `mtime`, `ctime`) |
| `(du [path] ['human? #f])` | Recursive disk usage in bytes or human-readable string |
| `(df [path])` | Filesystem capacity dict (`total`, `used`, `free`, `available`, `percent`, `*-human`) |

### File Manipulation & Discovery
| Command | Description |
|---|---|
| `(touch p1 p2 ...)` | Create empty file(s) or update mtime |
| `(mkdir path ['parents? #t] ['mode 493])` | Create directory (recursive by default) |
| `(rmdir path)` | Remove empty directory |
| `(cp src dst ['recursive? #f])` | Copy file or directory tree (preserving permissions) |
| `(mv src dst)` | Move/rename file or directory (handles cross-device fallback) |
| `(rm path ['recursive? #f] ['force? #f])` | Remove file, symlink, or directory tree |
| `(ln target link ['symbolic? #t] ['force? #f])` | Create symbolic or hard link |
| `(chmod mode path)` | Change permissions (integer e.g. `493` or octal string `"755"`) |
| `(chown uid gid path)` | Change owner/group (`-1` leaves unchanged) |
| `(mktemp [prefix] ['dir? #f])` | Create secure unique temp file or directory |
| `(realpath p)` / `(readlink p)` / `(basename p)` / `(dirname p)` | Path resolution & component extraction |
| `(which cmd [dirs])` | Locate executable in `$PATH` |
| `(find [root] ['name "*.scm"] ['iname ...] ['type 'file\|'dir\|'symlink] ['max-depth N] ['min-depth N] ['min-size B] ['max-size B] ['pred fn])` | Recursive search with wildcard, metadata, and arbitrary Lisp predicate `(lambda (path stat-dict) ...)` |

### Text Filters & Diffing
Text commands accept a filename (for file-oriented commands), a `Path` object, a list of lines, or a raw text string:

| Command | Description |
|---|---|
| `(cat p1 p2 ...)` | Read and concatenate files |
| `(tac src)` | Reverse line order |
| `(head src [n])` / `(tail src [n])` | First or last `n` lines (default 10) |
| `(wc src)` | Dict `{lines, words, bytes}` |
| `(grep pat target ['icase? #f] ['invert? #f] ['line-numbers? #f] ['count? #f] ['recursive? #f] ['files-only? #f] ['follow-links? #f])` | ECMAScript regex search across files, directories, line lists, or strings |
| `(sed pat repl src ['icase? #f])` | Regex search-and-replace |
| `(tr from to src ['delete? #f])` | Character translation or deletion |
| `(cut src ['delim "\t"] ['fields '(1)])` | Extract 1-based delimited columns |
| `(sort-lines src ['numeric? #f] ['reverse? #f] ['unique? #f] ['icase? #f] ['key fn])` | Sort lines with optional numeric/key/dedup modes |
| `(uniq src ['count? #f])` | Collapse adjacent duplicates (optionally `(count . line)`) |
| `(nl src [start])` / `(rev src)` / `(paste-lines a b [delim])` | Number lines, reverse chars, paste columns |
| `(diff-lines src1 src2)` | Minimal LCS line diff returning `(('= line) ('- line) ('+ line) ...)` |
| `(tee data path ['append? #f])` | Write `data` to `path` and pass `data` through unchanged |

### Process, Environment, Checksums & Archives
- **Processes & host**: `(ps ['user u] ['match pat])`, `(pgrep pat ['full? #f])`, `(kill-proc pid [sig])`, `(env [key [default]])`, `(export-env! k v)`, `(unset-env! k)`, `(whoami)`, `(id)`, `(hostname)`, `(uname)`, `(uptime)`, `(nproc)`, `(free-mem)`, `(date [fmt [epoch [utc?]]])`, `(sleep sec)`
- **Checksums & archives**: `(sha256sum path)`, `(md5sum path)`, `(tar-create arc srcs ['gzip? ...] ['cwd ...])`, `(tar-extract arc [dest])`, `(tar-list arc)`, `(gzip-file src [dst])`, `(gunzip-file src [dst])`, `(zip-create arc srcs)`, `(unzip-file arc [dest])`

### Composable Pipeline Macros (`|>`, `sh-pipe`, `$`)

```scheme
;; 1. Functional Lisp pipeline (`|>`): threads values through Lisp shell commands & Scheme
(|> '("cherry" "apple" "banana" "apple" "apricot")
    (grep "^a" _)
    (sort-lines 'unique? #t)
    (tee "/tmp/fruits.txt"))
;; => ("apple" "apricot")

;; 2. Real POSIX kernel pipeline (`sh-pipe` via fork/pipe/execvp — zero shell injection!)
(define res (sh-pipe ("printf" "b\na\nc\na\n") ("sort") ("uniq" "-c")))
(res 'ok?)       ;; => #t
(res 'statuses)  ;; => (0 0 0)
(res 'lines)     ;; => ("      2 a" "      1 b" "      1 c")

;; 3. Concise safe argv runner (`$`)
(($ echo "hello" "world") 'text)  ;; => "hello world"
```

---

## 2. `Path` OOP Class, Globbing, Walk & Scoped Contexts

```scheme
(with-temp-dir tmp
  (let* ((root (Path tmp))
         (f    ((root 'join "sub") 'mkdir! #t 'join "notes.txt")))
    (f 'write-text! "hello\nworld\n")
    (println (f 'name) (f 'size) (f 'sha256))
    (println (root 'rglob "*.txt"))))
```

Scoped RAII-style helpers (always clean up/restore even on exceptions):
- `(with-temp-dir d body...)` / `(call-with-temp-dir fn)`
- `(with-temp-file f body...)` / `(call-with-temp-file fn)`
- `(with-cwd dir body...)` / `(call-with-cwd dir fn)`
- `(with-env '(("FOO" . "1") ("BAR" . #f)) body...)` / `(call-with-env alist fn)`
- `(glob "src/**/*.cpp")`, `(rglob "packages" "*.scm")`, `(walk root ['follow-links? #f] ['include-hidden? #t] ['max-depth #f])`

---

## 3. Safe Subprocesses & Streaming `Process` Handles

All subprocess runners use POSIX `fork()` + `execvp()` directly on an `argv` list (no `/bin/sh` injection) and use simultaneous `poll()` I/O to eliminate stdin/stdout/stderr pipe deadlocks:

```scheme
;; Safe argv run with stdin, env overlay, cwd, and timeout (seconds)
(define r (run '("grep" "-i" "litorch")
               'input "hello\nLiTorch rocks\nbye\n"
               'timeout 5.0
               'check? #t))
(r 'lines)   ;; => ("LiTorch rocks")

;; Interactive streaming background Process
(define p (spawn '("cat")))
(p 'write! "line 1\n")
(p 'close-stdin!)
(define out (p 'read-stdout))
(p 'wait 2.0)

;; Explicit shell invocation & POSIX quoting/splitting
(shell "echo $HOME | wc -c")
(shell-split "git commit -m 'hello \"world\"'")
(shell-join '("echo" "hello world" "a'b"))
```

---

## 4. Low-Level POSIX System Calls

Directly exposed from `src/os_ext.cpp`:
- **File descriptors**: `posix-open`, `posix-close`, `posix-read`, `posix-write`, `posix-lseek`, `posix-fsync`, `posix-ftruncate`, `posix-dup`, `posix-dup2`, `posix-pipe`, `posix-isatty`, `posix-ttyname`, `posix-fcntl-getfl`, `posix-fcntl-setfl`, `posix-poll`, `posix-flock`, plus constants `O_RDONLY`, `O_WRONLY`, `O_RDWR`, `O_CREAT`, `O_TRUNC`, `O_APPEND`, `O_EXCL`, `O_NONBLOCK`, `O_CLOEXEC`, `SEEK_SET`, `SEEK_CUR`, `SEEK_END`, `F_OK`, `R_OK`, `W_OK`, `X_OK`, `STDIN_FILENO`, `STDOUT_FILENO`, `STDERR_FILENO`.
- **Filesystem syscalls**: `posix-stat`, `posix-lstat`, `posix-fstat`, `posix-access`, `posix-chmod`, `posix-chown`, `posix-umask`, `posix-utimes`, `posix-link`, `posix-symlink`, `posix-readlink`, `posix-realpath`, `posix-unlink`, `posix-rmdir`, `posix-rename`, `posix-mkdir`, `posix-mkfifo`, `posix-listdir`, `posix-glob`, `posix-fnmatch`, `os-read-bytes`, `os-write-bytes`, `os-append-file`.
- **Process, signals & system info**: `posix-getpid`, `posix-getppid`, `posix-getuid`, `posix-geteuid`, `posix-getgid`, `posix-getegid`, `posix-getpgrp`, `posix-getcwd`, `posix-chdir`, `posix-getenv`, `posix-setenv`, `posix-unsetenv`, `posix-environ`, `posix-exit`, `posix-kill`, `posix-signal-number`, `posix-signal-name`, `posix-trap!`, `posix-signal-count`, `posix-signal-clear!`, `posix-signal-ignore!`, `posix-signal-default!`, `posix-uname`, `posix-hostname`, `posix-username`, `posix-home-dir`, `posix-user-info`, `posix-group-info`, `os-cpu-count`, `os-loadavg`, `os-memory-info`, `os-uptime`, `os-rusage`, `os-terminal-size`, `os-list-processes`.

---

## 5. Networking (TCP/UDP Sockets, DNS & HTTP/HTTPS Client)

```scheme
;; DNS resolution
(dns-resolve "localhost")   ;; => ("127.0.0.1")

;; TCP server / client with timeouts
(define srv (TcpServer 0))  ;; 0 = ephemeral port
(define cli (TcpSocket "127.0.0.1" (srv 'port) 2.0))
(define peer (srv 'accept 2.0))
(cli 'send! "hello")
(peer 'recv 64 2.0)         ;; => "hello"

;; HTTP/1.1 (native POSIX sockets w/ chunked decoding; automatic curl TLS for https://)
(define resp (http-get "http://127.0.0.1:8080/status" 'query (make-dict "v" "1")))
(dict-ref resp 'status)     ;; => 200
(dict-ref resp 'body)
```

Also includes `UdpSocket`, `url-parse`, `url-encode`, `url-decode`, `http-request`, `http-post`, `http-put`, `http-delete`, and `http-download`.

---

## 6. Time, Regex, Crypto Hashes & Config Formats (JSON / CSV / INI / TOML)

- **Time & timers**: `(now)`, `(iso-now)`, `(iso-utc [epoch])`, `(time-local [epoch])`, `(time-utc [epoch])`, `(format-time fmt [epoch [utc?]])`, `(parse-time str fmt [utc?])`, `(with-timer body...)` → `(cons elapsed-ms value)`
- **Regex (ECMAScript)**: `(regex-match? pat s [icase?])`, `(regex-search pat s [icase?])`, `(regex-find-all pat s [icase?])`, `(regex-replace pat repl s [icase?])`, `(regex-split pat s [icase?])`
- **Zero-dependency hashes & encodings**: `(hash-sha256 s)`, `(hash-sha256-file p)`, `(hash-md5 s)`, `(hash-md5-file p)`, `(hash-crc32 s)`, `(base64-encode s)`, `(base64-decode s)`, `(hex-encode s)`, `(hex-decode s)`
- **Structured data & config I/O**:
  - **JSON (RFC 8259)**: `(json-parse str)`, `(json-stringify val ['indent 2])`, `(json-read-file p)`, `(json-write-file p val ['indent 2])`
  - **CSV/TSV (RFC 4180)**: `(csv-parse str ['delim ","])`, `(csv-stringify rows ['delim ","])`, `(csv-read-file p)`, `(csv-write-file p rows)`, `(csv->dicts rows)`
  - **INI & TOML**: `(ini-parse str)`, `(ini-read-file p)`, `(toml-parse str)`, `(toml-read-file p)`
