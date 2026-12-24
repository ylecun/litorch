;; ============================================================================
;; lib/data.scm — Zero-GIL C++ Multi-Threaded Prefetching DataLoader
;; ============================================================================
;;
;; Load via: (import "data")
;; Build:    `make data` -> `build/liblitorch_data.so`
;;
;; Runs background C++17 `std::thread` workers to shuffle, gather, augment
;; (random horizontal flip, channel normalization, Gaussian noise), and prefetch
;; mini-batches onto CPU/XPU/CUDA/MPS with zero interpreter contention.
;; Implements the unified `nn.DataLoader` protocol (`next-batch!`, `for-each-batch`,
;; `reset!`, `num-batches`, `length`, `close!`) so it plugs directly into `nn.Trainer`.

(unless (try (begin data-loader-new #t) (catch _ #f))
  (let* ((exe-dir (executable-dir))
         (so (or (resolve-load-path "build/liblitorch_data.so")
                 (and (file-exists? "build/liblitorch_data.so") "build/liblitorch_data.so")
                 (and exe-dir (file-exists? (string-append exe-dir "/build/liblitorch_data.so"))
                      (string-append exe-dir "/build/liblitorch_data.so"))
                 (error "lib/data.scm: build/liblitorch_data.so not found — run `make data`"))))
    (ffi-load-extension so)))

(define (%data-parse-opts opts defaults)
  (let ((d (make-dict)))
    (for-each (lambda (kv) (dict-set! d (car kv) (cdr kv))) defaults)
    (let loop ((xs opts))
      (when (pair? xs)
        (when (null? (cdr xs)) (error "PrefetchDataLoader: missing option value for" (car xs)))
        (let ((k (car xs)) (v (cadr xs)))
          ;; Accept both 'shuffle/'shuffle? and 'drop-last/'drop-last? seamlessly
          (cond ((eq? k 'shuffle)   (dict-set! d 'shuffle? v))
                ((eq? k 'drop-last) (dict-set! d 'drop-last? v))
                (else               (dict-set! d k v))))
        (loop (cddr xs))))
    d))

(define-class PrefetchDataLoader ()
  "Zero-GIL multi-threaded C++17 prefetching DataLoader for PyTorch Tensors.
Compatible with `nn.Trainer` (`next-batch!`, `for-each-batch`, `reset!`, `num-batches`, `length`, `close!`).
Usage:
  (define dl (PrefetchDataLoader X Y 'batch-size 64 'shuffle #t 'num-workers 4 'prefetch 8 'device 'cpu))
  (dl.for-each-batch (lambda (bx by) ...))
  (dl.reset!)  ; start next shuffled epoch
  (dl.close!)"
  (fields handle batch-size n-samples (epoch-started? #t))

  (constructor (X . rest)
    (let* ((has-y? (and (pair? rest) (or (tensor? (car rest)) (eq? (car rest) #f))))
           (Y      (if has-y? (car rest) #f))
           (opts   (if has-y? (cdr rest) rest))
           (cfg    (%data-parse-opts opts
                     '((batch-size . 32) (shuffle? . #t) (num-workers . 4)
                       (prefetch . 8) (drop-last? . #f) (device . cpu)
                       (hflip-prob . 0.0) (noise-std . 0.0)
                       (norm-mean . #f) (norm-std . #f) (seed . 42)))))
      (setq n-samples  (X 'size 0)
            batch-size (dict-ref cfg 'batch-size 32)
            handle (data-loader-new
                     X Y batch-size
                     (dict-ref cfg 'shuffle? #t)
                     (dict-ref cfg 'num-workers 4)
                     (dict-ref cfg 'prefetch 8)
                     (dict-ref cfg 'drop-last? #f)
                     (dict-ref cfg 'device 'cpu)
                     (dict-ref cfg 'hflip-prob 0.0)
                     (dict-ref cfg 'noise-std 0.0)
                     (dict-ref cfg 'norm-mean #f)
                     (dict-ref cfg 'norm-std #f)
                     (dict-ref cfg 'seed 42)))))

  (method (length) "Return total number of samples in the dataset." n-samples)
  (method (num-batches) "Return number of batches per epoch." (data-loader-num-batches handle))
  (method (next) "Pop next prefetched batch as `(list bx by)` (or `(list bx)`), or `()` at end of epoch."
    (setq epoch-started? #f)
    (data-loader-next handle))
  (method (next-batch!)
    "Unified DataLoader protocol: pop next prefetched batch as `(list bx by)` (or `(list bx)`), or `#f` at end of epoch."
    (setq epoch-started? #f)
    (let ((b (data-loader-next handle)))
      (if (null? b) #f b)))
  (method (reset! . rest) "Restart epoch with optional new integer seed."
    (setq epoch-started? #t)
    (apply data-loader-reset! handle rest)
    self)
  (method (for-each fn)
    "Iterate over all prefetched batches in the current epoch, calling `(fn bx by)` (or `(fn bx)`)."
    (setq epoch-started? #f)
    (let loop ()
      (let ((b (data-loader-next handle)))
        (unless (null? b)
          (apply fn b)
          (loop))))
    #t)
  (method (for-each-batch fn)
    "Unified DataLoader protocol: ensure fresh epoch (resetting if previously consumed) and invoke `(fn bx by)` for every batch."
    (unless epoch-started?
      (self 'reset!))
    (self 'for-each fn))
  (method (close!) "Stop worker threads and release prefetch queue."
    (data-loader-close! handle)
    self))
