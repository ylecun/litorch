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

(unless (try (begin data-loader-new #t) (catch _ #f))
  (let ((so (or (resolve-load-path "build/liblitorch_data.so")
                (and (file-exists? "build/liblitorch_data.so") "build/liblitorch_data.so")
                (error "lib/data.scm: build/liblitorch_data.so not found — run `make data`"))))
    (ffi-load-extension so)))

(define (%data-parse-opts opts defaults)
  (let ((d (make-dict)))
    (for-each (lambda (kv) (dict-set! d (car kv) (cdr kv))) defaults)
    (let loop ((xs opts))
      (when (pair? xs)
        (when (null? (cdr xs)) (error "PrefetchDataLoader: missing option value for" (car xs)))
        (dict-set! d (car xs) (cadr xs))
        (loop (cddr xs))))
    d))

(define-class PrefetchDataLoader ()
  "Zero-GIL multi-threaded C++17 prefetching DataLoader for PyTorch Tensors.
Usage:
  (define dl (PrefetchDataLoader X Y 'batch-size 64 'shuffle? #t 'num-workers 4 'prefetch 8 'device 'cpu))
  (dl.for-each (lambda (bx by) ...))
  (dl.reset!)  ; start next shuffled epoch
  (dl.close!)"
  (fields handle batch-size)

  (constructor (X . rest)
    (let* ((has-y? (and (pair? rest) (or (tensor? (car rest)) (eq? (car rest) #f))))
           (Y      (if has-y? (car rest) #f))
           (opts   (if has-y? (cdr rest) rest))
           (cfg    (%data-parse-opts opts
                     '((batch-size . 32) (shuffle? . #t) (num-workers . 4)
                       (prefetch . 8) (drop-last? . #f) (device . cpu)
                       (hflip-prob . 0.0) (noise-std . 0.0)
                       (norm-mean . #f) (norm-std . #f) (seed . 42)))))
      (setq batch-size (dict-ref cfg 'batch-size 32)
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

  (method (num-batches) "Return number of batches per epoch." (data-loader-num-batches handle))
  (method (next) "Pop next prefetched batch as `(list bx by)` (or `(list bx)`), or `()` at end of epoch."
    (data-loader-next handle))
  (method (reset! . rest) "Restart epoch with optional new integer seed."
    (apply data-loader-reset! handle rest))
  (method (for-each fn)
    "Iterate over all prefetched batches in the current epoch, calling `(fn bx by)` (or `(fn bx)`)."
    (let loop ()
      (let ((b (data-loader-next handle)))
        (unless (null? b)
          (apply fn b)
          (loop))))
    #t)
  (method (close!) "Stop worker threads and release prefetch queue."
    (data-loader-close! handle)
    self))
