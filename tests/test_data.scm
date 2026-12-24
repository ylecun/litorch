;; Automated test suite for lib/data.scm (C++ Multi-Threaded PrefetchDataLoader)

(import "data")

(define *p* 0)
(define *f* 0)
(define (chk name c)
  (if c (setq *p* (+ *p* 1))
        (begin (setq *f* (+ *f* 1)) (println "  FAIL:" name))))

(println "=== Running test_data.scm ===")

(define X (tensor-randn '(200 3 16 16)))
(define Y (tensor-arange 0 200))

;; 1. Basic multi-threaded iteration (4 workers, prefetch=8)
(define dl (PrefetchDataLoader X Y 'batch-size 32 'shuffle? #t 'num-workers 4 'prefetch 8 'seed 123))
(chk "num-batches is 7 (ceil(200/32))" (= (dl.num-batches) 7))

(define seen-count 0)
(define batch-count 0)
(define sum-y 0)
(dl.for-each
  (lambda (bx by)
    (setq batch-count (+ batch-count 1)
          seen-count  (+ seen-count (car (bx 'shape)))
          sum-y       (+ sum-y ((by 'sum) 'item)))))

(chk "iterated all 7 batches" (= batch-count 7))
(chk "visited all 200 samples" (= seen-count 200))
(chk "every label 0..199 visited exactly once" (= sum-y 19900))

;; 2. Epoch reset! re-shuffles & delivers full epoch again
(dl.reset! 999)
(define seen2 0)
(dl.for-each (lambda (bx _by) (setq seen2 (+ seen2 (car (bx 'shape))))))
(chk "reset! yielded another full 200-sample epoch" (= seen2 200))
(dl.close!)

;; 3. C++ worker augmentations (hflip + channel norm + drop-last)
(define mean (tensor-reshape (tensor '(0.5 0.5 0.5)) '(1 3 1 1)))
(define std  (tensor-reshape (tensor '(0.25 0.25 0.25)) '(1 3 1 1)))
(define dl2 (PrefetchDataLoader (tensor-ones '(100 3 8 8)) Y 'batch-size 30 'drop-last? #t
                                'hflip-prob 0.5 'norm-mean mean 'norm-std std 'num-workers 2))
(chk "drop-last num-batches is 3" (= (dl2.num-batches) 3))
(define b1 (dl2.next))
(chk "normalized (1.0 - 0.5)/0.25 == 2.0"
     (< (abs (- (((car b1) 'mean) 'item) 2.0)) 1e-4))
(dl2.close!)

;; 4. Unified nn.DataLoader protocol ('shuffle, 'drop-last, next-batch!, for-each-batch, length)
(define dl3 (PrefetchDataLoader X Y 'batch-size 64 'shuffle #t 'drop-last #f 'num-workers 2))
(chk "unified length returns 200" (= (dl3.length) 200))
(define seen3 0)
(dl3.for-each-batch (lambda (bx _by) (setq seen3 (+ seen3 (car (bx 'shape))))))
(chk "unified for-each-batch visits all 200 samples" (= seen3 200))
(dl3.reset!)
(let loop ((cnt 0))
  (let ((b (dl3.next-batch!)))
    (if b (loop (+ cnt 1))
          (chk "unified next-batch! returns #f at EOF after 4 batches" (= cnt 4)))))
(dl3.close!)

(println (format "test_data.scm: ~a passed, ~a failed" *p* *f*))
(when (> *f* 0) (error "test_data.scm failed"))
