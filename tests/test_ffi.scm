;; C / C++ Foreign Function Interface (FFI) Test Suite

(println "=== Running test_ffi.scm ===")

;; 1. Dynamic C calls into libm ("libm.so.6" resolves portably on Linux/macOS/Windows)
(define libm (ffi-open "libm.so.6"))
(define c-hypot (ffi-fn libm "hypot" 'double '(double double)))
(define c-pow   (ffi-fn libm "pow"   'double '(double double)))
(define c-sin   (ffi-fn libm "sin"   'double '(double)))

(assert-near (c-hypot 3.0 4.0) 5.0 1e-12 "libm hypot")
(assert-near (c-pow 2.0 10.0) 1024.0 1e-12 "libm pow")
(assert-near (c-sin 0.0) 0.0 1e-12 "libm sin")

;; 2. Dynamic C calls into libc (including variadic snprintf!)
(define libc (ffi-open "libc.so.6"))
(define c-strlen   (ffi-fn libc "strlen" 'size_t '(string)))
(define c-snprintf (ffi-fn-variadic libc "snprintf" 'int32 '(pointer size_t string)))

(assert-equal (c-strlen "hello litorch") 13 "libc strlen")

(define sbuf (ffi-alloc 128))
(define written (c-snprintf sbuf 128 "x=%lld, y=%.2f, s=%s" 42 3.14 "ok"))
(assert-equal written 18 "libc variadic snprintf return count")
(assert-equal (ffi-string sbuf) "x=42, y=3.14, s=ok" "libc variadic snprintf output")
(ffi-free sbuf)
(assert-equal (ffi-null? sbuf) #t "ffi-free zeroes pointer")

;; 3. Raw memory peek/poke & pointer arithmetic
(define mem (ffi-alloc 32))
(ffi-poke! mem 'int64 1234567890123 0)
(ffi-poke! mem 'double 2.718281828 8)
(ffi-poke! mem 'float -1.5 16)
(assert-equal (ffi-peek mem 'int64 0) 1234567890123 "ffi-peek int64")
(assert-near  (ffi-peek mem 'double 8) 2.718281828 1e-9 "ffi-peek double")
(assert-near  (ffi-peek (ffi-ptr-add mem 16) 'float) -1.5 1e-6 "ffi-ptr-add + peek float")

;; 4. Lisp-to-C callback via libffi closure: sorting an array with libc qsort!
(define c-qsort (ffi-fn libc "qsort" 'void '(pointer size_t size_t pointer)))
(define arr (ffi-alloc (* 6 4)))
(let loop ((i 0) (xs '(30 -5 100 0 7 42)))
  (unless (null? xs)
    (ffi-poke! arr 'int32 (car xs) (* i 4))
    (loop (+ i 1) (cdr xs))))

;; Closure capturing a lexical variable `direction` (+1 ascending, -1 descending)
(define (make-int32-cmp direction)
  (ffi-callback 'int32 '(pointer pointer)
                (lambda (pa pb)
                  (let ((a (ffi-peek pa 'int32))
                        (b (ffi-peek pb 'int32)))
                    (* direction (cond ((< a b) -1) ((> a b) 1) (else 0)))))))

(define asc-cmp (make-int32-cmp 1))
(c-qsort arr 6 4 asc-cmp)
(assert-equal
  (map (lambda (i) (ffi-peek arr 'int32 (* i 4))) (range 6))
  '(-5 0 7 30 42 100)
  "libc qsort ascending via Scheme callback")

(define desc-cmp (make-int32-cmp -1))
(c-qsort arr 6 4 desc-cmp)
(assert-equal
  (map (lambda (i) (ffi-peek arr 'int32 (* i 4))) (range 6))
  '(100 42 30 7 0 -5)
  "libc qsort descending via Scheme lexical closure callback")

;; 5. Plain C functions from our sample .so + zero-copy PyTorch tensor pointer interop!
(define ext-lib (ffi-open "build/libcpp_ext_sample.so"))
(define c-weighted-sum (ffi-fn ext-lib "c_weighted_sum" 'double '(double double double)))
(define c-scale-f32    (ffi-fn ext-lib "c_scale_float32_inplace" 'void '(pointer int64 float)))

(assert-near (c-weighted-sum 10.0 20.0 0.25) 17.5 1e-12 "custom C function c_weighted_sum")

(define t (tensor '(2.0 4.0 6.0 8.0) 'dtype 'float32))
(c-scale-f32 (t 'data-ptr) (t 'numel) 0.5)
(assert-equal (t '->list) '(1.0 2.0 3.0 4.0) "zero-copy C mutation of PyTorch tensor data_ptr")

;; Create a new tensor from a raw C buffer
(define fbuf (ffi-alloc (* 4 4)))
(ffi-poke! fbuf 'float 1.0 0)
(ffi-poke! fbuf 'float 2.0 4)
(ffi-poke! fbuf 'float 3.0 8)
(ffi-poke! fbuf 'float 4.0 12)
(define t-from-c (tensor-from-ptr fbuf '(2 2) 'float32))
(assert-equal (t-from-c '->list) '((1.0 2.0) (3.0 4.0)) "tensor-from-ptr")

;; 6. Native C++ Extension via litorch_ffi.hpp
(ffi-load-extension "build/libcpp_ext_sample.so")
(assert-near  (cpp-distance 0 0 3 4) 5.0 1e-12 "C++ extension cpp-distance")
(assert-equal (cpp-reverse-string "abcde") "edcba" "C++ extension cpp-reverse-string")

(define norm-v (cpp-l2-normalize (tensor '(3.0 4.0))))
(assert-equal (tensor-allclose? norm-v (tensor '(0.6 0.8)) 1e-5 1e-5) #t "C++ extension cpp-l2-normalize")

;; Even autograd flows right through C++ extension tensor ops!
(define x (tensor '((1.0 -2.0)) 'requires-grad #t))
(define w (tensor '((2.0) (-3.0)) 'requires-grad #t))
(define b (tensor '(0.5) 'requires-grad #t))
(define out (cpp-affine-relu x w b))
;; 1*2 + (-2)*(-3) + 0.5 = 8.5 -> relu = 8.5
(assert-near (out 'item) 8.5 1e-5 "C++ extension cpp-affine-relu forward")
(out 'backward!)
(assert-equal (tensor-allclose? (w 'grad) (tensor '((1.0) (-2.0)))) #t
              "autograd backward flows through C++ extension")

(println "PASS: test_ffi.scm")
