;; C / C++ FFI Demonstration in LiTorch

;; 1. Dynamic C library binding via libffi + dlopen
(define libm (ffi-open "libm.so.6"))
(define c-hypot (ffi-fn libm "hypot" 'double '(double double)))
(define c-cbrt  (ffi-fn libm "cbrt"  'double '(double)))

(println "C libm hypot(3, 4) =" (c-hypot 3.0 4.0))
(println "C libm cbrt(27)    =" (c-cbrt 27.0))

;; 2. Calling libc qsort with a Scheme lexical closure as a C callback!
(define libc (ffi-open "libc.so.6"))
(define c-qsort (ffi-fn libc "qsort" 'void '(pointer size_t size_t pointer)))

(define n 5)
(define elem-size (ffi-sizeof 'int32))
(define buf (ffi-alloc (* n elem-size)))
(define init-vals '(42 7 99 -3 15))

(let loop ((i 0) (xs init-vals))
  (unless (null? xs)
    (ffi-poke! buf 'int32 (car xs) (* i elem-size))
    (loop (+ i 1) (cdr xs))))

(define cmp-cb
  (ffi-callback 'int32 '(pointer pointer)
                (lambda (pa pb)
                  (let ((a (ffi-peek pa 'int32))
                        (b (ffi-peek pb 'int32)))
                    (cond ((< a b) -1)
                          ((> a b)  1)
                          (else     0))))))

(c-qsort buf n elem-size cmp-cb)

(define sorted
  (let loop ((i 0) (acc '()))
    (if (= i n)
        (reverse acc)
        (loop (+ i 1) (cons (ffi-peek buf 'int32 (* i elem-size)) acc)))))
(println "Sorted via libc qsort + Scheme callback:" sorted)

;; 3. Zero-copy PyTorch Tensor <-> C function interop
(define ext-lib (ffi-open "build/libcpp_ext_sample.so"))
(define c-scale-inplace (ffi-fn ext-lib "c_scale_float32_inplace" 'void '(pointer int64 float)))

(define t (tensor '(1.0 2.0 3.0 4.0) 'dtype 'float32))
(c-scale-inplace (t 'data-ptr) (t 'numel) 10.0)
(println "Tensor scaled in-place by C function:" (t '->list))

;; 4. Native C++ extension with direct torch::Tensor support
(ffi-load-extension "build/libcpp_ext_sample.so")
(println "C++ cpp-distance(0,0, 3,4)     =" (cpp-distance 0 0 3 4))
(println "C++ cpp-reverse-string         =" (cpp-reverse-string "hcrotiL"))
(println "C++ cpp-l2-normalize((3, 4))   =" ((cpp-l2-normalize (tensor '(3.0 4.0))) '->list))
