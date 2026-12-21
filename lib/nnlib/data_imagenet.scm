;; ============================================================================
;; lib/nnlib/data_imagenet.scm — High-Throughput Streaming ImageNet-1k Loader
;; ============================================================================
;;
;; Streams ImageNet-1k directly from Hugging Face Parquet shards
;; (`~/Data/imagenet-1k/data/{train,validation,test}-*.parquet`) OR standard
;; ImageFolder directories (`train/<synset>/*.JPEG`) using a multi-threaded
;; prefetching worker piped in raw binary directly into C++ `torch::Tensor`s.
;;
;; Quick start:
;;   (import "nnlib")
;;   (load "lib/nnlib/data_imagenet.scm")
;;
;;   (define val-loader
;;     (ImageNetLoader 'split 'val 'batch-size 32 'image-size 224 'device 'xpu))
;;   (val-loader 'for-each
;;     (lambda (x y)
;;       (println (x 'shape) (y 'shape) (imagenet-class-name ((y 'select 0 0) 'item)))))

;; ==================== Native C++17 Binary Stream Reader ====================

(define-native (%imagenet-stream-ctl (op int64) (hid int64) (arg string) (flag bool) -> tensor)
  "Internal C++17 binary pipe controller for streaming ImageNet batches into torch::Tensor."
  (c-inline
    "[&]() -> torch::Tensor {
      struct InStream {
          std::FILE* fp = nullptr;
          torch::Tensor last_images;
          torch::Tensor last_labels;
      };
      static std::unordered_map<int64_t, InStream> streams;
      static int64_t next_id = 1;

      auto make_i64 = [](int64_t v) {
          return torch::full({1}, v, torch::TensorOptions().dtype(torch::kInt64));
      };

      if (v_op == 0) {
          // OPEN: spawn worker subprocess
          std::FILE* fp = ::popen(v_arg.c_str(), \"r\");
          if (!fp) throw litorch::LispError(\"ImageNetLoader: popen failed for worker\");
          int64_t id = next_id++;
          streams[id] = InStream{fp, torch::Tensor(), torch::Tensor()};
          return make_i64(id);
      }

      if (v_op == 4) {
          // CLOSE (idempotent)
          auto it = streams.find(v_hid);
          if (it != streams.end()) {
              if (it->second.fp) {
                  ::pclose(it->second.fp);
                  it->second.fp = nullptr;
              }
              streams.erase(it);
          }
          return make_i64(0);
      }

      auto it = streams.find(v_hid);
      if (it == streams.end()) {
          throw litorch::LispError(\"ImageNetLoader: invalid or closed stream handle\");
      }
      InStream& st = it->second;

      if (v_op == 1) {
          // READ NEXT BATCH FRAME: [magic:4][B:u32][C:u32][H:u32][W:u32][labels:B*i64][pixels:B*C*H*W*u8]
          if (!st.fp) return make_i64(0);
          uint8_t hdr[20];
          size_t got = std::fread(hdr, 1, 20, st.fp);
          if (got == 0) {
              int rc = ::pclose(st.fp);
              st.fp = nullptr;
              if (rc != 0) {
                  throw litorch::LispError(\"ImageNetLoader: streaming worker failed (see error output above)\");
              }
              return make_i64(0);
          }
          if (got != 20 || hdr[0] != 'I' || hdr[1] != 'N' || hdr[2] != 'B' || hdr[3] != '1') {
              ::pclose(st.fp);
              st.fp = nullptr;
              throw litorch::LispError(\"ImageNetLoader: corrupted binary stream header from worker\");
          }
          auto rd_u32 = [&](int off) -> uint32_t {
              return uint32_t(hdr[off]) | (uint32_t(hdr[off+1]) << 8) |
                     (uint32_t(hdr[off+2]) << 16) | (uint32_t(hdr[off+3]) << 24);
          };
          uint32_t B = rd_u32(4);
          uint32_t C = rd_u32(8);
          uint32_t H = rd_u32(12);
          uint32_t W = rd_u32(16);
          if (B == 0) {
              ::pclose(st.fp);
              st.fp = nullptr;
              return make_i64(0);
          }

          auto lbls = torch::empty({int64_t(B)}, torch::TensorOptions().dtype(torch::kInt64));
          if (std::fread(lbls.data_ptr<int64_t>(), sizeof(int64_t), B, st.fp) != B) {
              ::pclose(st.fp);
              st.fp = nullptr;
              throw litorch::LispError(\"ImageNetLoader: truncated labels in stream\");
          }

          size_t npix = size_t(B) * size_t(C) * size_t(H) * size_t(W);
          std::vector<uint8_t> raw(npix);
          if (std::fread(raw.data(), 1, npix, st.fp) != npix) {
              ::pclose(st.fp);
              st.fp = nullptr;
              throw litorch::LispError(\"ImageNetLoader: truncated pixels in stream\");
          }

          auto imgs = torch::empty({int64_t(B), int64_t(C), int64_t(H), int64_t(W)},
                                   torch::TensorOptions().dtype(torch::kFloat32));
          float* dst = imgs.data_ptr<float>();
          const size_t plane = size_t(H) * size_t(W);
          const float inv255 = 1.0f / 255.0f;

          if (v_flag && C == 3) {
              // Fused standard ImageNet channel normalization
              static const float mean[3] = {0.485f, 0.456f, 0.406f};
              static const float inv_std[3] = {1.0f / 0.229f, 1.0f / 0.224f, 1.0f / 0.225f};
              for (uint32_t b = 0; b < B; ++b) {
                  for (uint32_t c = 0; c < 3; ++c) {
                      const size_t base = (size_t(b) * 3 + c) * plane;
                      const float m = mean[c];
                      const float s = inv_std[c];
                      const uint8_t* src_p = raw.data() + base;
                      float* dst_p = dst + base;
                      for (size_t i = 0; i < plane; ++i) {
                          dst_p[i] = (src_p[i] * inv255 - m) * s;
                      }
                  }
              }
          } else {
              for (size_t i = 0; i < npix; ++i) {
                  dst[i] = raw[i] * inv255;
              }
          }

          st.last_images = std::move(imgs);
          st.last_labels = std::move(lbls);
          return make_i64(int64_t(B));
      }

      if (v_op == 2) {
          torch::Tensor out = st.last_images;
          st.last_images = torch::Tensor();
          return out;
      }

      if (v_op == 3) {
          torch::Tensor out = st.last_labels;
          st.last_labels = torch::Tensor();
          return out;
      }

      throw litorch::LispError(\"ImageNetLoader: unknown control opcode\");
    }()"))

;; ==================== Path & Class-Name Helpers ====================

(define *imagenet-root* "~/Data/imagenet-1k"
  "Default path to the ImageNet-1k dataset directory.")

(define *imagenet-classes-cache* #f)

(define (%imagenet-expand-path path)
  (if (and (> (string-length path) 0) (eq? (string-ref path 0) #\~))
      (let ((home (or (getenv "HOME") "")))
        (string-append home (substring path 1 (string-length path))))
      path))

(define (%imagenet-python-bin)
  (let* ((venv-env (getenv "VIRTUAL_ENV"))
         (cand1    (and venv-env (> (string-length venv-env) 0) (%path-join venv-env "bin/python3")))
         (cand2    (%path-join *litorch-root* ".venv/bin/python3")))
    (cond
      ((and cand1 (file-exists? cand1)) (string-append "\"" cand1 "\""))
      ((file-exists? cand2) (string-append "\"" cand2 "\""))
      (else "python3"))))

(define (%imagenet-worker-path)
  (let ((p1 "scripts/imagenet_stream_worker.py")
        (p2 (resolve-load-path "scripts/imagenet_stream_worker.py")))
    (cond
      ((file-exists? p1) p1)
      ((and p2 (file-exists? p2)) p2)
      (else (error "data_imagenet: cannot find scripts/imagenet_stream_worker.py")))))

(define (%imagenet-split-lines s)
  (let ((n (string-length s)))
    (let loop ((i 0) (start 0) (acc '()))
      (cond
        ((>= i n)
         (let ((tail (if (< start n) (cons (substring s start n) acc) acc)))
           (reverse tail)))
        ((eq? (string-ref s i) #\newline)
         (loop (+ i 1) (+ i 1) (cons (substring s start i) acc)))
        (else (loop (+ i 1) start acc))))))

(define (load-imagenet-classes . rest)
  "Load the 1,000 ImageNet-1k class names from `<root>/classes.py` as a Scheme vector of 1000 strings."
  (if (and (null? rest) *imagenet-classes-cache*)
      *imagenet-classes-cache*
      (let* ((root (%imagenet-expand-path (if (null? rest) *imagenet-root* (car rest))))
             (py-file (string-append root "/classes.py"))
             (cmd (format "~a -c \"import importlib.util; s=importlib.util.spec_from_file_location('c', '~a'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); print('\\n'.join(m.IMAGENET2012_CLASSES.values()))\"" (%imagenet-python-bin) py-file))
             (res (shell-exec cmd)))
        (unless (= (car res) 0)
          (error (format "load-imagenet-classes: failed reading ~a: ~a" py-file (cadr res))))
        (let ((vec (list->vector (%imagenet-split-lines (cadr res)))))
          (when (null? rest) (setq *imagenet-classes-cache* vec))
          vec))))

(define (imagenet-class-name idx . rest)
  "Return human-readable ImageNet-1k class name for integer label `idx` (0..999)."
  (let ((names (apply load-imagenet-classes rest)))
    (if (and (>= idx 0) (< idx (vector-length names)))
        (vector-ref names idx)
        (format "class_~a" idx))))

(define (imagenet-unnormalize x)
  "Convert an ImageNet-normalized tensor ([3, H, W] or [B, 3, H, W]) back to clamped [0, 1] RGB."
  (let* ((dev  (x 'device))
         (sh   (if (= (x 'ndim) 4) '(1 3 1 1) '(3 1 1)))
         (mean ((tensor '(0.485 0.456 0.406) 'dtype 'float32 'device dev) 'reshape sh))
         (std  ((tensor '(0.229 0.224 0.225) 'dtype 'float32 'device dev) 'reshape sh)))
    ((+ (* x std) mean) 'clamp 0.0 1.0)))

;; ==================== ImageNetLoader Class ====================

(define-class ImageNetLoader ()
  "High-throughput streaming ImageNet-1k Parquet / ImageFolder data loader.

Constructor:
  (ImageNetLoader [opts...])

Options:
  'root          dataset directory (default \"~/Data/imagenet-1k\")
  'split         'train | 'val ('validation) | 'test (default 'val)
  'batch-size    mini-batch size (default 32)
  'image-size    output H=W size (default 224)
  'resize-size   eval resize shorter edge (default round(image-size * 256 / 224))
  'augment       #t/#f: RandomResizedCrop + RandomHorizontalFlip (default #t for train, #f else)
  'color-jitter  jitter strength 0..0.4 when augmenting (default 0.0)
  'shuffle       #t/#f: shuffle shards, row groups & sample buffer (default #t for train, #f else)
  'normalize     #t/#f: standard ImageNet mean/std normalization (default #t; #f yields [0,1] RGB)
  'drop-last     #t/#f: drop final partial batch (default #f)
  'max-samples   0 = full split, or cap number of samples per epoch
  'max-shards    0 = all shards, or limit Parquet shards read
  'num-classes   0 = all 1000 classes, or filter labels in [0, num-classes)
  'workers       parallel JPEG decode threads (default 6)
  'prefetch      async prefetched batch queue depth (default 4)
  'seed          base random seed (default 42; incremented per epoch in 'for-each)
  'device        target device for yielded tensors ('cpu | 'xpu | 'cuda, default 'cpu)

Key Methods:
  (loader 'open!)                ; start background streaming worker
  (loader 'next)                 ; -> (list images [B,3,H,W] labels [B]) or #f at EOF
  (loader 'close!)               ; cleanly stop worker
  (loader 'for-each fn)          ; run (fn x y) over every batch in an epoch (auto-closes!)
  (loader 'take-batch)           ; fetch one batch (list x y) and close immediately
  (loader 'class-name idx)       ; human-readable ImageNet class name
  (loader 'info)                 ; summary dict of configuration"

  (fields (root "~/Data/imagenet-1k")
          (split 'val)
          (batch-size 32)
          (image-size 224)
          (resize-size 0)
          (augment? #f)
          (color-jitter 0.0)
          (shuffle? #f)
          (normalize? #t)
          (drop-last? #f)
          (max-samples 0)
          (max-shards 0)
          (num-classes 0)
          (workers 6)
          (prefetch 4)
          (seed 42)
          (epoch 0)
          (device 'cpu)
          (handle 0))

  (constructor opts
    (let* ((raw-cfg (%nn-parse-opts opts
                      '((root . "~/Data/imagenet-1k")
                        (split . val)
                        (batch-size . 32)
                        (image-size . 224)
                        (resize-size . 0)
                        (augment . auto)
                        (color-jitter . 0.0)
                        (shuffle . auto)
                        (normalize . #t)
                        (drop-last . #f)
                        (max-samples . 0)
                        (max-shards . 0)
                        (num-classes . 0)
                        (workers . 6)
                        (prefetch . 4)
                        (seed . 42)
                        (device . cpu))))
           (sp     (dict-ref raw-cfg 'split 'val))
           (tr?    (eq? sp 'train))
           (aug    (dict-ref raw-cfg 'augment 'auto))
           (shuf   (dict-ref raw-cfg 'shuffle 'auto)))
      (setq root         (%imagenet-expand-path (dict-ref raw-cfg 'root "~/Data/imagenet-1k"))
            split        sp
            batch-size   (dict-ref raw-cfg 'batch-size 32)
            image-size   (dict-ref raw-cfg 'image-size 224)
            resize-size  (dict-ref raw-cfg 'resize-size 0)
            augment?     (if (eq? aug 'auto) tr? aug)
            color-jitter (dict-ref raw-cfg 'color-jitter 0.0)
            shuffle?     (if (eq? shuf 'auto) tr? shuf)
            normalize?   (dict-ref raw-cfg 'normalize #t)
            drop-last?   (dict-ref raw-cfg 'drop-last #f)
            max-samples  (dict-ref raw-cfg 'max-samples 0)
            max-shards   (dict-ref raw-cfg 'max-shards 0)
            num-classes  (dict-ref raw-cfg 'num-classes 0)
            workers      (dict-ref raw-cfg 'workers 6)
            prefetch     (dict-ref raw-cfg 'prefetch 4)
            seed         (dict-ref raw-cfg 'seed 42)
            device       (dict-ref raw-cfg 'device 'cpu)
            handle       0)))

  (method (build-worker-cmd)
    (let* ((sp-str (cond
                     ((or (eq? split 'val) (eq? split 'validation)) "validation")
                     ((eq? split 'train) "train")
                     ((eq? split 'test) "test")
                     ((string? split) split)
                     (else (symbol->string split))))
           (wpath  (%imagenet-worker-path))
           (cur-seed (+ seed (* epoch 7919))))
      (format "~a \"~a\" --root \"~a\" --split ~a --batch-size ~a --image-size ~a --resize-size ~a --workers ~a --prefetch ~a --seed ~a --max-samples ~a --max-shards ~a --num-classes ~a --color-jitter ~a~a~a~a"
              (%imagenet-python-bin) wpath root sp-str batch-size image-size resize-size
              workers prefetch cur-seed max-samples max-shards num-classes color-jitter
              (if augment? " --augment" "")
              (if shuffle? " --shuffle" "")
              (if drop-last? " --drop-last" ""))))

  (method (open!)
    "Start (or restart) the streaming worker for the current epoch."
    (when (> handle 0) (self 'close!))
    (let* ((cmd (self 'build-worker-cmd))
           (h   ((%imagenet-stream-ctl 0 0 cmd #f) 'item)))
      (setq handle h)
      self))

  (method (next)
    "Read next mini-batch -> `(list images labels)` on target `device`, or `#f` on EOF."
    (when (= handle 0) (self 'open!))
    (let ((b ((%imagenet-stream-ctl 1 handle "" normalize?) 'item)))
      (if (= b 0)
          (begin
            (self 'close!)
            #f)
          (let* ((x (%imagenet-stream-ctl 2 handle "" #f))
                 (y (%imagenet-stream-ctl 3 handle "" #f)))
            (if (eq? device 'cpu)
                (list x y)
                (list (x 'to device) (y 'to device)))))))

  (method (close!)
    "Close the streaming worker subprocess and free buffers."
    (when (> handle 0)
      (%imagenet-stream-ctl 4 handle "" #f)
      (setq handle 0))
    self)

  (method (for-each fn)
    "Iterate `(fn x y)` over all batches in an epoch, automatically closing the worker."
    (self 'open!)
    (try
      (let loop ()
        (let ((batch (self 'next)))
          (when batch
            (fn (car batch) (cadr batch))
            (loop))))
      (catch err
        (self 'close!)
        (error err)))
    (self 'close!)
    (setq epoch (+ epoch 1))
    self)

  (method (take-batch)
    "Convenience helper: fetch one single `(list images labels)` batch and close the stream."
    (self 'open!)
    (let ((b (self 'next)))
      (self 'close!)
      b))

  (method (class-name idx)
    "Return human-readable ImageNet class name for label `idx`."
    (imagenet-class-name idx root))

  (method (class-names)
    "Return Scheme vector of all 1,000 ImageNet class names."
    (load-imagenet-classes root))

  (method (info)
    (let ((d (make-dict)))
      (dict-set! d 'root root)
      (dict-set! d 'split split)
      (dict-set! d 'batch-size batch-size)
      (dict-set! d 'image-size image-size)
      (dict-set! d 'augment augment?)
      (dict-set! d 'shuffle shuffle?)
      (dict-set! d 'normalize normalize?)
      (dict-set! d 'max-samples max-samples)
      (dict-set! d 'num-classes num-classes)
      (dict-set! d 'device device)
      d)))

(define (imagenet-load-batch . opts)
  "One-shot convenience helper: load a single `(list images labels)` batch from ImageNet-1k."
  (let ((loader (apply ImageNetLoader opts)))
    (loader 'take-batch)))
