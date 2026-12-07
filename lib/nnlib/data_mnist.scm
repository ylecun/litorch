;; lib/nnlib/data_mnist.scm — Fast Native C++17 MNIST Dataset Downloader & IDX Loader
;;
;; Load explicitly when needed:
;;   (load "lib/nnlib/data_mnist.scm")
;;   (define data (load-mnist-dataset)) ; => (list train-x train-y test-x test-y)

(define-native-module
  ((load-idx-images (path string) -> tensor)
   "Load an uncompressed MNIST IDX3-ubyte image file into a normalized [N, 1, 28, 28] float32 Tensor."
   (c-inline
     "[&]() -> torch::Tensor {
      std::FILE* f = std::fopen(v_path.c_str(), \"rb\");
      if (!f) throw litorch::LispError(\"load-idx-images: cannot open \" + v_path);
      auto read_be32 = [&](const char* what) -> uint32_t {
          uint8_t b[4];
          if (std::fread(b, 1, 4, f) != 4) {
              std::fclose(f);
              throw litorch::LispError(std::string(\"load-idx-images: truncated header (\") + what + \")\");
          }
          return (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) | (uint32_t(b[2]) << 8) | uint32_t(b[3]);
      };
      uint32_t magic = read_be32(\"magic\");
      if (magic != 2051u) {
          std::fclose(f);
          throw litorch::LispError(\"load-idx-images: invalid IDX3 magic in \" + v_path);
      }
      uint32_t count = read_be32(\"count\");
      uint32_t rows  = read_be32(\"rows\");
      uint32_t cols  = read_be32(\"cols\");
      size_t total = size_t(count) * size_t(rows) * size_t(cols);
      std::vector<uint8_t> raw(total);
      if (std::fread(raw.data(), 1, total, f) != total) {
          std::fclose(f);
          throw litorch::LispError(\"load-idx-images: truncated pixel data in \" + v_path);
      }
      std::fclose(f);
      auto t = torch::empty({int64_t(count), 1, int64_t(rows), int64_t(cols)}, torch::kFloat32);
      float* dst = t.data_ptr<float>();
      const float inv255 = 1.0f / 255.0f;
      const float mean = 0.1307f;
      const float inv_std = 1.0f / 0.3081f;
      for (size_t i = 0; i < total; ++i) {
          dst[i] = (raw[i] * inv255 - mean) * inv_std;
      }
      return t;
      }()"))

  ((load-idx-labels (path string) -> tensor)
   "Load an uncompressed MNIST IDX1-ubyte label file into an [N] int64 Tensor."
   (c-inline
     "[&]() -> torch::Tensor {
      std::FILE* f = std::fopen(v_path.c_str(), \"rb\");
      if (!f) throw litorch::LispError(\"load-idx-labels: cannot open \" + v_path);
      auto read_be32 = [&]() -> uint32_t {
          uint8_t b[4];
          if (std::fread(b, 1, 4, f) != 4) {
              std::fclose(f);
              throw litorch::LispError(\"load-idx-labels: truncated header\");
          }
          return (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) | (uint32_t(b[2]) << 8) | uint32_t(b[3]);
      };
      uint32_t magic = read_be32();
      if (magic != 2049u) {
          std::fclose(f);
          throw litorch::LispError(\"load-idx-labels: invalid IDX1 magic in \" + v_path);
      }
      uint32_t count = read_be32();
      std::vector<uint8_t> raw(count);
      if (std::fread(raw.data(), 1, count, f) != count) {
          std::fclose(f);
          throw litorch::LispError(\"load-idx-labels: truncated label data in \" + v_path);
      }
      std::fclose(f);
      auto t = torch::empty({int64_t(count)}, torch::kInt64);
      int64_t* dst = t.data_ptr<int64_t>();
      for (size_t i = 0; i < count; ++i) dst[i] = int64_t(raw[i]);
      return t;
      }()")))

(define *mnist-dir* "data/mnist"
  "Directory used to cache downloaded MNIST IDX files.")

(define *mnist-mirrors*
  '("https://ossci-datasets.s3.amazonaws.com/mnist/"
    "https://storage.googleapis.com/cvdf-datasets/mnist/")
  "Download mirrors for standard MNIST .gz archives.")

(define (ensure-mnist-file! fname)
  "Ensure uncompressed MNIST file `fname` exists in *mnist-dir*, downloading if needed."
  (let ((raw-path (format "~a/~a" *mnist-dir* fname))
        (gz-path  (format "~a/~a.gz" *mnist-dir* fname)))
    (unless (file-exists? raw-path)
      (mkdir-p *mnist-dir*)
      (println (format "[MNIST] Downloading ~a.gz ..." fname))
      (let try-mirror ((mirrors *mnist-mirrors*))
        (when (null? mirrors)
          (error (format "Failed to download MNIST file ~a from all mirrors." fname)))
        (let* ((url (string-append (car mirrors) fname ".gz"))
               (res (shell-exec (format "curl -fsSL --max-time 60 \"~a\" -o \"~a\"" url gz-path))))
          (if (= (car res) 0)
              (let ((uz (shell-exec (format "gunzip -f \"~a\"" gz-path))))
                (unless (= (car uz) 0)
                  (error (format "gunzip failed for ~a: ~a" gz-path (cadr uz)))))
              (try-mirror (cdr mirrors))))))
    raw-path))

(define (load-mnist-dataset)
  "Download (if needed) and load MNIST into `(list train-x train-y test-x test-y)` tensors."
  (let* ((t0 (time-ms))
         (tr-img (ensure-mnist-file! "train-images-idx3-ubyte"))
         (tr-lbl (ensure-mnist-file! "train-labels-idx1-ubyte"))
         (te-img (ensure-mnist-file! "t10k-images-idx3-ubyte"))
         (te-lbl (ensure-mnist-file! "t10k-labels-idx1-ubyte"))
         (train-x (load-idx-images tr-img))
         (train-y (load-idx-labels tr-lbl))
         (test-x  (load-idx-images te-img))
         (test-y  (load-idx-labels te-lbl))
         (dt-ms   (round (- (time-ms) t0))))
    (println (format "[MNIST] Loaded train=~a test=~a in ~a ms"
                     (train-x 'shape) (test-x 'shape) dt-ms))
    (list train-x train-y test-x test-y)))
