;; ============================================================================
;; LeNet-5 Convolutional Network on MNIST with Live Qt 6 Hyperparameter Dashboard
;; ============================================================================
;;
;; Features:
;;   - Lush-style native C++17 (`define-native-module`) MNIST IDX binary parser
;;     and zero-copy Tensor visualization kernels (cached in build/native_cache/)
;;   - Automatic download & caching of the real 60,000/10,000 MNIST dataset
;;   - Composable OOP LeNet-5 architecture (C1 -> S2 -> C3 -> S4 -> F5 -> F6 -> Out)
;;   - Live Qt 6 dashboard:
;;       * Dual Train/Test Loss & Accuracy curves
;;       * 10 live MNIST test samples with green/red predictions & confidence
;;       * Live Conv1 learned 5x5 filter heatmap strip
;;       * Interactive mouse drawing pad: draw a digit and see real-time probabilities
;;       * Live hyperparameter controls (Optimizer: Adam/AdamW/SGD, Learning Rate,
;;         Weight Decay, SGD Momentum, Batch Size, Activation, Pooling, Dropout)
;;
;; Run standalone:
;;   ./litorch examples/deep-learning/lenet_mnist_gui.scm          ; opens dashboard (click Start Training)
;;   ./litorch examples/deep-learning/lenet_mnist_gui.scm --run    ; opens dashboard & starts training immediately
;;
;; Or run LIVE inside the interactive REPL (window stays reactive while you type!):
;;   ./litorch
;;   litorch> (load "examples/deep-learning/lenet_mnist_gui.scm")
;;   litorch> (dash.set-lr! 0.0005)
;;   litorch> (dash.set-optimizer! "SGD")
;;   litorch> (help nn.LeNet5)
;;
;; Headless smoke test (downloads MNIST, runs 41 training steps, verifies GUI):
;;   QT_QPA_PLATFORM=offscreen ./litorch examples/deep-learning/lenet_mnist_gui.scm --smoke-test
;; (For a minimalist terminal-only version without GUI, see `examples/deep-learning/lenet_mnist.scm`.)

(import "gui" as 'gui)
(import "openvino")
(import "nnlib" as 'nn)
(import "data_mnist" as 'mnist)

(torch-manual-seed! 42)

;; ============================================================================
;; 1. Native C++17 Visualization Kernels (Lush-style)
;; ============================================================================

(define-native-module
  ((render-mnist-grid (imgs tensor) (cols int64) (rows int64) (scale int64) (cell-w int64) (cell-h int64) (pad-x int64) (pad-y int64) -> tensor)
   "Tile normalized [K, 1, 28, 28] MNIST images into a dark-themed [H, W, 3] float32 RGB canvas buffer."
   (c-inline
     "[&]() -> torch::Tensor {
      auto x = v_imgs.to(torch::kCPU).to(torch::kFloat32).contiguous();
      int64_t k = x.size(0);
      int64_t out_w = v_cols * v_cell_w + v_pad_x;
      int64_t out_h = v_rows * v_cell_h + v_pad_y;
      auto out = torch::empty({out_h, out_w, 3}, torch::kFloat32);
      float* dst = out.data_ptr<float>();
      for (int64_t i = 0; i < out_h * out_w; ++i) {
          dst[i * 3 + 0] = 21.0f / 255.0f;
          dst[i * 3 + 1] = 23.0f / 255.0f;
          dst[i * 3 + 2] = 36.0f / 255.0f;
      }
      const float* src = x.data_ptr<float>();
      int64_t img_px = 28 * v_scale;
      for (int64_t idx = 0; idx < k && idx < v_cols * v_rows; ++idx) {
          int64_t r = idx / v_cols;
          int64_t c = idx % v_cols;
          int64_t ox = v_pad_x + c * v_cell_w + (v_cell_w - v_pad_x - img_px) / 2;
          int64_t oy = v_pad_y + r * v_cell_h + 6;
          const float* im = src + idx * 28 * 28;
          for (int64_t py = 0; py < 28; ++py) {
              for (int64_t px = 0; px < 28; ++px) {
                  float v = im[py * 28 + px] * 0.3081f + 0.1307f;
                  if (v < 0.0f) v = 0.0f;
                  if (v > 1.0f) v = 1.0f;
                  float rr = 0.05f + 0.90f * v;
                  float gg = 0.06f + 0.93f * v;
                  float bb = 0.10f + 0.90f * v;
                  for (int64_t sy = 0; sy < v_scale; ++sy) {
                      int64_t yy = oy + py * v_scale + sy;
                      if (yy < 0 || yy >= out_h) continue;
                      for (int64_t sx = 0; sx < v_scale; ++sx) {
                          int64_t xx = ox + px * v_scale + sx;
                          if (xx < 0 || xx >= out_w) continue;
                          int64_t off = (yy * out_w + xx) * 3;
                          dst[off + 0] = rr;
                          dst[off + 1] = gg;
                          dst[off + 2] = bb;
                      }
                  }
              }
          }
      }
      return out;
      }()"))

  ((render-conv1-filters (w tensor) (scale int64) (pad int64) (header-h int64) -> tensor)
   "Render Conv1 [6, 1, 5, 5] kernels horizontally with a diverging cyan/amber colormap."
   (c-inline
     "[&]() -> torch::Tensor {
      auto x = v_w.to(torch::kCPU).to(torch::kFloat32).contiguous();
      int64_t n = x.size(0);
      int64_t kh = x.size(2);
      int64_t kw = x.size(3);
      int64_t fw = kw * v_scale;
      int64_t fh = kh * v_scale;
      int64_t out_w = n * fw + (n + 1) * v_pad;
      int64_t out_h = v_header_h + fh + 2 * v_pad;
      auto out = torch::empty({out_h, out_w, 3}, torch::kFloat32);
      float* dst = out.data_ptr<float>();
      for (int64_t i = 0; i < out_h * out_w; ++i) {
          dst[i * 3 + 0] = 21.0f / 255.0f;
          dst[i * 3 + 1] = 23.0f / 255.0f;
          dst[i * 3 + 2] = 36.0f / 255.0f;
      }
      const float* src = x.data_ptr<float>();
      for (int64_t k = 0; k < n; ++k) {
          const float* f = src + k * kh * kw;
          float max_abs = 1e-6f;
          for (int64_t j = 0; j < kh * kw; ++j) {
              float a = std::fabs(f[j]);
              if (a > max_abs) max_abs = a;
          }
          int64_t ox = v_pad + k * (fw + v_pad);
          int64_t oy = v_header_h + v_pad;
          for (int64_t py = 0; py < kh; ++py) {
              for (int64_t px = 0; px < kw; ++px) {
                  float v = f[py * kw + px] / max_abs;
                  float rr, gg, bb;
                  if (v >= 0.0f) {
                      rr = 0.12f + 0.88f * v;
                      gg = 0.12f + 0.65f * v;
                      bb = 0.16f + 0.10f * v;
                  } else {
                      float u = -v;
                      rr = 0.12f + 0.08f * u;
                      gg = 0.12f + 0.65f * u;
                      bb = 0.16f + 0.84f * u;
                  }
                  for (int64_t sy = 0; sy < v_scale; ++sy) {
                      for (int64_t sx = 0; sx < v_scale; ++sx) {
                          int64_t off = ((oy + py * v_scale + sy) * out_w + (ox + px * v_scale + sx)) * 3;
                          dst[off + 0] = rr;
                          dst[off + 1] = gg;
                          dst[off + 2] = bb;
                      }
                  }
              }
          }
      }
      return out;
      }()"))

  ((paint-brush! (buf tensor) (cx float64) (cy float64) (radius float64) -> void)
   "Paint a soft anti-aliased stroke onto a [28, 28] float32 drawing buffer at (cx, cy)."
   (c-inline
     "float* p = v_buf.data_ptr<float>();
      int64_t h = v_buf.size(0);
      int64_t w = v_buf.size(1);
      double r2 = v_radius * v_radius;
      int64_t y0 = std::max<int64_t>(0, int64_t(std::floor(v_cy - v_radius - 1.0)));
      int64_t y1 = std::min<int64_t>(h - 1, int64_t(std::ceil(v_cy + v_radius + 1.0)));
      int64_t x0 = std::max<int64_t>(0, int64_t(std::floor(v_cx - v_radius - 1.0)));
      int64_t x1 = std::min<int64_t>(w - 1, int64_t(std::ceil(v_cx + v_radius + 1.0)));
      for (int64_t y = y0; y <= y1; ++y) {
          for (int64_t x = x0; x <= x1; ++x) {
              double dx = double(x) + 0.5 - v_cx;
              double dy = double(y) + 0.5 - v_cy;
              double d2 = dx * dx + dy * dy;
              if (d2 <= r2) {
                  float strength = float(std::exp(-1.6 * d2 / r2));
                  float& cell = p[y * w + x];
                  if (strength > cell) cell = strength;
              }
          }
      }")))

;; ============================================================================
;; 2. LeNet-5 Model & MNIST Dataset (imported from `lib/nnlib/`)
;; ============================================================================
;; `load-mnist-dataset` is provided by `lib/nnlib/data_mnist.scm`.
;; `LeNet5`, `DataLoader`, and `Trainer` are provided by `lib/nnlib/nnlib.scm`.

;; ============================================================================
;; 4. Stateful MNIST Trainer with Live Hyperparameter Control
;; ============================================================================

(define (fmt-fixed x digits)
  "Format float x with a fixed number of decimal places."
  (let* ((scale (expt 10.0 digits))
         (neg? (< x 0.0))
         (ax (abs x))
         (scaled (inexact->exact (round (* ax scale))))
         (ip (quotient scaled (inexact->exact scale)))
         (fp (remainder scaled (inexact->exact scale)))
         (fstr (number->string fp))
         (pad (let loop ((s fstr))
                (if (< (string-length s) digits)
                    (loop (string-append "0" s))
                    s))))
    (string-append (if neg? "-" "") (number->string ip) "." pad)))

(define (fmt-sci x)
  "Compact human-readable formatting for small hyperparameters (e.g. 0.001, 5e-4)."
  (cond ((= x 0.0) "0")
        ((>= x 0.01) (fmt-fixed x 4))
        ((>= x 0.0001) (fmt-fixed x 5))
        (else (format "~a" x))))

(define-class MNISTTrainer (nn.Trainer)
  "MNIST trainer subclassing `lib/nnlib`'s generic `Trainer` with `DataLoader`s,
bounded live plot histories for the Qt 6 dashboard, and optional OpenVINO NPU/GPU/CPU inference."
  (fields train-x train-y test-x test-y n-train n-test
          net train-loader test-loader
          (batch-size 64)
          (eval-interval 30)
          ;; Optional OpenVINO inference backend ("PyTorch" or OpenVINO device name e.g. "NPU", "GPU", "CPU")
          (infer-backend "PyTorch")
          (ov-pad-model #f)
          (ov-grid-model #f)
          (ov-synced-step -1)
          (last-infer-ms 0.0)
          ;; Bounded 250-point histories for smooth live Qt charts
          (plot-train-loss '())
          (plot-train-acc '())
          (plot-test-loss '())
          (plot-test-acc '())
          (sample-indices '(0 1 2 3 4 5 6 7 8 9)))

  (constructor (dataset)
    (let ((lenet (nn.LeNet5)))
      (super 'init lenet
             'loss-fn      nn.cross-entropy
             'metric-fn    nn.classification-accuracy
             'optimizer    "Adam"
             'lr           0.001
             'weight-decay 0.0001
             'momentum     0.9
             'device       (torch-default-device)
             'log-every    #f)
      (setq train-x      (list-ref dataset 0)
            train-y      (list-ref dataset 1)
            test-x       (list-ref dataset 2)
            test-y       (list-ref dataset 3)
            n-train      (train-x.size 0)
            n-test       (test-x.size 0)
            net          lenet
            epoch        1
            train-loader (nn.DataLoader train-x train-y 'batch-size batch-size 'shuffle #t)
            test-loader  (nn.DataLoader test-x  test-y  'batch-size 512 'shuffle #f)))
    (self 'shuffle-samples!)
    ;; Record initial untrained baseline
    (let ((ev (self 'eval-test! 1000)))
      (setq last-train-loss   (car ev)
            last-train-metric (cadr ev)
            plot-train-loss   (list (car ev))
            plot-train-acc    (list (cadr ev))
            plot-test-loss    (list (car ev))
            plot-test-acc     (list (cadr ev)))))

  (method (set-batch-size! bs)
    "Update mini-batch size live on the underlying `DataLoader`."
    (setq batch-size bs)
    (train-loader 'set-batch-size! bs)
    self)

  (method (shuffle-samples!)
    "Pick 10 random MNIST test indices for the visual prediction grid."
    (let* ((rp (tensor-randperm n-test))
           (top10 ((rp 'narrow 0 0 10) '->list)))
      (setq sample-indices top10)))

  (method (sync-openvino! . rest)
    "Export current LeNet-5 weights to OpenVINO and compile onto target device (e.g. \"NPU\", \"GPU\", \"CPU\")."
    (unless (openvino-available?)
      (error "OpenVINO extension not loaded (run `make openvino`)."))
    (let* ((ov-dev (if (null? rest)
                       (if (equal? infer-backend "PyTorch") (ov-best-device) infer-backend)
                       (car rest)))
           (m1  (net 'export-openvino 1))
           (m10 (net 'export-openvino 10)))
      (setq ov-pad-model   (OVModel m1 ov-dev)
            ov-grid-model  (OVModel m10 ov-dev)
            ov-synced-step step
            infer-backend  ov-dev))
    self)

  (method (set-infer-backend! backend)
    "Switch inference engine between \"PyTorch\" and an OpenVINO device (\"NPU\", \"GPU\", \"CPU\")."
    (if (equal? backend "PyTorch")
        (setq infer-backend "PyTorch")
        (self 'sync-openvino! backend))
    self)

  (method (infer-pad norm-x)
    "Run single-image [1, 1, 28, 28] inference using active backend (PyTorch or OpenVINO NPU/GPU/CPU)."
    (let ((t0 (time-ms)))
      (let ((logits
             (if (and (not (equal? infer-backend "PyTorch")) ov-pad-model)
                 (ov-pad-model norm-x)
                 (let ((was-tr (field net 'training?)))
                   (net 'eval!)
                   (let ((out (no-grad
                                (let ((res (net (if (eq? device 'cpu) norm-x (norm-x 'to device)))))
                                  (if (eq? device 'cpu) res (res 'to 'cpu))))))
                     (when was-tr (net 'train!))
                     out)))))
        (setq last-infer-ms (- (time-ms) t0))
        logits)))

  (method (infer-grid imgs)
    "Run 10-image [10, 1, 28, 28] inference using active backend (PyTorch or OpenVINO NPU/GPU/CPU)."
    (if (and (not (equal? infer-backend "PyTorch")) ov-grid-model)
        (ov-grid-model imgs)
        (let ((was-tr (field net 'training?)))
          (net 'eval!)
          (let ((out (no-grad
                       (let ((res (net (if (eq? device 'cpu) imgs (imgs 'to device)))))
                         (if (eq? device 'cpu) res (res 'to 'cpu))))))
            (when was-tr (net 'train!))
            out))))

  (method (reset!)
    "Reset model weights, optimizer state, DataLoader, and live plot histories."
    (super 'reset!)
    (setq epoch 1)
    (train-loader 'reset!)
    (let ((ev (self 'eval-test! 1000)))
      (setq last-train-loss   (car ev)
            last-train-metric (cadr ev)
            plot-train-loss   (list (car ev))
            plot-train-acc    (list (cadr ev))
            plot-test-loss    (list (car ev))
            plot-test-acc     (list (cadr ev))))
    self)

  (method (epoch-progress)
    "Return integer percentage [0..100] through the current training epoch."
    (min 100 (inexact->exact (floor (* 100.0 (/ (field train-loader 'cursor) n-train))))))

  (method (record-test-eval! tloss tacc)
    (setq plot-test-loss (append plot-test-loss (list tloss))
          plot-test-acc  (append plot-test-acc  (list tacc)))
    (when (> (length plot-test-loss) 250)
      (setq plot-test-loss (cdr plot-test-loss)
            plot-test-acc  (cdr plot-test-acc))))

  (method (eval-test! . rest)
    "Evaluate LeNet-5 on test set via inherited `Trainer.evaluate!` (optional max-samples, default 10,000)."
    (let* ((limit       (if (null? rest) n-test (min n-test (car rest))))
           (max-batches (max 1 (quotient (+ limit 511) 512))))
      (super 'evaluate! test-loader max-batches)))

  (method (step-batch!)
    "Pull next mini-batch from `train-loader` and run `Trainer.train-step!`; returns #t if an epoch just completed."
    (let ((batch (train-loader 'next-batch!))
          (epoch-done #f))
      (when (not batch)
        (setq epoch (+ epoch 1))
        (train-loader 'reset!)
        (set! batch (train-loader 'next-batch!)))
      ;; Delegate forward/backward/step/metrics to generic `Trainer.train-step!`
      (let* ((st   (super 'train-step! (car batch) (cadr batch)))
             (lval (dict-ref st 'loss 0.0))
             (acc  (dict-ref st 'metric 0.0)))
        ;; Keep bounded 250-point chart histories for smooth UI rendering
        (when (= (modulo step 5) 0)
          (setq plot-train-loss (append plot-train-loss (list lval))
                plot-train-acc  (append plot-train-acc  (list acc)))
          (when (> (length plot-train-loss) 250)
            (setq plot-train-loss (cdr plot-train-loss)
                  plot-train-acc  (cdr plot-train-acc))))
        ;; Quick validation check every eval-interval steps
        (when (= (modulo step eval-interval) 0)
          (let ((ev (self 'eval-test! 2000)))
            (self 'record-test-eval! (car ev) (cadr ev))))
        ;; Epoch boundary -> full 10,000-sample test evaluation!
        (when (>= (field train-loader 'cursor) n-train)
          (setq epoch-done #t)
          (let ((ev (self 'eval-test! n-test)))
            (self 'record-test-eval! (car ev) (cadr ev)))))
      epoch-done)))

;; ============================================================================
;; 5. Custom Multi-Series Plot Canvas
;; ============================================================================

(define-class MultiPlotCanvas (gui.Canvas)
  "Dark-themed dual-series auto-scaled 2D line plot canvas for Train vs Test curves."
  (fields (bg "#151724") (grid-col "#282c42") (axis-col "#444a6e"))
  (constructor (w h)
    (super 'init w h))
  (method (plot-dual! ys1 ys2 title label1 col1 label2 col2 fixed-min fixed-max)
    "Plot two series ys1 and ys2 with title, legend, horizontal guides, and live readouts."
    (self 'clear bg)
    (let* ((pad-l 44) (pad-r 14) (pad-t 30) (pad-b 20)
           (pw (- buf-w pad-l pad-r))
           (ph (- buf-h pad-t pad-b))
           (all-y (append ys1 ys2))
           (ymin (if fixed-min fixed-min (if (null? all-y) 0.0 (max 0.0 (* 0.92 (apply min all-y))))))
           (ymax (if fixed-max fixed-max (if (null? all-y) 2.5 (* 1.08 (max 0.05 (apply max all-y))))))
           (span (if (<= (- ymax ymin) 1e-6) 1.0 (- ymax ymin))))

      ;; Title & Legend
      (self 'draw-text 12 19 title "#eef2ff" 10)
      (let* ((v1 (if (null? ys1) 0.0 (list-ref ys1 (- (length ys1) 1))))
             (v2 (if (null? ys2) 0.0 (list-ref ys2 (- (length ys2) 1))))
             (leg1 (format "~a: ~a" label1 (fmt-fixed v1 (if fixed-max 1 3))))
             (leg2 (format "~a: ~a" label2 (fmt-fixed v2 (if fixed-max 1 3)))))
        (self 'draw-rect (- buf-w 215) 11 8 8 col1 #f 0)
        (self 'draw-text (- buf-w 203) 19 leg1 col1 8)
        (self 'draw-rect (- buf-w 106) 11 8 8 col2 #f 0)
        (self 'draw-text (- buf-w 94) 19 leg2 col2 8))

      ;; Horizontal gridlines & Y ticks
      (let loop ((k 0))
        (when (<= k 4)
          (let* ((frac (/ k 4.0))
                 (yval (+ ymin (* (- 1.0 frac) span)))
                 (py   (+ pad-t (* frac ph))))
            (self 'draw-line pad-l py (+ pad-l pw) py grid-col 1.0)
            (self 'draw-text 4 (+ py 4) (fmt-fixed yval (if fixed-max 0 2)) "#8a91b8" 8))
          (loop (+ k 1))))

      ;; Frame border
      (self 'draw-rect pad-l pad-t pw ph #f axis-col 1.0)

      ;; Helper to draw one series
      (let ((draw-series
             (lambda (ys col lw)
               (let ((n (length ys)))
                 (cond
                   ((>= n 2)
                    (let ((pts (let loop ((i 0) (rest ys) (acc '()))
                                 (if (null? rest)
                                     (reverse acc)
                                     (let* ((yv (max ymin (min ymax (car rest))))
                                            (px (+ pad-l (* (/ i (- n 1.0)) pw)))
                                            (py (+ pad-t (- ph (* (/ (- yv ymin) span) ph)))))
                                       (loop (+ i 1) (cdr rest) (cons (list px py) acc)))))))
                      (self 'draw-polyline pts col lw)))
                   ((= n 1)
                    (let* ((yv (max ymin (min ymax (car ys))))
                           (py (+ pad-t (- ph (* (/ (- yv ymin) span) ph)))))
                      (self 'draw-circle (+ pad-l 4) py 3.0 col #f 0))))))))
        (draw-series ys1 col1 2.0)
        (draw-series ys2 col2 2.4)))
    self))

;; ============================================================================
;; 6. Interactive Qt 6 Training & Hyperparameter Dashboard
;; ============================================================================

(define *dashboard-qss*
  "QWidget { background-color: #1b1e2e; color: #e6e9f8; font-family: 'Inter', 'Segoe UI', sans-serif; font-size: 12px; }
   QLabel { color: #d8ddf2; }
   QPushButton { background-color: #2c3250; color: #f0f4ff; border: 1px solid #454d78; border-radius: 5px; padding: 6px 10px; font-weight: bold; }
   QPushButton:hover { background-color: #3a4269; border-color: #67d4ff; }
   QPushButton:pressed { background-color: #232842; }
   QComboBox, QDoubleSpinBox { background-color: #151724; color: #eef2ff; border: 1px solid #3f466b; border-radius: 4px; padding: 3px 6px; }
   QTextEdit { background-color: #121420; color: #b8c2e6; border: 1px solid #323755; border-radius: 4px; font-family: monospace; font-size: 11px; }
   QProgressBar { background-color: #151724; border: 1px solid #3c4366; border-radius: 4px; text-align: center; color: #eef2ff; height: 18px; }
   QProgressBar::chunk { background-color: #38bdf8; border-radius: 3px; }
   QSlider::groove:horizontal { background: #121420; height: 6px; border-radius: 3px; }
   QSlider::handle:horizontal { background: #67d4ff; width: 14px; margin: -4px 0; border-radius: 7px; }")

(define (lr->slider val)
  "Map learning rate [1e-5 .. 0.5] logarithmically to integer slider [0 .. 1000]."
  (let* ((clamped (max 1e-5 (min 0.5 val)))
         (lo (log 1e-5))
         (hi (log 0.5))
         (t  (/ (- (log clamped) lo) (- hi lo))))
    (inexact->exact (round (* 1000.0 t)))))

(define (slider->lr s)
  "Map integer slider [0 .. 1000] logarithmically back to learning rate [1e-5 .. 0.5]."
  (let* ((t (/ s 1000.0))
         (lo (log 1e-5))
         (hi (log 0.5)))
    (exp (+ lo (* t (- hi lo))))))

(define (wd->slider val)
  "Map weight decay {0} U [1e-6 .. 0.1] to integer slider [0 .. 1000]."
  (if (<= val 0.0)
      0
      (let* ((clamped (max 1e-6 (min 0.1 val)))
             (lo (log 1e-6))
             (hi (log 0.1))
             (t  (/ (- (log clamped) lo) (- hi lo))))
        (max 1 (inexact->exact (round (+ 1.0 (* 999.0 t))))))))

(define (slider->wd s)
  "Map integer slider [0 .. 1000] back to weight decay (0 at 0, log-scale [1e-6 .. 0.1])."
  (if (<= s 0)
      0.0
      (let* ((t (/ (- s 1.0) 999.0))
             (lo (log 1e-6))
             (hi (log 0.1)))
        (exp (+ lo (* t (- hi lo)))))))

(define-class LeNetDashboard (gui.Window)
  "Interactive Qt 6 monitoring and hyperparameter control window for LeNet-5 on MNIST."
  (fields trainer
          (running? #f)
          (batches-per-tick 2)
          (syncing-ui? #f)
          (drawing? #f)
          (last-x #f) (last-y #f)
          draw-buf
          timer
          ;; Canvases
          loss-plot acc-plot sample-canvas filter-canvas draw-canvas prob-canvas
          ;; Controls
          start-btn opt-combo dev-combo infer-combo
          lr-slider lr-spin
          wd-slider wd-spin
          mom-slider mom-lbl
          bs-combo act-combo pool-combo
          drop-slider drop-lbl
          speed-slider speed-lbl
          ;; Status widgets
          status-lbl epoch-bar log-box)

  (constructor (tr)
    "Create the LeNet-5 MNIST monitoring dashboard bound to `MNISTTrainer` instance `tr`."
    (super 'init "LiTorch — LeNet-5 on MNIST (Live Hyperparameter Dashboard)" 1180 760)
    (self 'set-style! *dashboard-qss*)
    (setq trainer  tr
          draw-buf (tensor-zeros '(28 28))
          timer    (gui.Timer))

    ;; ---- Canvases ----
    (setq loss-plot     (MultiPlotCanvas 410 215)
          acc-plot      (MultiPlotCanvas 410 215)
          sample-canvas (gui.Canvas 410 210)
          filter-canvas (gui.Canvas 410 105)
          draw-canvas   (gui.Canvas 28 28)
          prob-canvas   (gui.Canvas 232 168))
    (loss-plot.set-min-size! 360 190)
    (acc-plot.set-min-size! 360 190)
    (sample-canvas.set-min-size! 380 200)
    (filter-canvas.set-min-size! 380 96)
    (draw-canvas.set-fixed-size! 168 168)
    (prob-canvas.set-fixed-size! 232 168)

    ;; ---- Status & Log ----
    (setq status-lbl (gui.Label "Initializing...")
          epoch-bar  (gui.ProgressBar 0 100)
          log-box    (gui.TextEdit ""))
    (status-lbl.set-style! "background-color: #151724; border: 1px solid #353c5e; border-radius: 6px; padding: 8px; font-family: monospace; font-size: 11px; color: #e2e8ff;")
    (log-box.set-readonly! #t)
    (log-box.set-min-size! 360 95)

    ;; ---- Training Buttons ----
    (setq start-btn (gui.Button "Start Training"))
    (start-btn.set-style! "background-color: #15803d; border-color: #22c55e; color: #ffffff; font-weight: bold; padding: 8px;")
    (let ((step-btn  (gui.Button "Step 1"))
          (eval-btn  (gui.Button "Eval 10k"))
          (reset-btn (gui.Button "Reset"))
          (shuf-btn  (gui.Button "New Samples"))
          (clr-btn   (gui.Button "Clear Pad")))

      (start-btn.on-click (lambda () (if running? (self 'pause!) (self 'start!))))
      (step-btn.on-click
        (lambda ()
          (trainer.step-batch!)
          (self 'refresh-all!)))
      (eval-btn.on-click
        (lambda ()
          (let ((ev (trainer.eval-test!)))
            (trainer.record-test-eval! (car ev) (cadr ev))
            (self 'log! (format "[Eval 10k] test-loss=~a  test-acc=~a%"
                                (fmt-fixed (car ev) 4) (fmt-fixed (cadr ev) 2)))
            (self 'refresh-all!))))
      (reset-btn.on-click (lambda () (self 'reset!)))
      (shuf-btn.on-click
        (lambda ()
          (trainer.shuffle-samples!)
          (self 'render-samples!)))
      (clr-btn.on-click
        (lambda ()
          (draw-buf.zero!)
          (self 'render-draw-pad!)))

      ;; ---- Hyperparameter Controls ----
      (setq opt-combo (gui.ComboBox "Adam" "AdamW" "SGD"))
      (opt-combo.on-change
        (lambda (_ text)
          (unless syncing-ui?
            (self 'set-optimizer! text))))

      ;; Learning Rate (log slider + 5-decimal spinbox)
      (setq lr-slider (gui.Slider 0 1000 (lr->slider (field trainer 'lr)))
            lr-spin   (gui.SpinBox 0.00001 0.5 (field trainer 'lr)))
      (lr-spin.set-decimals! 5)
      (lr-spin.set-step! 0.0005)
      (lr-slider.on-change
        (lambda (s)
          (unless syncing-ui?
            (let ((v (slider->lr s)))
              (setq syncing-ui? #t)
              (lr-spin.set-value! v)
              (setq syncing-ui? #f)
              (trainer.set-lr! v)
              (self 'update-status!)))))
      (lr-spin.on-change
        (lambda (v)
          (unless syncing-ui?
            (setq syncing-ui? #t)
            (lr-slider.set-value! (lr->slider v))
            (setq syncing-ui? #f)
            (trainer.set-lr! v)
            (self 'update-status!))))

      ;; Weight Decay (log slider + 5-decimal spinbox)
      (setq wd-slider (gui.Slider 0 1000 (wd->slider (field trainer 'weight-decay)))
            wd-spin   (gui.SpinBox 0.0 0.1 (field trainer 'weight-decay)))
      (wd-spin.set-decimals! 5)
      (wd-spin.set-step! 0.0001)
      (wd-slider.on-change
        (lambda (s)
          (unless syncing-ui?
            (let ((v (slider->wd s)))
              (setq syncing-ui? #t)
              (wd-spin.set-value! v)
              (setq syncing-ui? #f)
              (trainer.set-weight-decay! v)
              (self 'update-status!)))))
      (wd-spin.on-change
        (lambda (v)
          (unless syncing-ui?
            (setq syncing-ui? #t)
            (wd-slider.set-value! (wd->slider v))
            (setq syncing-ui? #f)
            (trainer.set-weight-decay! v)
            (self 'update-status!))))

      ;; SGD Momentum
      (setq mom-slider (gui.Slider 0 99 90)
            mom-lbl    (gui.Label "SGD Momentum: 0.90"))
      (mom-slider.on-change
        (lambda (s)
          (let ((m (/ s 100.0)))
            (mom-lbl.set-text! (format "SGD Momentum: ~a" (fmt-fixed m 2)))
            (trainer.set-momentum! m)
            (self 'update-status!))))

      ;; Batch Size
      (setq bs-combo (gui.ComboBox "16" "32" "64" "128" "256"))
      (bs-combo.set-current-index! 2) ; 64
      (bs-combo.on-change
        (lambda (_ text)
          (let ((bs (inexact->exact (string->number text))))
            (trainer.set-batch-size! bs)
            (self 'log! (format "[Hyperparam] Batch size -> ~a" bs))
            (self 'update-status!))))

      ;; Activation & Pooling (live LeNet architecture switches!)
      (setq act-combo (gui.ComboBox "ReLU" "Tanh" "GELU"))
      (act-combo.on-change
        (lambda (_ text)
          (let ((sym (cond ((equal? text "Tanh") 'tanh)
                           ((equal? text "GELU") 'gelu)
                           (else 'relu))))
            ((field trainer 'net) 'set-activation! sym)
            (self 'log! (format "[Arch] Activation -> ~a" text))
            (self 'render-samples!)
            (self 'render-draw-pad!))))

      (setq pool-combo (gui.ComboBox "MaxPool2d" "AvgPool2d (LeNet-5)"))
      (pool-combo.on-change
        (lambda (idx text)
          ((field trainer 'net) 'set-pooling! (if (= idx 1) 'avg 'max))
          (self 'log! (format "[Arch] Pooling -> ~a" text))
          (self 'render-samples!)
          (self 'render-draw-pad!)))

      ;; Dropout
      (setq drop-slider (gui.Slider 0 50 0)
            drop-lbl    (gui.Label "FC Dropout: 0%"))
      (drop-slider.on-change
        (lambda (pct)
          (drop-lbl.set-text! (format "FC Dropout: ~a%" pct))
          ((field trainer 'net) 'set-dropout! (/ pct 100.0))
          (self 'update-status!)))

      ;; ---- Training Device (CPU / Intel Arc XPU / CUDA / Apple MPS) ----
      (let ((avail-devs (torch-devices)))
        (setq dev-combo (gui.ComboBox))
        (for-each (lambda (d)
                    (dev-combo.add-item!
                      (cond ((eq? d 'xpu)  "xpu (Intel Arc GPU)")
                            ((eq? d 'cuda) "cuda (NVIDIA GPU)")
                            ((eq? d 'mps)  "mps (Apple Silicon)")
                            (else          "cpu (oneDNN/MKL)"))))
                  avail-devs)
        (let loop ((i 0) (ds avail-devs))
          (when (not (null? ds))
            (if (eq? (car ds) (field trainer 'device))
                (dev-combo.set-current-index! i)
                (loop (+ i 1) (cdr ds)))))
        (dev-combo.on-change
          (lambda (idx _)
            (unless syncing-ui?
              (let ((d (list-ref avail-devs idx)))
                (trainer.set-device! d)
                (self 'log! (format "[Device] Training device -> ~a" d))
                (self 'update-status!))))))

      ;; ---- Inference Engine (PyTorch or OpenVINO NPU / GPU / CPU) ----
      (let* ((ov-devs (if (openvino-available?) (ov-devices) '()))
             (infer-backends (cons "PyTorch" ov-devs))
             (sync-ov-btn (gui.Button "Sync OV")))
        (setq infer-combo (gui.ComboBox))
        (infer-combo.add-item! "PyTorch (Training Dev)")
        (for-each (lambda (od)
                    (infer-combo.add-item! (format "OpenVINO: ~a" od)))
                  ov-devs)
        (unless (openvino-available?)
          (sync-ov-btn.set-enabled! #f))
        (infer-combo.on-change
          (lambda (idx _)
            (unless syncing-ui?
              (let ((b (list-ref infer-backends idx)))
                (try
                  (begin
                    (trainer.set-infer-backend! b)
                    (self 'log! (format "[Infer] Backend -> ~a" b))
                    (self 'refresh-all!))
                  (catch err
                    (self 'log! (format "[Infer] Failed on ~a: ~a" b err))))))))
        (sync-ov-btn.on-click
          (lambda ()
            (when (openvino-available?)
              (let ((target (if (equal? (field trainer 'infer-backend) "PyTorch")
                                (ov-best-device)
                                (field trainer 'infer-backend))))
                (trainer.sync-openvino! target)
                (self 'log! (format "[OpenVINO] Synced step ~a weights -> ~a"
                                    (field trainer 'step) target))
                (self 'refresh-all!)))))

      ;; Batches per GUI tick
      (setq speed-slider (gui.Slider 1 8 2)
            speed-lbl    (gui.Label "Batches / Tick: 2"))
      (speed-slider.on-change
        (lambda (n)
          (setq batches-per-tick n)
          (speed-lbl.set-text! (format "Batches / Tick: ~a" n))))

      ;; ---- Interactive Mouse Digit Drawing Pad ----
      ;; Note: draw-canvas has a 28x28 backing image displayed at 168x168, so
      ;; LiTorchCanvas already maps mouse (x, y) directly into [0, 28) x [0, 28).
      (let ((paint-segment
             (lambda (x0 y0 x1 y1)
               (let* ((dx (- x1 x0))
                      (dy (- y1 y0))
                      (dist (sqrt (+ (* dx dx) (* dy dy))))
                      (steps (max 1 (inexact->exact (ceiling (* dist 2.0))))))
                 (for (i 0 steps)
                   (let ((t (/ i steps)))
                     (paint-brush! draw-buf (+ x0 (* dx t)) (+ y0 (* dy t)) 1.6)))
                 (self 'render-draw-pad!)))))
        (draw-canvas.on-mouse-press
          (lambda (x y btn)
            (if (= btn 2) ; right-click clears pad
                (begin
                  (setq drawing? #f last-x #f last-y #f)
                  (draw-buf.zero!)
                  (self 'render-draw-pad!))
                (begin
                  (setq drawing? #t last-x x last-y y)
                  (paint-segment x y x y)))))
        (draw-canvas.on-mouse-move
          (lambda (x y buttons)
            (when (and drawing? (> buttons 0))
              (paint-segment (if last-x last-x x) (if last-y last-y y) x y)
              (setq last-x x last-y y))))
        (draw-canvas.on-mouse-release
          (lambda (_ _ _)
            (setq drawing? #f last-x #f last-y #f))))

      ;; ---- Assemble Layout ----
      (let* ((plots-row (gui.HBox loss-plot acc-plot))
             (sample-hdr (gui.HBox (gui.Label "MNIST Test Samples & Live Predictions") shuf-btn))
             (sample-col (gui.VBox sample-hdr sample-canvas))
             (pad-hdr (gui.HBox (gui.Label "Draw a Digit (L-drag / R-clear)") clr-btn))
             (pad-body (gui.HBox draw-canvas prob-canvas))
             (pad-col (gui.VBox pad-hdr pad-body))
             (mid-row (gui.HBox sample-col pad-col))
             (filt-col (gui.VBox (gui.Label "Conv1 Learned 5x5 Filters (cyan=- / amber=+)") filter-canvas))
             (log-col  (gui.VBox (gui.Label "Training & Hyperparameter Log") log-box))
             (bot-row  (gui.HBox filt-col log-col))
             (left-pane (gui.VBox plots-row mid-row bot-row))

             ;; Right control sidebar
             (btn-row1 (gui.HBox start-btn))
             (btn-row2 (gui.HBox step-btn eval-btn reset-btn))
             (dev-row  (gui.HBox (gui.Label "Train Dev:") dev-combo))
             (inf-row  (gui.HBox (gui.Label "Infer:") infer-combo sync-ov-btn))
             (opt-row  (gui.HBox (gui.Label "Optimizer:") opt-combo))
             (lr-row   (gui.HBox (gui.Label "Learn Rate:") lr-spin))
             (wd-row   (gui.HBox (gui.Label "Weight Decay:") wd-spin))
             (bs-row   (gui.HBox (gui.Label "Batch Size:") bs-combo))
             (act-row  (gui.HBox (gui.Label "Activation:") act-combo))
             (pool-row (gui.HBox (gui.Label "Pooling:") pool-combo))
             (hdr-lbl  (gui.Label "LeNet-5 Hyperparameters"))
             (right-pane
              (gui.VBox hdr-lbl
                        status-lbl
                        epoch-bar
                        btn-row1
                        btn-row2
                        dev-row
                        inf-row
                        opt-row
                        lr-row lr-slider
                        wd-row wd-slider
                        mom-lbl mom-slider
                        bs-row
                        act-row
                        pool-row
                        drop-lbl drop-slider
                        speed-lbl speed-slider)))
        (hdr-lbl.set-style! "font-size: 14px; font-weight: bold; color: #67d4ff; padding: 2px 0;")
        (plots-row.set-spacing! 8)
        (mid-row.set-spacing! 10)
        (bot-row.set-spacing! 10)
        (left-pane.set-spacing! 8)
        (right-pane.set-spacing! 5)
        (right-pane.add-stretch 1)

        (let ((right-box (gui.Widget))
              (root (gui.HBox)))
          (right-box.set-layout! right-pane)
          (right-box.set-min-size! 315 680)
          (right-box.set-style! "QWidget { background-color: #1f2336; border-radius: 6px; }")
          (root.add left-pane 3)
          (root.add right-box 1)
          (root.set-spacing! 10)
          (root.set-margins! 10)
          (self 'set-layout! root)))))

    ;; ---- Training Loop Timer (keeps Qt GUI + REPL silky smooth!) ----
    (timer 'on-timeout
      (lambda ()
        (when running?
          (let loop ((k 0))
            (when (< k batches-per-tick)
              (let ((ep-done (trainer 'step-batch!)))
                (when ep-done
                  (self 'log!
                        (format "[Epoch ~a done] test-loss=~a  test-acc=~a%  best=~a%"
                                (field trainer 'epoch)
                                (fmt-fixed (field trainer 'last-val-loss) 4)
                                (fmt-fixed (field trainer 'last-val-metric) 2)
                                (fmt-fixed (field trainer 'best-val-metric) 2)))))
              (loop (+ k 1))))
          (self 'refresh-all!))))

    (self 'log! (format "LeNet-5 ready: ~a params | PyTorch devs=~a | threads=~a"
                        ((field trainer 'net) 'num-parameters) (torch-devices) (torch-num-threads)))
    (if (openvino-available?)
        (self 'log! (format "OpenVINO ~a ready | devices=~a" (ov-version) (ov-devices)))
        (self 'log! "OpenVINO extension not loaded (optional: run `make openvino`)."))
    (self 'log! "Click 'Start Training' or call (dash 'start!) in the REPL.")
    (self 'refresh-all!))

  ;; ---- Programmatic / REPL Control Methods ----
  (method (start!)
    "Start live mini-batch training."
    (setq running? #t)
    (start-btn 'set-text! "Pause Training")
    (start-btn 'set-style! "background-color: #b45309; border-color: #f59e0b; color: #ffffff; font-weight: bold; padding: 8px;")
    (timer 'start! 20)
    (self 'log! "[Trainer] Started.")
    self)

  (method (pause!)
    "Pause mini-batch training while keeping GUI and drawing pad live."
    (setq running? #f)
    (timer 'stop!)
    (start-btn 'set-text! "Resume Training")
    (start-btn 'set-style! "background-color: #15803d; border-color: #22c55e; color: #ffffff; font-weight: bold; padding: 8px;")
    (self 'log! "[Trainer] Paused.")
    self)

  (method (set-optimizer! name)
    "Switch optimizer live (\"Adam\", \"AdamW\", or \"SGD\") and sync GUI."
    (trainer 'set-optimizer! name)
    (setq syncing-ui? #t)
    (cond ((equal? name "Adam")  (opt-combo 'set-current-index! 0))
          ((equal? name "AdamW") (opt-combo 'set-current-index! 1))
          ((equal? name "SGD")   (opt-combo 'set-current-index! 2)))
    (setq syncing-ui? #f)
    (self 'log! (format "[Hyperparam] Optimizer -> ~a (lr=~a, wd=~a)"
                        name (fmt-sci (field trainer 'lr)) (fmt-sci (field trainer 'weight-decay))))
    (self 'update-status!)
    self)

  (method (set-lr! val)
    "Set learning rate live from code or REPL and sync GUI sliders/spinbox."
    (setq syncing-ui? #t)
    (lr-spin 'set-value! val)
    (lr-slider 'set-value! (lr->slider val))
    (setq syncing-ui? #f)
    (trainer 'set-lr! val)
    (self 'log! (format "[Hyperparam] LR -> ~a" (fmt-sci val)))
    (self 'update-status!)
    self)

  (method (set-weight-decay! val)
    "Set weight decay live from code or REPL and sync GUI."
    (setq syncing-ui? #t)
    (wd-spin 'set-value! val)
    (wd-slider 'set-value! (wd->slider val))
    (setq syncing-ui? #f)
    (trainer 'set-weight-decay! val)
    (self 'log! (format "[Hyperparam] Weight Decay -> ~a" (fmt-sci val)))
    (self 'update-status!)
    self)

  (method (reset!)
    "Reset LeNet-5 weights, optimizer state, and plots."
    (trainer 'reset!)
    (self 'log! "[Trainer] Weights & history reset.")
    (self 'refresh-all!)
    self)

  (method (log! msg)
    (log-box 'append! msg))

  ;; ---- Rendering Helpers ----
  (method (update-status!)
    (epoch-bar 'set-value! (trainer 'epoch-progress))
    (status-lbl 'set-text!
      (format "Epoch: ~a   Step: ~a   Speed: ~a img/s\nTrain: loss=~a  acc=~a%  [~a]\nTest : loss=~a  acc=~a%  (best ~a%)\nOpt  : ~a  lr=~a  wd=~a  bs=~a\nInfer: ~a (~a ms)"
              (field trainer 'epoch)
              (field trainer 'step)
              (inexact->exact (round (field trainer 'samples-per-sec)))
              (fmt-fixed (field trainer 'last-train-loss) 4)
              (fmt-fixed (or (field trainer 'last-train-metric) 0.0) 1)
              (field trainer 'device)
              (fmt-fixed (or (field trainer 'last-val-loss) 0.0) 4)
              (fmt-fixed (or (field trainer 'last-val-metric) 0.0) 2)
              (fmt-fixed (max 0.0 (field trainer 'best-val-metric)) 2)
              (field trainer 'opt-name)
              (fmt-sci (field trainer 'lr))
              (fmt-sci (field trainer 'weight-decay))
              (field trainer 'batch-size)
              (field trainer 'infer-backend)
              (fmt-fixed (field trainer 'last-infer-ms) 2))))

  (method (render-plots!)
    (loss-plot 'plot-dual!
               (field trainer 'plot-train-loss)
               (field trainer 'plot-test-loss)
               "Cross-Entropy Loss"
               "Tr" "#38bdf8"
               "Te" "#fb923c"
               0.0 #f)
    (acc-plot 'plot-dual!
              (field trainer 'plot-train-acc)
              (field trainer 'plot-test-acc)
              "Classification Accuracy (%)"
              "Tr" "#4ade80"
              "Te" "#facc15"
              0.0 100.0))

  (method (render-samples!)
    (let* ((idxs (field trainer 'sample-indices))
           (idx-t (tensor idxs 'dtype 'int64))
           (imgs  ((field trainer 'test-x) 'index-select 0 idx-t))
           (lbls  (((field trainer 'test-y) 'index-select 0 idx-t) '->list)))
      (no-grad
        (let* ((logits (trainer 'infer-grid imgs))
               (probs  (nn-softmax logits 1))
               (preds  ((logits 'argmax 1) '->list))
               (confs  (((car (probs 'max 1)) 'mul 100.0) '->list))
               (scale  2)
               (cell-w 80)
               (cell-h 98)
               (pad-x  6)
               (pad-y  6)
               (rgb    (render-mnist-grid imgs 5 2 scale cell-w cell-h pad-x pad-y)))
          (sample-canvas 'set-tensor! rgb #f)
          ;; Draw colored prediction borders & text captions
          (let loop ((i 0) (ls lbls) (ps preds) (cs confs))
            (when (not (null? ls))
              (let* ((r (quotient i 5))
                     (c (remainder i 5))
                     (ox (+ pad-x (* c cell-w) 9))
                     (oy (+ pad-y (* r cell-h) 6))
                     (truth (car ls))
                     (pred  (car ps))
                     (conf  (inexact->exact (round (car cs))))
                     (ok?   (= truth pred))
                     (col   (if ok? "#22c55e" "#ef4444")))
                (sample-canvas 'draw-rect (- ox 2) (- oy 2) 60 60 #f col 2.0)
                (sample-canvas 'draw-text (- ox 2) (+ oy 72)
                               (format "P:~a (~a%)" pred conf) col 8)
                (sample-canvas 'draw-text (- ox 2) (+ oy 84)
                               (format "True: ~a" truth) "#94a3b8" 8))
              (loop (+ i 1) (cdr ls) (cdr ps) (cdr cs))))))))

  (method (render-filters!)
    (no-grad
      (let* ((c1  (field (field trainer 'net) 'c1))
             (w   (field c1 'weight))
             (rgb (render-conv1-filters w 11 11 16)))
        (filter-canvas 'set-tensor! rgb #f)
        (let loop ((k 0))
          (when (< k 6)
            (filter-canvas 'draw-text (+ 22 (* k 66)) 13 (format "F~a" k) "#94a3b8" 8)
            (loop (+ k 1)))))))

  (method (render-draw-pad!)
    ;; Display the 28x28 user sketch on draw-canvas and live 10-class softmax bars on prob-canvas
    (no-grad
      (draw-canvas 'set-tensor! draw-buf #f)
      (prob-canvas 'clear "#151724")
      (let* ((ink ((draw-buf 'max) 'item)))
        (if (< ink 0.05)
            (begin
              (prob-canvas 'draw-text 18 76 "Draw a digit (0-9)" "#94a3b8" 10)
              (prob-canvas 'draw-text 18 96 "on the left pad to" "#64748b" 9)
              (prob-canvas 'draw-text 18 112 "test LeNet-5 live!" "#64748b" 9))
            (let* (;; Normalize exactly like MNIST: (x - 0.1307) / 0.3081
                   (norm-x (((draw-buf 'sub 0.1307) 'div 0.3081) 'reshape '(1 1 28 28)))
                   (logits (trainer 'infer-pad norm-x))
                   (probs  (((nn-softmax logits 1) 'squeeze 0) '->list))
                   (best   ((logits 'argmax 1) 'item)))
              (prob-canvas 'draw-text 8 16
                           (format "Pred:~a (~a%) [~a]"
                                   best (fmt-fixed (* 100.0 (list-ref probs best)) 1)
                                   (field trainer 'infer-backend))
                           "#4ade80" 9)
              (let loop ((d 0) (ps probs))
                (when (not (null? ps))
                  (let* ((p (car ps))
                         (y (+ 24 (* d 14)))
                         (bar-w (max 2 (* p 145.0)))
                         (col (if (= d best) "#4ade80" "#38bdf8")))
                    (prob-canvas 'draw-text 8 (+ y 10) (number->string d) "#cbd5e1" 8)
                    (prob-canvas 'draw-rect 24 (+ y 2) 145 10 "#1e2236" #f 0)
                    (prob-canvas 'draw-rect 24 (+ y 2) bar-w 10 col #f 0)
                    (prob-canvas 'draw-text 174 (+ y 10)
                                 (format "~a%" (inexact->exact (round (* 100.0 p))))
                                 "#94a3b8" 8))
                  (loop (+ d 1) (cdr ps)))))))))

  (method (refresh-all!)
    "Redraw status, plots, test sample grid, Conv1 filters, and drawing pad prediction."
    (self 'update-status!)
    (self 'render-plots!)
    (self 'render-samples!)
    (self 'render-filters!)
    (self 'render-draw-pad!)))

;; ============================================================================
;; 7. Entrypoint (Interactive REPL, Standalone --run, or --smoke-test)
;; ============================================================================

(define mnist-data (mnist.load-mnist-dataset))
(define trainer    (MNISTTrainer mnist-data))
(define net        (field trainer 'net))
(define app        (gui.Application))
(define dash       (LeNetDashboard trainer))
(dash.show)

(cond
  ((member "--smoke-test" *args*)
   (println "[Smoke Test] Running 40 mini-batches + live hyperparameter switches...")
   (for (i 0 19)
     (trainer.step-batch!))
   ;; Test live LR, weight-decay, and optimizer switch!
   (dash.set-lr! 0.002)
   (dash.set-weight-decay! 0.0005)
   (dash.set-optimizer! "AdamW")
   (for (i 0 19)
     (trainer.step-batch!))
   ;; Test SGD + momentum live switch
   (dash.set-optimizer! "SGD")
   (dash.set-lr! 0.02)
   (trainer.step-batch!)
   ;; If optional OpenVINO extension is loaded, test live export & inference too!
   (when (openvino-available?)
     (let ((ov-dev (ov-best-device)))
       (println (format "[Smoke Test] Exporting trained LeNet-5 -> OpenVINO (~a)..." ov-dev))
       (trainer.sync-openvino! ov-dev)
       (let* ((sample ((field trainer 'test-x) 'narrow 0 0 1))
              (ov-logits (trainer.infer-pad sample)))
         (assert (equal? ov-logits.shape '(1 10)) "OpenVINO pad logits should be [1, 10]"))))
   (let ((ev (trainer.eval-test! 1000)))
     (trainer.record-test-eval! (car ev) (cadr ev))
     (dash.refresh-all!)
     (app.process-events)
     (println (format "[Smoke Test] After 41 steps: test-loss=~a  test-acc=~a%"
                      (fmt-fixed (car ev) 4) (fmt-fixed (cadr ev) 2)))
     (assert (> (cadr ev) 70.0) "LeNet-5 should quickly exceed 70% test accuracy on MNIST"))
   (dash.close)
   (println "PASS: lenet_mnist_gui.scm smoke test"))

  ((member "--run" *args*)
   (dash.start!)
   (app.run))

  (*interactive*
   ;; Loaded inside the interactive REPL: return to prompt while window stays live!
   #t)

  (else
   ;; Standalone execution without --run: keep window open until closed.
   (app.run)))
