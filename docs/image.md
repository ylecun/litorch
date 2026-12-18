# Tensor Image Processing Library (`lib/image.scm`)

LiTorch ships with a comprehensive, PyTorch-tensor-backed image processing library in [lib/image.scm](../lib/image.scm).

Load it with:
```scheme
(import "image")
```

## Tensor Representation & Device Support
Every function in `lib/image.scm` accepts **2D grayscale `[H, W]`**, **3D multi-channel `[C, H, W]`**, or **4D mini-batches `[N, C, H, W]`** (defaulting to `float32` in `[0.0, 1.0]`), preserves the input rank and device (**CPU or Intel Arc XPU / CUDA**), and stays differentiable wherever mathematically defined.

---

## API Reference

### 1. I/O, Display & Layout Conversions
- `(img-load path ['alpha] ['gray] ['uint8] ['hwc])` — load PNG/JPG/BMP/GIF/WebP as `[C, H, W]` `float32` in `[0, 1]`.
- `(img-save! img path)` — save `[H, W]`, `[C, H, W]`, or `[H, W, C]` tensor to PNG/JPG/BMP/WebP.
- `(img-show img [title] [scale])` — open a non-blocking live Qt 6 viewer window (auto-tiles 4D batches into a grid).
- `(img-to-float img)`, `(img-to-uint8 img)`, `(img-hwc->chw img)`, `(img-chw->hwc img)`, `(img-clamp img [lo] [hi])`, `(img-info img)`.

### 2. Color Space Conversions
- `(img-rgb->gray img)` (ITU-R BT.601), `(img-gray->rgb img)`, `(img-rgba->rgb img [bg-rgb])`
- `(img-rgb->hsv img)`, `(img-hsv->rgb img)`
- `(img-rgb->yuv img)`, `(img-yuv->rgb img)`
- `(img-rgb->lab img)` (CIE L\*a\*b\* D65)

### 3. Tone, Contrast, Histograms & Thresholding
- `(img-brightness img delta)`, `(img-contrast img factor)`, `(img-gamma img gamma)`, `(img-invert img)`
- `(img-saturation img factor)`, `(img-hue img delta)`
- `(img-normalize img mean std)`, `(img-auto-contrast img [percentile])`
- `(img-threshold img thresh)`, `(img-otsu-threshold img [bins])`
- `(img-histogram img [bins] [lo] [hi])`, `(img-equalize img [bins])`
- `(img-posterize img levels)`, `(img-solarize img [thresh])`, `(img-blend a b alpha)`

### 4. Geometric Transforms & Differentiable Spatial Warping
Backed by `nn-interpolate`, `nn-affine-grid`, `nn-grid-sample`, and multi-mode `nn-pad`:
- `(img-resize img new-h new-w [mode] [align-corners?])` (`'bilinear`, `'bicubic`, `'nearest`, `'area`)
- `(img-crop img top left h w)`, `(img-center-crop img h w)`
- `(img-pad img pad [mode] [value])` (`'reflect`, `'replicate`, `'constant`, `'circular`)
- `(img-hflip img)`, `(img-vflip img)`, `(img-rot90 img [k])`
- `(img-rotate img angle-deg [mode] [padding-mode])` (aspect-ratio corrected, differentiable)
- `(img-translate img dx-px dy-px [mode] [padding-mode])`
- `(img-scale img sx [sy] [mode] [padding-mode])`, `(img-shear img sx [sy] [mode] [padding-mode])`
- `(img-affine img theta-2x3 [mode] [padding-mode])`
- `(img-warp-perspective img H-inv-3x3 [out-h out-w] [mode] [padding-mode])`

### 5. 2D Filtering, Convolution & Denoising
Backed by depthwise `nn-conv2d` and vectorized `nn-unfold`:
- `(img-convolve img kernel [padding-mode])`, `(img-convolve-separable img k1d-x [k1d-y] [padding-mode])`
- `(img-gaussian-kernel ksize sigma)`, `(img-gaussian-blur img sigma [ksize] [padding-mode])`, `(img-box-blur img ksize [padding-mode])`
- `(img-sharpen img [amount])`, `(img-unsharp-mask img [sigma] [amount])`
- `(img-median-blur img [ksize])` (vectorized via `nn-unfold` + `tensor-sort`)
- `(img-bilateral-filter img [ksize] [sigma-space] [sigma-color])` (vectorized edge-preserving smoothing)

### 6. Gradients, Edges, Corners & Multi-Scale Pyramids
- `(img-sobel img)` / `(img-scharr img)` → `(list gx gy magnitude angle-rad)`
- `(img-laplacian img [diag?])`, `(img-dog img sigma1 sigma2)`
- `(img-canny img [low] [high] [sigma] [hyst-iters])` (Sobel + vectorized 4-direction NMS + hysteresis)
- `(img-harris-corners img [k] [sigma] [thresh-ratio])` → `(list response corner-mask)`
- `(img-gaussian-pyramid img levels [sigma])`, `(img-laplacian-pyramid img levels [sigma])`

### 7. Morphological Operations (via `nn-max-pool2d`)
- `(img-dilate img [ksize] [iters])`, `(img-erode img [ksize] [iters])`
- `(img-open img ...)`, `(img-close img ...)`, `(img-morph-gradient img ...)`
- `(img-tophat img ...)`, `(img-blackhat img ...)`

### 8. Frequency Domain (2D FFT)
- `(img-fft2 img)`, `(img-ifft2 spec)`, `(img-fft-magnitude img)`
- `(img-fft-lowpass img cutoff [smooth?])`, `(img-fft-highpass img cutoff [smooth?])`, `(img-fft-bandpass img lo hi [smooth?])`

### 9. Quality Metrics, Noise & Synthetic Generators
- `(img-mse a b)`, `(img-psnr a b [data-range])`, `(img-ssim a b [sigma] [data-range])`
- `(img-add-gaussian-noise img [sigma])`, `(img-add-salt-pepper-noise img [prob])`
- `(img-checkerboard h w [tile])`, `(img-gradient-2d h w)`, `(img-make-grid batch [nrow] [padding] [pad-value])`

---

## Example
```scheme
(import "image")

(define img   (img-load "photo.png"))
(define sharp (img-unsharp-mask (img-bilateral-filter img 5 2.0 0.1) 1.5 0.8))
(define edges (img-canny img 0.1 0.3 1.0))
(define rot   (img-rotate img 15.0 'bicubic 'reflection))

;; Run the exact same pipeline on Intel Arc XPU:
(define x-gpu (img 'to 'xpu))
(define blur-gpu (img-gaussian-blur x-gpu 2.0))

;; Display side-by-side in a live Qt window from the REPL:
(img-show (img-make-grid (tensor-stack (list img sharp rot (img-gray->rgb edges)) 0) 2))
```

## Included Interactive Example
See [examples/graphics/image_demo.scm](../examples/graphics/image_demo.scm) for a full 10-stage tensor image processing showcase with an interactive Qt 6 viewer (live rotation & Gaussian blur sliders, 8-panel contact sheet, PSNR/SSIM metrics):
```bash
./litorch examples/graphics/image_demo.scm             # synthetic multi-feature scene
./litorch examples/graphics/image_demo.scm photo.png   # run on your own PNG/JPG image
```

<!-- doc-nav -->
---

← Previous: [Hardware Acceleration & OpenVINO](accelerators.md) · [Documentation Index](README.md) · Next: [Camera & FFmpeg Video I/O](video.md) →
