# Live Camera (V4L2 / AVFoundation) & FFmpeg Video I/O (`lib/video.scm`)

LiTorch provides a unified native C++17 video capture and decoding/encoding extension paired with an OOP library ([lib/video.scm](../lib/video.scm)) that automatically selects the host OS backend via `(os-platform)` and delivers frames directly as PyTorch `Tensor`s (`[H, W, 3]` `uint8` or `[3, H, W]` `float32` in `[0, 1]`, on `cpu`, `xpu`, `cuda`, or `mps`):

- **Linux V4L2 (`Camera`, `src/video_ext.cpp` → `build/liblitorch_video.so`)**: low-latency DMA `mmap` ring-buffer streaming with a dedicated background capture thread (always returns the freshest frame with zero stale queue lag), automatic pixel format negotiation (`NV12`, `YUYV`, `UYVY`, `YU12`/`YV12`, `MJPG` via `libjpeg`, `RGB24`, `BGR24`, `GREY`), and hardware camera controls (`exposure`, `gain`, `brightness`, `focus`, `white-balance`, ...).
- **macOS AVFoundation (`Camera`, `src/video_macos.mm` → `build/liblitorch_video_macos.so`)**: native macOS webcam & Continuity Camera capture delivering RGB tensors via the exact same `Camera` API (built automatically by `bash scripts/setup_macos.sh` alongside Homebrew `ffmpeg`).
- **FFmpeg (`VideoReader` & `VideoWriter`)**: native `libavformat`/`libavcodec`/`libswscale` decoding of `.mp4`, `.mkv`, `.avi`, `.webm`, `.mov`, `.gif`, and `rtsp://`/`http://` streams (single frames, stacked 4D `[T, 3, H, W]` batches, on-the-fly resizing, timestamp seeking), plus hardware/H.264 video encoding directly from PyTorch tensors.

---

## 1. Installation & Building

```bash
# 1. Install FFmpeg (libavformat/libavcodec/libswscale) into .opt/ffmpeg & build
bash scripts/setup_ffmpeg.sh

# 2. Build (or rebuild) the native extension
make -j$(nproc) video          # or: make USE_XPU=1 video

# 3. Verify with unit tests & live vision studio
./litorch tests/test_video.scm
./litorch examples/graphics/video_camera_demo.scm
```

*(Note: `make video` also works without FFmpeg installed, enabling V4L2 camera capture alone.)*

---

## 2. Quick Start

### Grab Live Camera Frames into PyTorch Tensors (V4L2)
```scheme
(import "video")

;; Discover attached V4L2 cameras & formats
(println (camera-list))
(println (camera-formats "/dev/video0"))

;; Open camera (auto-negotiates NV12 / YUYV / MJPG / RGB24)
(define cam (Camera "/dev/video0"))

;; Grab as [H, W, 3] uint8 RGB Tensor (for Canvas / lib/image.scm)
(define img (cam.grab))

;; Or directly as [3, H, W] float32 in [0, 1] on Intel Arc XPU for neural nets!
(define x   (cam.grab 'layout 'chw 'dtype 'float32 'device 'xpu))

;; Hardware camera controls (UVC cameras)
(println (cam.controls))
;; (cam.set-control! 'brightness 128)

(cam.close!)
```

### Read & Write Video Files via FFmpeg
```scheme
(import "video")

;; Open video file or RTSP stream with on-the-fly resizing to 224x224
(define vr (VideoReader "clip.mp4" 'width 224 'height 224))
(println (vr.info))

;; Decode single frame -> [3, 224, 224] float32 Tensor in [0, 1]
(define f0 (vr.read 'layout 'chw 'dtype 'float32))

;; Decode a 16-frame temporal batch with stride 2 -> [16, 3, 224, 224] float32 Tensor
(define clip (vr.read-batch 16 'stride 2 'layout 'chw 'dtype 'float32))

;; Seek to 5.0 seconds and continue reading
(vr.seek! 5.0)
(define f5 (vr.read))
(vr.close!)

;; One-liner to read a full clip or write a 4D Tensor back to MP4:
(define all-frames (video-read-all "clip.mp4" 'max-frames 64 'width 224 'height 224))
(video-write-tensor "/tmp/out.mp4" all-frames 'fps 30.0)
```

---

## 3. API Reference

### `Camera` (V4L2)
| Method / Function | Description |
|---|---|
| `(camera-list)` | Enumerate `/dev/video*` streaming capture devices (`device`, `card`, `driver`, `formats`). |
| `(camera-formats [device="/dev/video0"])` | Enumerate supported 4CC pixel formats, frame sizes, and frame rates. |
| `(Camera [dev] ['width 0] ['height 0] ['fps 30] ['format "auto"] ['buffers 4])` | Open V4L2 device (`dev` = `"/dev/video0"` or integer `0`) and start DMA capture thread. |
| `(cam.grab ['layout 'hwc] ['dtype 'uint8] ['wait-new? #t] ['timeout-ms 2000] ['device #f])` | Return latest RGB frame as a PyTorch Tensor (`[H,W,3]` or `[3,H,W]`), or `#f` on timeout. (Alias: `cam.read`.) |
| `(cam.grab-with-meta ...)` | Return `(list frame-tensor timestamp-sec frame-seq)` or `()`. |
| `(cam.info)` / `(cam.width)` / `(cam.height)` / `(cam.fps)` / `(cam.pixel-format)` / `(cam.open?)` | Inspect active capture properties. |
| `(cam.controls)` / `(cam.get-control name)` / `(cam.set-control! name val)` | Query/adjust V4L2 controls (`'brightness`, `'contrast`, `'saturation`, `'gain`, `'exposure`, `'auto-exposure`, `'white-balance`, `'focus`, `'zoom`, or integer ID). |
| `(cam.close!)` | Stop capture thread, unmap DMA buffers, and close device. |

### `VideoReader` & `VideoWriter` (FFmpeg)
| Method / Function | Description |
|---|---|
| `(VideoReader path ['width 0] ['height 0] ['threads 0])` | Open video file or network URL (`rtsp://`, `http://`), optionally resizing via `libswscale`. |
| `(vr.read ['layout 'hwc] ['dtype 'uint8] ['device #f])` | Decode next frame as a PyTorch Tensor (or `#f` at EOF). |
| `(vr.read-with-meta ...)` | Decode next frame → `(list tensor pts-sec frame-idx)` or `()`. |
| `(vr.read-batch n ['stride 1] ['layout 'chw] ['dtype 'float32] ['device #f])` | Stack up to `n` frames into a 4D Tensor (`[T, 3, H, W]` or `[T, H, W, 3]`). |
| `(vr.seek! time-sec)` | Seek backward to nearest keyframe at `time-sec` and flush decoder buffers. |
| `(vr.info)` / `(vr.width)` / `(vr.height)` / `(vr.fps)` / `(vr.duration)` / `(vr.frame-count)` / `(vr.position)` | Inspect stream metadata. |
| `(VideoWriter path w h ['fps 30.0] ['codec "auto"] ['bitrate 4000000])` | Open H.264/MPEG4 video encoder (`w`, `h` must be even). |
| `(vw.write! frame)` / `(vw.write-batch! frames-4d)` / `(vw.close!)` | Encode `[H,W,3]`/`[3,H,W]` or 4D `[T,...]` PyTorch Tensors and finalize file. |
| `(video-open source ...)` | Opens a `Camera` for `"/dev/videoN"` or integer index, else a `VideoReader`. |
| `(video-read-all path ...)` / `(video-write-tensor path frames-4d ...)` | One-line video file ↔ 4D PyTorch Tensor helpers. |

<!-- doc-nav -->
---

← Previous: [Tensor Image Processing](image.md) · [Documentation Index](README.md) · Next: [Audio & Speech DSP](audio.md) →
