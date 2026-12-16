;; packages/registry.scm — Official LiTorch Package Registry
;;
;; Used by `(install-package "<name>")`, `(search-packages "<query>")`, and `./lipip`.
;; Entries may have `'kind` of:
;;   'builtin  — ships inside LiTorch `lib/` (with optional `'setup-script` for native SDKs)
;;   'local    — installable package directory bundled under `packages/`
;;   'git      — installable via `git clone` from `'url`
;;   'url      — installable from remote `.tar.gz`/`.zip`/`.scm` `'url`

(
  ((name . "nnlib")
   (version . "1.0.0")
   (kind . builtin)
   (alias . "nn")
   (description . "PyTorch neural network layers, ResNet/ConvNeXt/ViT/GPT, EBMs, CTP-JEPA, AssociativeMemory, HF Hub"))

  ((name . "optim")
   (version . "1.0.0")
   (kind . builtin)
   (alias . "opt")
   (description . "Numerical optimization library: Polak-Ribiere & Fletcher-Reeves CG, BFGS, L-BFGS, Newton-CG"))

  ((name . "image")
   (version . "1.0.0")
   (kind . builtin)
   (alias . "img")
   (description . "Tensor-backed image processing: filters, Canny/Sobel/Harris, morphology, warping, 2D FFT, SSIM"))

  ((name . "audio")
   (version . "1.0.0")
   (kind . builtin)
   (alias . "aud")
   (description . "Audio & speech DSP: WAV I/O, STFT/Mel/MFCC, Time-Domain CQT, LPC, Cepstrum, YIN, TD-PSOLA"))

  ((name . "modular")
   (version . "1.0.0")
   (kind . builtin)
   (alias . "mod")
   (description . "Differentiable Eurorack modular synthesizer (24 audio/CV modules with custom C++ autograd kernels)"))

  ((name . "gui")
   (version . "1.0.0")
   (kind . builtin)
   (alias . "gui")
   (native-so . "build/liblitorch_qt.so")
   (description . "Qt 6 OOP GUI toolkit with non-blocking Live REPL event multiplexing, Canvas, Sprites, Plots"))

  ((name . "gl3d")
   (version . "1.0.0")
   (kind . builtin)
   (alias . "gl")
   (native-so . "build/liblitorch_gl3d.so")
   (description . "Hardware-accelerated Qt 6 + OpenGL 3.3 Core 3D Scene viewer & PyTorch tensor heightfields"))

  ((name . "opencsg")
   (version . "1.0.0")
   (kind . builtin)
   (alias . "csg")
   (native-so . "build/liblitorch_opencsg.so")
   (setup-script . "scripts/setup_opencsg.sh")
   (description . "OpenCSG 1.8.2 interactive parametric 3D solid modeling, ray-casting, and STL export"))

  ((name . "cgal")
   (version . "1.0.0")
   (kind . builtin)
   (alias . "cgal")
   (native-so . "build/liblitorch_cgal.so")
   (setup-script . "scripts/setup_cgal.sh")
   (description . "CGAL 6.x exact B-Rep solid modeling: exact booleans, 3D Minkowski sum, Convex Hull, SDF, STL/OBJ"))

  ((name . "video")
   (version . "1.0.0")
   (kind . builtin)
   (alias . "vid")
   (native-so . "build/liblitorch_video.so")
   (setup-script . "scripts/setup_ffmpeg.sh")
   (description . "Linux V4L2 live camera capture & FFmpeg video file/stream reader/writer into PyTorch Tensors"))

  ((name . "faiss")
   (version . "1.0.0")
   (kind . builtin)
   (alias . "faiss")
   (native-so . "build/liblitorch_faiss.so")
   (setup-script . "scripts/setup_faiss.sh")
   (description . "Meta FAISS vector similarity search (Flat, IVF, SQ8, PQ, HNSW) & K-Means clustering"))

  ((name . "mujoco")
   (version . "1.0.0")
   (kind . builtin)
   (alias . "mj")
   (native-so . "build/liblitorch_mujoco.so")
   (setup-script . "scripts/setup_mujoco.sh")
   (description . "Google DeepMind MuJoCo physics & robotics simulation bridged to PyTorch Tensors"))

  ((name . "raylib")
   (version . "1.0.0")
   (kind . builtin)
   (alias . "rl")
   (native-so . "build/liblitorch_raylib.so")
   (setup-script . "scripts/setup_raylib.sh")
   (description . "raylib 5.5 game engine & 2D/3D hardware renderer bridged to PyTorch Tensors"))

  ((name . "music")
   (version . "1.0.0")
   (kind . builtin)
   (alias . "mus")
   (native-so . "build/liblitorch_music.so")
   (description . "Real-time Linux PipeWire/ALSA audio streaming & ALSA Sequencer MIDI"))

  ((name . "remote")
   (version . "1.0.0")
   (kind . builtin)
   (alias . "rem")
   (description . "Lush-style remote LiTorch interpreters & parallel RPC over pipes, SSH, and TCP"))

  ((name . "vecmath")
   (version . "0.1.0")
   (kind . local)
   (path . "packages/vecmath")
   (alias . "vm")
   (description . "Example installable LiTorch package: clean unprefixed 2D/3D vector & geometry helpers"))
)
