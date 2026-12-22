UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
  CXX ?= clang++
  BREW_PREFIX := $(shell brew --prefix 2>/dev/null || echo /opt/homebrew)
  SYS_PREFIX ?= $(BREW_PREFIX)
  PY_TORCH_PREFIX := $(shell python3 -c "import torch, os; print(os.path.dirname(torch.__file__))" 2>/dev/null)
  TORCH_PREFIX ?= $(if $(PY_TORCH_PREFIX),$(PY_TORCH_PREFIX),$(SYS_PREFIX))
  USE_XPU := 0
else
  CXX ?= g++
  SYS_PREFIX ?= $(if $(CONDA_PREFIX),$(CONDA_PREFIX),/usr)
  PY_TORCH_PREFIX := $(shell python3 -c "import torch, os; print(os.path.dirname(torch.__file__))" 2>/dev/null)
  PY_TORCH_ABI := $(shell python3 -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))" 2>/dev/null)
  # Switchable hardware acceleration options:
  #   USE_XPU=auto  (default): link libtorch_xpu.so automatically if present in TORCH_PREFIX/lib
  #   USE_XPU=0              : disable Intel Arc GPU (XPU) linking
  #   USE_XPU=1              : enable Intel Arc GPU (XPU) support (auto-uses .opt/torch-xpu if present)
  #   USE_CUDA=auto (default): link libtorch_cuda.so automatically if present in TORCH_PREFIX/lib
  #   USE_CUDA=0             : disable NVIDIA CUDA linking
  #   USE_CUDA=1             : force NVIDIA CUDA linking
  #   CXX11_ABI=0|1          : override libtorch _GLIBCXX_USE_CXX11_ABI (auto-detected from Python torch, default 1)
  #   NATIVE_ARCH=1          : add -march=native to core binary (default 0 for portable builds)
  USE_XPU ?= auto
  USE_CUDA ?= auto
  OPT_XPU_TORCH := $(firstword $(wildcard .opt/torch-xpu/lib/python*/site-packages/torch))
  OPT_LIBTORCH  := $(if $(wildcard .opt/libtorch/include/torch/torch.h),.opt/libtorch,)
  ifeq ($(USE_XPU),1)
    TORCH_PREFIX ?= $(if $(OPT_XPU_TORCH),$(OPT_XPU_TORCH),$(if $(PY_TORCH_PREFIX),$(PY_TORCH_PREFIX),$(if $(OPT_LIBTORCH),$(OPT_LIBTORCH),$(SYS_PREFIX))))
  else
    TORCH_PREFIX ?= $(if $(PY_TORCH_PREFIX),$(PY_TORCH_PREFIX),$(if $(OPT_LIBTORCH),$(OPT_LIBTORCH),$(SYS_PREFIX)))
  endif
  CXX11_ABI ?= $(if $(PY_TORCH_ABI),$(PY_TORCH_ABI),1)
endif

NATIVE_ARCH ?= 0
TORCH_PREFIX_ABS := $(abspath $(TORCH_PREFIX))
SYS_PREFIX_ABS   := $(abspath $(SYS_PREFIX))
TORCH_NEEDS_CXX20 := $(shell grep -q -- '-std=c++20\|/std:c++20' "$(TORCH_PREFIX_ABS)/share/cmake/Torch/TorchConfig.cmake" 2>/dev/null && echo 1)
CXX_STD ?= $(if $(TORCH_NEEDS_CXX20),c++20,c++17)

ifeq ($(UNAME_S),Darwin)
  READLINE_PREFIX := $(shell brew --prefix readline 2>/dev/null || echo $(BREW_PREFIX)/opt/readline)
  LIBFFI_PREFIX   := $(shell brew --prefix libffi 2>/dev/null || echo $(BREW_PREFIX)/opt/libffi)
  QT_PREFIX       := $(shell brew --prefix qt@6 2>/dev/null || brew --prefix qt 2>/dev/null || echo $(BREW_PREFIX)/opt/qt@6)
  LIBOMP_PREFIX   := $(shell brew --prefix libomp 2>/dev/null || echo $(BREW_PREFIX)/opt/libomp)

  CXXFLAGS := -std=$(CXX_STD) -O3 -Wall -Wextra -Wno-unused-parameter -DLITORCH_TORCH_PREFIX=\"$(TORCH_PREFIX_ABS)\" -fPIC
  ifeq ($(NATIVE_ARCH),1)
    CXXFLAGS += -mcpu=native
  endif

  SHARED_FLAGS := -shared -undefined dynamic_lookup
  EXTRA_CORE_INC := -isystem $(READLINE_PREFIX)/include -isystem $(LIBFFI_PREFIX)/include
  SYS_INC_FLAG := -isystem $(SYS_PREFIX_ABS)/include
  SYS_CORE_INC_FLAG := -I$(SYS_PREFIX_ABS)/include
  SYS_LIB_FLAGS := -L$(SYS_PREFIX_ABS)/lib -Wl,-rpath,$(SYS_PREFIX_ABS)/lib
  INCLUDES := -Isrc -Iinclude -isystem $(TORCH_PREFIX_ABS)/include -isystem $(TORCH_PREFIX_ABS)/include/torch/csrc/api/include $(EXTRA_CORE_INC) $(SYS_INC_FLAG)
  CORE_LDFLAGS := -Wl,-export_dynamic \
                  -L$(READLINE_PREFIX)/lib -Wl,-rpath,$(READLINE_PREFIX)/lib \
                  -L$(LIBFFI_PREFIX)/lib -Wl,-rpath,$(LIBFFI_PREFIX)/lib \
                  $(SYS_LIB_FLAGS)
  TORCH_LDFLAGS := -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib \
                   $(SYS_LIB_FLAGS)
  XPU_RPATH :=
  TORCH_LIBS := -ltorch -ltorch_cpu -lc10
  CORE_LIBS  := -lffi -lreadline -ldl -pthread

  QT_INCLUDES := -F$(QT_PREFIX)/lib -isystem $(QT_PREFIX)/include \
                 -isystem $(QT_PREFIX)/lib/QtCore.framework/Headers \
                 -isystem $(QT_PREFIX)/lib/QtGui.framework/Headers \
                 -isystem $(QT_PREFIX)/lib/QtWidgets.framework/Headers
  QT_LIBS     := -F$(QT_PREFIX)/lib -Wl,-rpath,$(QT_PREFIX)/lib -framework QtWidgets -framework QtGui -framework QtCore
  QT_GL_INCLUDES := $(QT_INCLUDES) \
                    -isystem $(QT_PREFIX)/lib/QtOpenGL.framework/Headers \
                    -isystem $(QT_PREFIX)/lib/QtOpenGLWidgets.framework/Headers
  QT_GL_LIBS     := -framework QtOpenGLWidgets -framework QtOpenGL $(QT_LIBS) -framework OpenGL

  HAS_QT_GUI := $(wildcard $(QT_PREFIX)/lib/QtWidgets.framework/Headers/QWidget)
  HAS_QT_GL  := $(wildcard $(QT_PREFIX)/lib/QtOpenGLWidgets.framework/Headers/QOpenGLWidget)
  MUSIC_SO   := build/liblitorch_music_macos.so
  VIDEO_SO   := build/liblitorch_video_macos.so
  HAS_MUSIC  := 1

  FFMPEG_PREFIX     ?= $(shell brew --prefix ffmpeg 2>/dev/null || echo $(SYS_PREFIX_ABS))
  FFMPEG_PREFIX_ABS := $(abspath $(FFMPEG_PREFIX))
  HAS_FFMPEG        := $(wildcard $(FFMPEG_PREFIX_ABS)/include/libavformat/avformat.h)
  HAS_LIBJPEG       := $(wildcard $(SYS_PREFIX_ABS)/include/jpeglib.h)
  VIDEO_FLAGS       := -DLITORCH_WITH_AVFOUNDATION=1 $(if $(HAS_LIBJPEG),-DLITORCH_WITH_LIBJPEG=1,) $(if $(HAS_FFMPEG),-DLITORCH_WITH_FFMPEG=1,)
  VIDEO_INCLUDES    := $(if $(HAS_FFMPEG),-isystem $(FFMPEG_PREFIX_ABS)/include,)
  ifneq ($(HAS_FFMPEG),)
    ifeq ($(FFMPEG_PREFIX_ABS),$(SYS_PREFIX_ABS))
      VIDEO_LDFLAGS :=
    else
      VIDEO_LDFLAGS := -L$(FFMPEG_PREFIX_ABS)/lib -Wl,-rpath,$(FFMPEG_PREFIX_ABS)/lib
    endif
  else
    VIDEO_LDFLAGS   :=
  endif
  VIDEO_LIBS        := -framework AVFoundation -framework CoreMedia -framework CoreVideo -framework Foundation \
                       $(if $(HAS_LIBJPEG),-ljpeg,) $(if $(HAS_FFMPEG),-lavformat -lavcodec -lavutil -lswscale,) -lpthread
  HAS_VIDEO         := 1

  RAYLIB_EXTRA_LIBS := -framework OpenGL -framework Cocoa -framework IOKit -framework CoreVideo
  OPENCSG_GL_LIB    := -framework OpenGL
  FAISS_OMP_FLAGS   := $(if $(wildcard $(LIBOMP_PREFIX)/include/omp.h),-Xpreprocessor -fopenmp -isystem $(LIBOMP_PREFIX)/include,)
  ifneq ($(wildcard $(LIBOMP_PREFIX)/lib/libomp.dylib),)
    FAISS_OMP_LIBS  := -L$(LIBOMP_PREFIX)/lib -Wl,-rpath,$(LIBOMP_PREFIX)/lib -lomp
  else
    FAISS_OMP_LIBS  :=
  endif
else
  OPENVINO_PREFIX ?= $(if $(wildcard .opt/openvino/include/openvino/openvino.hpp),.opt/openvino,$(if $(wildcard $(TORCH_PREFIX_ABS)/include/openvino/openvino.hpp),$(TORCH_PREFIX_ABS),/opt/intel/openvino/runtime))

  CXXFLAGS := -std=$(CXX_STD) -O3 -Wall -Wextra -Wno-unused-parameter -D_GLIBCXX_USE_CXX11_ABI=$(CXX11_ABI) -DLITORCH_TORCH_PREFIX=\"$(TORCH_PREFIX_ABS)\" -fPIC
  ifeq ($(NATIVE_ARCH),1)
    CXXFLAGS += -march=native
  endif

  # Never pass -I/usr/include or -isystem /usr/include to GCC (breaks #include_next in <cstdlib>).
  ifeq ($(filter /usr /usr/local,$(SYS_PREFIX_ABS)),)
    SYS_INC_FLAG := -isystem $(SYS_PREFIX_ABS)/include
    SYS_CORE_INC_FLAG := -I$(SYS_PREFIX_ABS)/include
    SYS_LIB_FLAGS := -L$(SYS_PREFIX_ABS)/lib -Wl,-rpath,$(SYS_PREFIX_ABS)/lib
  else
    SYS_INC_FLAG :=
    SYS_CORE_INC_FLAG :=
    SYS_LIB_FLAGS :=
  endif

  # Extra runtime library directory for pip-installed PyTorch XPU wheels (SYCL/oneAPI libs)
  XPU_EXTRA_LIBDIR ?= $(if $(wildcard $(TORCH_PREFIX_ABS)/../../../libsycl.so*),$(abspath $(TORCH_PREFIX_ABS)/../../..),)
  ifneq ($(XPU_EXTRA_LIBDIR),)
    XPU_RPATH := -L$(XPU_EXTRA_LIBDIR) -Wl,-rpath,$(XPU_EXTRA_LIBDIR) -Wl,-rpath-link,$(XPU_EXTRA_LIBDIR)
  else
    XPU_RPATH :=
  endif

  HAS_XPU_SO := $(wildcard $(TORCH_PREFIX_ABS)/lib/libtorch_xpu.so)
  ifeq ($(USE_XPU),1)
    ENABLE_XPU := 1
  else ifeq ($(USE_XPU),auto)
    ifneq ($(HAS_XPU_SO),)
      ENABLE_XPU := 1
    endif
  endif

  HAS_CUDA_SO := $(wildcard $(TORCH_PREFIX_ABS)/lib/libtorch_cuda.so)
  HAS_C10_CUDA_SO := $(wildcard $(TORCH_PREFIX_ABS)/lib/libc10_cuda.so)
  ifeq ($(USE_CUDA),1)
    ENABLE_CUDA := 1
  else ifeq ($(USE_CUDA),auto)
    ifneq ($(HAS_CUDA_SO),)
      ENABLE_CUDA := 1
    endif
  endif

  SHARED_FLAGS := -shared
  EXTRA_CORE_INC :=
  INCLUDES := -Isrc -Iinclude -isystem $(TORCH_PREFIX_ABS)/include -isystem $(TORCH_PREFIX_ABS)/include/torch/csrc/api/include $(SYS_INC_FLAG)
  CORE_LDFLAGS  := -rdynamic $(SYS_LIB_FLAGS)
  TORCH_LDFLAGS := -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(XPU_RPATH) $(SYS_LIB_FLAGS)
  TORCH_LIBS := -ltorch -ltorch_cpu -lc10
  ifeq ($(ENABLE_XPU),1)
    TORCH_LIBS += -Wl,--no-as-needed -ltorch_xpu -lc10_xpu -Wl,--as-needed
    CXXFLAGS += -DLITORCH_WITH_XPU=1
  endif
  ifeq ($(ENABLE_CUDA),1)
    TORCH_LIBS += -Wl,--no-as-needed -ltorch_cuda $(if $(HAS_C10_CUDA_SO),-lc10_cuda,) -Wl,--as-needed
    CXXFLAGS += -DLITORCH_WITH_CUDA=1
  endif
  CORE_LIBS  := -lffi -lreadline -ldl -pthread

  QT6_INC_DIR := $(firstword $(wildcard $(SYS_PREFIX_ABS)/include/qt6 /usr/include/x86_64-linux-gnu/qt6 /usr/include/aarch64-linux-gnu/qt6 /usr/include/qt6))
  QT_INCLUDES := -isystem $(QT6_INC_DIR) \
                 -isystem $(QT6_INC_DIR)/QtCore \
                 -isystem $(QT6_INC_DIR)/QtGui \
                 -isystem $(QT6_INC_DIR)/QtWidgets
  QT_LIBS     := -lQt6Widgets -lQt6Gui -lQt6Core

  QT_GL_INCLUDES := $(QT_INCLUDES) \
                    -isystem $(QT6_INC_DIR)/QtOpenGL \
                    -isystem $(QT6_INC_DIR)/QtOpenGLWidgets
  QT_GL_LIBS     := -lQt6OpenGLWidgets -lQt6OpenGL $(QT_LIBS)

  HAS_QT_GUI := $(wildcard $(QT6_INC_DIR)/QtWidgets/QWidget)
  HAS_QT_GL  := $(wildcard $(QT6_INC_DIR)/QtOpenGLWidgets/QOpenGLWidget)
  MUSIC_SO   := build/liblitorch_music.so
  VIDEO_SO   := build/liblitorch_video.so
  HAS_MUSIC  := $(wildcard /usr/include/alsa/asoundlib.h)

  FFMPEG_PREFIX     ?= $(if $(wildcard .opt/ffmpeg/include/libavformat/avformat.h),.opt/ffmpeg,/usr)
  FFMPEG_PREFIX_ABS := $(abspath $(FFMPEG_PREFIX))
  HAS_FFMPEG        := $(wildcard $(FFMPEG_PREFIX_ABS)/include/libavformat/avformat.h)
  HAS_V4L2          := $(wildcard /usr/include/linux/videodev2.h)
  HAS_LIBJPEG       := $(or $(wildcard $(SYS_PREFIX_ABS)/include/jpeglib.h),$(wildcard /usr/include/jpeglib.h))
  VIDEO_FLAGS       := $(if $(HAS_V4L2),-DLITORCH_WITH_V4L2=1,) $(if $(HAS_LIBJPEG),-DLITORCH_WITH_LIBJPEG=1,) $(if $(HAS_FFMPEG),-DLITORCH_WITH_FFMPEG=1,)
  VIDEO_INCLUDES    := $(if $(HAS_FFMPEG),$(if $(filter /usr /usr/local,$(FFMPEG_PREFIX_ABS)),,-isystem $(FFMPEG_PREFIX_ABS)/include),)
  ifneq ($(HAS_FFMPEG),)
    ifneq ($(filter /usr /usr/local,$(FFMPEG_PREFIX_ABS)),)
      VIDEO_LDFLAGS :=
    else
      VIDEO_LDFLAGS := -L$(FFMPEG_PREFIX_ABS)/lib -Wl,-rpath,$(FFMPEG_PREFIX_ABS)/lib
    endif
  else
    VIDEO_LDFLAGS   :=
  endif
  VIDEO_LIBS        := $(if $(HAS_LIBJPEG),-ljpeg,) $(if $(HAS_FFMPEG),-lavformat -lavcodec -lavutil -lswscale,) -lpthread
  HAS_VIDEO         := $(or $(HAS_V4L2),$(HAS_FFMPEG))

  RAYLIB_EXTRA_LIBS := -lm -ldl -lpthread
  OPENCSG_GL_LIB    := -lGL
  FAISS_OMP_FLAGS   := -fopenmp
  FAISS_OMP_LIBS    := -fopenmp
endif

OV_LIBDIR   := $(abspath $(if $(wildcard $(OPENVINO_PREFIX)/lib/libopenvino.so),$(OPENVINO_PREFIX)/lib,$(OPENVINO_PREFIX)/lib/intel64))
OV_INCLUDES := -isystem $(OPENVINO_PREFIX)/include
OV_LDFLAGS  := -L$(OV_LIBDIR) -Wl,-rpath,$(OV_LIBDIR)
OV_LIBS     := -lopenvino

MUJOCO_PREFIX   ?= $(if $(wildcard .opt/mujoco/include/mujoco/mujoco.h),.opt/mujoco,$(SYS_PREFIX_ABS))
MUJOCO_PREFIX_ABS := $(abspath $(MUJOCO_PREFIX))
MUJOCO_INCLUDES := -isystem $(MUJOCO_PREFIX_ABS)/include
MUJOCO_LDFLAGS  := -L$(MUJOCO_PREFIX_ABS)/lib -Wl,-rpath,$(MUJOCO_PREFIX_ABS)/lib
MUJOCO_LIBS     := -lmujoco
ifeq ($(UNAME_S),Darwin)
  ifneq ($(wildcard $(MUJOCO_PREFIX_ABS)/mujoco.framework),)
    MUJOCO_INCLUDES := -F$(MUJOCO_PREFIX_ABS) -isystem $(MUJOCO_PREFIX_ABS)/include -isystem $(MUJOCO_PREFIX_ABS)/mujoco.framework/Headers
    MUJOCO_LDFLAGS  := -F$(MUJOCO_PREFIX_ABS) -Wl,-rpath,$(MUJOCO_PREFIX_ABS)
    MUJOCO_LIBS     := -framework mujoco
  else ifneq ($(wildcard /Library/Frameworks/mujoco.framework/Headers/mujoco.h),)
    MUJOCO_INCLUDES := -F/Library/Frameworks -isystem /Library/Frameworks/mujoco.framework/Headers
    MUJOCO_LDFLAGS  := -F/Library/Frameworks -Wl,-rpath,/Library/Frameworks
    MUJOCO_LIBS     := -framework mujoco
    HAS_SYS_MUJOCO_FW := 1
  endif
endif

RAYLIB_PREFIX   ?= $(if $(wildcard .opt/raylib/include/raylib.h),.opt/raylib,$(SYS_PREFIX_ABS))
RAYLIB_PREFIX_ABS := $(abspath $(RAYLIB_PREFIX))
RAYLIB_INCLUDES := -isystem $(RAYLIB_PREFIX_ABS)/include
RAYLIB_LDFLAGS  := -L$(RAYLIB_PREFIX_ABS)/lib -Wl,-rpath,$(RAYLIB_PREFIX_ABS)/lib
RAYLIB_LIBS     := -lraylib $(RAYLIB_EXTRA_LIBS)

FAISS_PREFIX    ?= $(if $(wildcard .opt/faiss/include/faiss/Index.h),.opt/faiss,$(SYS_PREFIX_ABS))
FAISS_PREFIX_ABS := $(abspath $(FAISS_PREFIX))
FAISS_INCLUDES  := -isystem $(FAISS_PREFIX_ABS)/include
FAISS_LDFLAGS   := -L$(FAISS_PREFIX_ABS)/lib -Wl,-rpath,$(FAISS_PREFIX_ABS)/lib
FAISS_LIBS      := -lfaiss $(FAISS_OMP_LIBS)

OPENCSG_PREFIX    ?= $(if $(wildcard .opt/opencsg/include/opencsg.h),.opt/opencsg,$(SYS_PREFIX_ABS))
OPENCSG_PREFIX_ABS := $(abspath $(OPENCSG_PREFIX))
OPENCSG_INCLUDES  := -isystem $(OPENCSG_PREFIX_ABS)/include
OPENCSG_LDFLAGS   := -L$(OPENCSG_PREFIX_ABS)/lib -Wl,-rpath,$(OPENCSG_PREFIX_ABS)/lib
OPENCSG_LIBS      := -lopencsg $(OPENCSG_GL_LIB)

CGAL_PREFIX       ?= $(if $(wildcard .opt/cgal/include/CGAL/version.h),.opt/cgal,$(if $(wildcard $(SYS_PREFIX_ABS)/include/CGAL/version.h),$(SYS_PREFIX_ABS),/usr))
CGAL_PREFIX_ABS   := $(abspath $(CGAL_PREFIX))
CGAL_INCLUDES     := -isystem $(CGAL_PREFIX_ABS)/include -isystem $(CGAL_PREFIX_ABS)/include/eigen3
CGAL_LDFLAGS      := -L$(CGAL_PREFIX_ABS)/lib -Wl,-rpath,$(CGAL_PREFIX_ABS)/lib
CGAL_LIBS         := -lgmp -lmpfr

CORE_SRCS := src/gc.cpp src/value.cpp src/reader.cpp src/vm.cpp src/eval.cpp src/builtins.cpp src/ffi.cpp src/torch_hooks.cpp src/remote.cpp src/debug.cpp src/trace.cpp src/main.cpp
TORCH_SRCS := src/tensor.cpp

CORE_OBJS := $(patsubst src/%.cpp,build/%.o,$(CORE_SRCS))
TORCH_OBJS := $(patsubst src/%.cpp,build/%.o,$(TORCH_SRCS))

TARGET := litorch
TORCH_SO := build/liblitorch_torch.so
EXT_SO := build/libcpp_ext_sample.so
DATA_SO := build/liblitorch_data.so
OS_SO   := build/liblitorch_os.so
GUI_SO := build/liblitorch_qt.so
GL3D_SO := build/liblitorch_gl3d.so
OV_SO  := build/liblitorch_ov.so
MUJOCO_SO := build/liblitorch_mujoco.so
RAYLIB_SO := build/liblitorch_raylib.so
FAISS_SO  := build/liblitorch_faiss.so
OPENCSG_SO := build/liblitorch_opencsg.so
CGAL_SO   := build/liblitorch_cgal.so

HAS_MUJOCO := $(or $(wildcard $(MUJOCO_PREFIX_ABS)/include/mujoco/mujoco.h),$(wildcard $(MUJOCO_PREFIX_ABS)/mujoco.framework/Headers/mujoco.h),$(HAS_SYS_MUJOCO_FW))
HAS_RAYLIB := $(wildcard $(RAYLIB_PREFIX_ABS)/include/raylib.h)
HAS_FAISS  := $(wildcard $(FAISS_PREFIX_ABS)/include/faiss/Index.h)
HAS_OPENCSG := $(and $(HAS_QT_GL),$(wildcard $(OPENCSG_PREFIX_ABS)/include/opencsg.h))
HAS_CGAL   := $(wildcard $(CGAL_PREFIX_ABS)/include/CGAL/version.h)
OPTIONAL_SOS := $(if $(HAS_QT_GUI),$(GUI_SO),) $(if $(HAS_MUSIC),$(MUSIC_SO),) $(if $(HAS_QT_GL),$(GL3D_SO),) $(if $(HAS_MUJOCO),$(MUJOCO_SO),) $(if $(HAS_RAYLIB),$(RAYLIB_SO),) $(if $(HAS_FAISS),$(FAISS_SO),) $(if $(HAS_OPENCSG),$(OPENCSG_SO),) $(if $(HAS_CGAL),$(CGAL_SO),) $(if $(HAS_VIDEO),$(VIDEO_SO),)

.PHONY: all core torch test test-core test-ci test-translate ext data os gui gl3d music mujoco raylib faiss opencsg cgal video openvino clean

all: $(TARGET) $(TORCH_SO) $(EXT_SO) $(DATA_SO) $(OS_SO) $(OPTIONAL_SOS)

core: $(TARGET)
torch: $(TORCH_SO)

build:
	mkdir -p build

HEADERS := src/platform.hpp src/gc.hpp src/value.hpp src/reader.hpp src/vm.hpp src/eval.hpp src/builtins.hpp src/ffi.hpp src/torch_hooks.hpp src/tensor.hpp src/remote.hpp src/debug.hpp src/trace.hpp

$(CORE_OBJS): build/%.o: src/%.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Isrc -Iinclude $(EXTRA_CORE_INC) $(SYS_CORE_INC_FLAG) -c $< -o $@

$(TORCH_OBJS): build/%.o: src/%.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

$(TARGET): $(CORE_OBJS)
	$(CXX) $(CORE_OBJS) $(CORE_LDFLAGS) $(CORE_LIBS) -o $@

$(TORCH_SO): $(TORCH_OBJS) | build
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) $(TORCH_OBJS) $(TORCH_LDFLAGS) $(TORCH_LIBS) -o $@

$(EXT_SO): examples/core/cpp_ext_sample.cpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) $(INCLUDES) $< -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(XPU_RPATH) $(TORCH_LIBS) -o $@

$(DATA_SO): src/dataloader_ext.cpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) $(INCLUDES) $< -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(XPU_RPATH) $(TORCH_LIBS) -pthread -o $@

$(OS_SO): src/os_ext.cpp include/litorch_ffi_core.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) -Isrc -Iinclude $< -pthread -o $@

$(GUI_SO): src/gui_qt.cpp src/qt_handle.hpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) $(INCLUDES) $(QT_INCLUDES) $< -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(XPU_RPATH) $(SYS_LIB_FLAGS) $(TORCH_LIBS) $(QT_LIBS) -o $@

$(GL3D_SO): src/gl3d_qt.cpp src/qt_handle.hpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) $(INCLUDES) $(QT_GL_INCLUDES) $< $(SYS_LIB_FLAGS) $(QT_GL_LIBS) -o $@

ifeq ($(UNAME_S),Darwin)
$(MUSIC_SO): src/music_macos.cpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) $(INCLUDES) $< -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(TORCH_LIBS) -framework AudioToolbox -framework CoreAudio -framework CoreMIDI -framework CoreFoundation -pthread -o $@

$(VIDEO_SO): src/video_ext.cpp src/video_macos.mm include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(VIDEO_FLAGS) $(SHARED_FLAGS) $(INCLUDES) $(VIDEO_INCLUDES) -ObjC++ -fobjc-arc src/video_macos.mm -x c++ src/video_ext.cpp -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(SYS_LIB_FLAGS) $(VIDEO_LDFLAGS) $(TORCH_LIBS) $(VIDEO_LIBS) -o $@
else
$(MUSIC_SO): src/music_linux.cpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) $(INCLUDES) $< -lasound -pthread -o $@

$(VIDEO_SO): src/video_ext.cpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(VIDEO_FLAGS) $(SHARED_FLAGS) $(INCLUDES) $(VIDEO_INCLUDES) $< -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(XPU_RPATH) $(SYS_LIB_FLAGS) $(VIDEO_LDFLAGS) $(TORCH_LIBS) $(VIDEO_LIBS) -o $@
endif

$(OV_SO): src/openvino_ext.cpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) $(INCLUDES) $(OV_INCLUDES) $< -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(XPU_RPATH) $(OV_LDFLAGS) $(TORCH_LIBS) $(OV_LIBS) -o $@

$(MUJOCO_SO): src/mujoco_ext.cpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) $(INCLUDES) $(MUJOCO_INCLUDES) $< -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(XPU_RPATH) $(MUJOCO_LDFLAGS) $(TORCH_LIBS) $(MUJOCO_LIBS) -o $@

$(RAYLIB_SO): src/raylib_ext.cpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) $(INCLUDES) $(RAYLIB_INCLUDES) $< -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(XPU_RPATH) $(RAYLIB_LDFLAGS) $(TORCH_LIBS) $(RAYLIB_LIBS) -o $@

$(FAISS_SO): src/faiss_ext.cpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(FAISS_OMP_FLAGS) $(SHARED_FLAGS) $(INCLUDES) $(FAISS_INCLUDES) $< -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(XPU_RPATH) $(FAISS_LDFLAGS) $(TORCH_LIBS) $(FAISS_LIBS) -o $@

$(OPENCSG_SO): src/opencsg_ext.cpp src/qt_handle.hpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) $(INCLUDES) $(QT_GL_INCLUDES) $(OPENCSG_INCLUDES) $< -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(XPU_RPATH) $(SYS_LIB_FLAGS) $(OPENCSG_LDFLAGS) $(TORCH_LIBS) $(QT_GL_LIBS) $(OPENCSG_LIBS) -o $@

$(CGAL_SO): src/cgal_ext.cpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(subst -O3,-O2,$(CXXFLAGS)) $(SHARED_FLAGS) $(INCLUDES) $(CGAL_INCLUDES) $< -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(XPU_RPATH) $(CGAL_LDFLAGS) $(TORCH_LIBS) $(CGAL_LIBS) -o $@

ext: $(EXT_SO)
data: $(DATA_SO)
os: $(OS_SO)
gui: $(GUI_SO)
gl3d: $(GL3D_SO)
music: $(MUSIC_SO)
mujoco: $(MUJOCO_SO)
raylib: $(RAYLIB_SO)
faiss: $(FAISS_SO)
opencsg: $(OPENCSG_SO)
cgal: $(CGAL_SO)
video: $(VIDEO_SO)
openvino: $(OV_SO)

# Core Scheme/VM/GC/OOP/Package tests (no LibTorch required)
test-core: $(TARGET) $(OS_SO)
	./$(TARGET) tests/test_scheme.scm
	./$(TARGET) tests/test_match.scm
	./$(TARGET) tests/test_oop.scm
	./$(TARGET) tests/test_pkg.scm
	./$(TARGET) tests/test_help.scm
	./$(TARGET) tests/test_gc.scm
	./$(TARGET) tests/test_break.scm
	./$(TARGET) tests/test_trace.scm
	./$(TARGET) tests/test_dwim.scm
	./$(TARGET) tests/test_pretty.scm
	./$(TARGET) tests/test_remote.scm
	./$(TARGET) tests/test_os.scm

# Portable CPU CI suite (Core + LibTorch + nnlib + Native Compiler + DL/Math packages)
test-ci: $(TARGET) $(TORCH_SO) $(EXT_SO) $(DATA_SO) $(OS_SO) test-core
	./$(TARGET) tests/test_ffi.scm
	./$(TARGET) tests/test_tensor.scm
	./$(TARGET) tests/test_infix.scm
	./$(TARGET) tests/test_nnlib.scm
	./$(TARGET) tests/test_native.scm
	./$(TARGET) tests/test_sym.scm
	./$(TARGET) tests/test_dl_opt.scm
	./$(TARGET) tests/test_ad_compile.scm
	./$(TARGET) tests/test_systems.scm
	./$(TARGET) tests/test_data.scm
	./$(TARGET) tests/test_translate.scm
	./$(TARGET) tests/test_optim.scm
	./$(TARGET) tests/test_ebm.scm
	./$(TARGET) tests/test_jepa.scm
	./$(TARGET) tests/test_diffusion.scm
	./$(TARGET) tests/test_fixedpoint.scm

test: all
	./$(TARGET) tests/test_scheme.scm
	./$(TARGET) tests/test_match.scm
	./$(TARGET) tests/test_oop.scm
	./$(TARGET) tests/test_pkg.scm
	./$(TARGET) tests/test_help.scm
	./$(TARGET) tests/test_gc.scm
	./$(TARGET) tests/test_ffi.scm
	./$(TARGET) tests/test_tensor.scm
	./$(TARGET) tests/test_infix.scm
	./$(TARGET) tests/test_nnlib.scm
	./$(TARGET) tests/test_llm.scm
	./$(TARGET) tests/test_optim.scm
	./$(TARGET) tests/test_nummath.scm
	./$(TARGET) tests/test_pde.scm
	./$(TARGET) tests/test_symreg.scm
	./$(TARGET) tests/test_nevergrad.scm
	./$(TARGET) tests/test_graph.scm
	./$(TARGET) tests/test_sat.scm
	./$(TARGET) tests/test_combopt.scm
	./$(TARGET) tests/test_rl.scm
	./$(TARGET) tests/test_gofai.scm
	./$(TARGET) tests/test_ebm.scm
	./$(TARGET) tests/test_jepa.scm
	./$(TARGET) tests/test_diffusion.scm
	./$(TARGET) tests/test_fixedpoint.scm
	./$(TARGET) tests/test_memory.scm
	./$(TARGET) tests/test_hub.scm
	./$(TARGET) tests/test_translate.scm
	./$(TARGET) tests/test_native.scm
	./$(TARGET) tests/test_break.scm
	./$(TARGET) tests/test_trace.scm
	./$(TARGET) tests/test_dwim.scm
	./$(TARGET) tests/test_pretty.scm
	./$(TARGET) tests/test_remote.scm
	./$(TARGET) tests/test_os.scm
	./$(TARGET) tests/test_systems.scm
	@if [ -f $(DATA_SO) ]; then ./$(TARGET) tests/test_data.scm; fi
	./$(TARGET) tests/test_sym.scm
	./$(TARGET) tests/test_dl_opt.scm
	./$(TARGET) tests/test_ad_compile.scm
	./$(TARGET) tests/test_control.scm
	./$(TARGET) tests/test_prob.scm
	@if [ -f .opt/z3/z3/lib/libz3.so ] || [ -f .opt/z3/z3/lib/libz3.dylib ]; then ./$(TARGET) tests/test_z3.scm && ./$(TARGET) tests/test_shape_verify.scm; fi
	@if [ -f $(GUI_SO) ]; then QT_QPA_PLATFORM=offscreen ./$(TARGET) tests/test_gui.scm; fi
	@if [ -f $(GUI_SO) ]; then QT_QPA_PLATFORM=offscreen ./$(TARGET) tests/test_plot.scm; fi
	@if [ -f $(GUI_SO) ]; then QT_QPA_PLATFORM=offscreen ./$(TARGET) tests/test_remote_session.scm; fi
	@if [ -f $(GUI_SO) ]; then QT_QPA_PLATFORM=offscreen ./$(TARGET) tests/test_ide.scm; fi
	@if [ -f $(GL3D_SO) ]; then QT_QPA_PLATFORM=offscreen ./$(TARGET) tests/test_gl3d.scm; fi
	@if [ -f $(GUI_SO) ]; then QT_QPA_PLATFORM=offscreen ./$(TARGET) tests/test_image.scm; fi
	./$(TARGET) tests/test_audio.scm
	./$(TARGET) tests/test_modular.scm
	./$(TARGET) tests/test_vcs3_modules.scm
	./$(TARGET) tests/test_minimoog_modules.scm
	./$(TARGET) tests/test_physical_instruments.scm
	@if [ -f $(GUI_SO) ]; then QT_QPA_PLATFORM=offscreen ./$(TARGET) tests/test_eurorack_gui.scm; fi
	@if [ -f $(MUSIC_SO) ]; then ./$(TARGET) tests/test_music.scm; fi
	@if [ -f $(MUSIC_SO) ]; then ./$(TARGET) tests/test_analog_synth.scm; fi
	./$(TARGET) tests/test_midi_tracker.scm
	./$(TARGET) tests/test_neural_synth.scm
	./$(TARGET) tests/test_jazz_composer.scm
	@if [ -d data/jazz_chords ]; then ./$(TARGET) tests/test_jazz_chords.scm; fi
	@if [ -f $(MUJOCO_SO) ]; then QT_QPA_PLATFORM=offscreen ./$(TARGET) tests/test_mujoco.scm; fi
	@if [ -f $(RAYLIB_SO) ]; then ./$(TARGET) tests/test_raylib.scm; fi
	@if [ -f $(FAISS_SO) ]; then ./$(TARGET) tests/test_faiss.scm; fi
	@if [ -f $(OPENCSG_SO) ]; then QT_QPA_PLATFORM=offscreen ./$(TARGET) tests/test_opencsg.scm; fi
	@if [ -f $(CGAL_SO) ]; then ./$(TARGET) tests/test_cgal.scm; fi
	@if [ -f $(VIDEO_SO) ]; then ./$(TARGET) tests/test_video.scm; fi
	@if [ -f build/lean_tactic_server ]; then ./$(TARGET) tests/test_lean.scm; fi
	@if [ -d "$$HOME/Data/imagenet-1k/data" ]; then ./$(TARGET) tests/test_imagenet.scm; fi
	@if [ -f $(OV_SO) ]; then ./$(TARGET) tests/test_openvino.scm; fi

test-translate: $(TARGET)
	./$(TARGET) tests/test_translate.scm
	python3 scripts/test_translate_roundtrip.py

clean:
	rm -rf build $(TARGET)
