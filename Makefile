UNAME_S := $(shell uname -s)

VENV_BIN := $(if $(wildcard .venv/bin/python3),$(abspath .venv/bin),)
ifneq ($(VENV_BIN),)
  export PATH := $(VENV_BIN):$(PATH)
endif
PYTHON ?= $(if $(VENV_BIN),$(VENV_BIN)/python3,python3)

ifeq ($(UNAME_S),Darwin)
  CXX ?= clang++
  BREW_PREFIX := $(shell brew --prefix 2>/dev/null || echo /opt/homebrew)
  SYS_PREFIX ?= $(BREW_PREFIX)
  OPT_LIBTORCH  := $(if $(wildcard .opt/libtorch/include/torch/torch.h),.opt/libtorch,)
  PY_TORCH_PREFIX := $(or $(shell $(PYTHON) -c "import torch, os; print(os.path.dirname(torch.__file__))" 2>/dev/null),$(shell python3 -c "import torch, os; print(os.path.dirname(torch.__file__))" 2>/dev/null))
  TORCH_PREFIX ?= $(if $(OPT_LIBTORCH),$(OPT_LIBTORCH),$(if $(PY_TORCH_PREFIX),$(PY_TORCH_PREFIX),$(SYS_PREFIX)))
  USE_XPU := 0
else
  CXX ?= g++
  SYS_PREFIX ?= /usr
  PY_TORCH_PREFIX := $(or $(shell $(PYTHON) -c "import torch, os; print(os.path.dirname(torch.__file__))" 2>/dev/null),$(shell python3 -c "import torch, os; print(os.path.dirname(torch.__file__))" 2>/dev/null))
  PY_TORCH_ABI := $(or $(shell $(PYTHON) -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))" 2>/dev/null),$(shell python3 -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))" 2>/dev/null))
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
    TORCH_PREFIX ?= $(if $(OPT_XPU_TORCH),$(OPT_XPU_TORCH),$(if $(OPT_LIBTORCH),$(OPT_LIBTORCH),$(if $(PY_TORCH_PREFIX),$(PY_TORCH_PREFIX),$(SYS_PREFIX))))
  else
    TORCH_PREFIX ?= $(if $(OPT_LIBTORCH),$(OPT_LIBTORCH),$(if $(PY_TORCH_PREFIX),$(PY_TORCH_PREFIX),$(SYS_PREFIX)))
  endif
  CXX11_ABI ?= $(if $(PY_TORCH_ABI),$(PY_TORCH_ABI),1)
endif

NATIVE_ARCH ?= 0
SANITIZE    ?= 0
TORCH_PREFIX_ABS := $(abspath $(TORCH_PREFIX))
SYS_PREFIX_ABS   := $(abspath $(SYS_PREFIX))
TORCH_NEEDS_CXX20 := $(shell (grep -qE -- '-std=c\+\+20|/std:c\+\+20|cxx_std_20' "$(TORCH_PREFIX_ABS)/share/cmake/Torch/TorchConfig.cmake" 2>/dev/null || grep -qE -- '202002L|C\+\+20 or later' "$(TORCH_PREFIX_ABS)/include/torch/csrc/api/include/torch/all.h" 2>/dev/null) && echo 1)
CXX_STD ?= $(if $(TORCH_NEEDS_CXX20),c++20,c++17)

ifeq ($(SANITIZE),1)
  SAN_FLAGS := -fsanitize=address,undefined -fno-omit-frame-pointer -g
else
  SAN_FLAGS :=
endif

ifeq ($(UNAME_S),Darwin)
  READLINE_PREFIX := $(shell brew --prefix readline 2>/dev/null || echo $(BREW_PREFIX)/opt/readline)
  LIBFFI_PREFIX   := $(shell brew --prefix libffi 2>/dev/null || echo $(BREW_PREFIX)/opt/libffi)
  QT_PREFIX       := $(shell brew --prefix qt@6 2>/dev/null || brew --prefix qt 2>/dev/null || echo $(BREW_PREFIX)/opt/qt@6)

  CXXFLAGS := -std=$(CXX_STD) $(if $(filter 1,$(SANITIZE)),-O1,-O3) $(SAN_FLAGS) -Wall -Wextra -Wno-unused-parameter -DLITORCH_TORCH_PREFIX=\"$(TORCH_PREFIX_ABS)\" -fPIC
  ifeq ($(NATIVE_ARCH),1)
    CXXFLAGS += -mcpu=native
  endif

  SHARED_FLAGS := -shared -undefined dynamic_lookup $(SAN_FLAGS)
  EXTRA_CORE_INC := -isystem $(READLINE_PREFIX)/include -isystem $(LIBFFI_PREFIX)/include
  SYS_INC_FLAG := -isystem $(SYS_PREFIX_ABS)/include
  SYS_CORE_INC_FLAG := -I$(SYS_PREFIX_ABS)/include
  SYS_LIB_FLAGS := -L$(SYS_PREFIX_ABS)/lib -Wl,-rpath,$(SYS_PREFIX_ABS)/lib
  INCLUDES := -Isrc -Iinclude -isystem $(TORCH_PREFIX_ABS)/include -isystem $(TORCH_PREFIX_ABS)/include/torch/csrc/api/include $(EXTRA_CORE_INC) $(SYS_INC_FLAG)
  CORE_LDFLAGS := $(SAN_FLAGS) -Wl,-export_dynamic \
                  -L$(READLINE_PREFIX)/lib -Wl,-rpath,$(READLINE_PREFIX)/lib \
                  -L$(LIBFFI_PREFIX)/lib -Wl,-rpath,$(LIBFFI_PREFIX)/lib \
                  $(SYS_LIB_FLAGS)
  TORCH_LDFLAGS := $(SAN_FLAGS) -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib \
                   $(SYS_LIB_FLAGS)
  XPU_RPATH :=
  CUDA_RPATH :=
  TORCH_LIBS := -ltorch -ltorch_cpu -lc10
  CORE_LIBS  := -lffi -lreadline -ldl -pthread

  QT_INCLUDES := -F$(QT_PREFIX)/lib -isystem $(QT_PREFIX)/include \
                 -isystem $(QT_PREFIX)/lib/QtCore.framework/Headers \
                 -isystem $(QT_PREFIX)/lib/QtGui.framework/Headers \
                 -isystem $(QT_PREFIX)/lib/QtWidgets.framework/Headers
  QT_LIBS     := -F$(QT_PREFIX)/lib -Wl,-rpath,$(QT_PREFIX)/lib -framework QtWidgets -framework QtGui -framework QtCore
  HAS_QT_GUI  := $(wildcard $(QT_PREFIX)/lib/QtWidgets.framework/Headers/QWidget)

  VIDEO_SO   := build/liblitorch_video_macos.so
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

  TRITON_FLAGS      := -DLITORCH_WITH_MPS=1
  TRITON_EXTRA_LIBS := -framework Metal -framework Foundation
  HAS_TRITON_GPU    := 1
else
  OPENVINO_PREFIX ?= $(if $(wildcard .opt/openvino/include/openvino/openvino.hpp),.opt/openvino,$(if $(wildcard .opt/openvino/runtime/include/openvino/openvino.hpp),.opt/openvino/runtime,$(if $(wildcard $(TORCH_PREFIX_ABS)/include/openvino/openvino.hpp),$(TORCH_PREFIX_ABS),/opt/intel/openvino/runtime)))

  CXXFLAGS := -std=$(CXX_STD) $(if $(filter 1,$(SANITIZE)),-O1,-O3) $(SAN_FLAGS) -Wall -Wextra -Wno-unused-parameter -D_GLIBCXX_USE_CXX11_ABI=$(CXX11_ABI) -DLITORCH_TORCH_PREFIX=\"$(TORCH_PREFIX_ABS)\" -fPIC
  ifeq ($(NATIVE_ARCH),1)
    CXXFLAGS += -march=native
  endif

  # Always bind to $(CXX)'s own libstdc++.so.6 via DT_RPATH (--disable-new-dtags) so a custom
  # SYS_PREFIX/lib or LD_LIBRARY_PATH cannot shadow the system compiler's libstdc++.
  CXX_STDLIB_SO    := $(shell $(CXX) -print-file-name=libstdc++.so 2>/dev/null)
  CXX_STDLIB_RT_SO := $(shell $(CXX) -print-file-name=libstdc++.so.6 2>/dev/null)
  CXX_STDLIB_DIR   := $(if $(wildcard $(CXX_STDLIB_SO)),$(patsubst %/,%,$(dir $(CXX_STDLIB_SO))),)
  CXX_STDLIB_RT    := $(if $(wildcard $(CXX_STDLIB_RT_SO)),$(patsubst %/,%,$(dir $(realpath $(CXX_STDLIB_RT_SO)))),)
  CXX_STDLIB_FLAGS := -Wl,--disable-new-dtags
  ifneq ($(CXX_STDLIB_DIR),)
    CXX_STDLIB_FLAGS += -L$(CXX_STDLIB_DIR)
  endif
  ifneq ($(CXX_STDLIB_RT),)
    CXX_STDLIB_FLAGS += -L$(CXX_STDLIB_RT) -Wl,-rpath,$(CXX_STDLIB_RT)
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

  # Extra CUDA headers & runtime library dirs (pip nvidia-*-cu* wheels + system CUDA toolkit)
  CUDA_PIP_INC := $(wildcard $(TORCH_PREFIX_ABS)/../nvidia/cuda_runtime/include)
  CUDA_SYS_INC := $(firstword $(wildcard $(if $(CUDA_HOME),$(CUDA_HOME)/include,) /usr/local/cuda/include))
  CUDA_INC_DIRS := $(foreach d,$(CUDA_PIP_INC) $(filter-out $(CUDA_PIP_INC),$(CUDA_SYS_INC)),$(abspath $(d)))
  HAS_CUDA_HDR := $(firstword $(wildcard $(foreach d,$(CUDA_INC_DIRS),$(d)/cuda_runtime_api.h)))
  CUDA_PIP_LIBDIRS := $(foreach d,$(wildcard $(TORCH_PREFIX_ABS)/../nvidia/*/lib),$(abspath $(d)))
  CUDA_SYS_LIBDIR := $(firstword $(wildcard $(if $(CUDA_HOME),$(CUDA_HOME)/lib64,) /usr/local/cuda/lib64))
  CUDA_EXTRA_LIBDIRS := $(CUDA_PIP_LIBDIRS) $(if $(CUDA_SYS_LIBDIR),$(filter-out $(CUDA_PIP_LIBDIRS),$(abspath $(CUDA_SYS_LIBDIR))),)
  ifeq ($(ENABLE_CUDA),1)
    CUDA_INC_FLAG := $(foreach d,$(CUDA_INC_DIRS),-isystem $(d))
    CUDA_RPATH    := $(foreach d,$(CUDA_EXTRA_LIBDIRS),-L$(d) -Wl,-rpath,$(d) -Wl,-rpath-link,$(d))
  else
    CUDA_INC_FLAG :=
    CUDA_RPATH    :=
  endif

  SHARED_FLAGS := -shared $(SAN_FLAGS)
  EXTRA_CORE_INC :=
  INCLUDES := -Isrc -Iinclude -isystem $(TORCH_PREFIX_ABS)/include -isystem $(TORCH_PREFIX_ABS)/include/torch/csrc/api/include $(CUDA_INC_FLAG) $(SYS_INC_FLAG)
  CORE_LDFLAGS  := $(SAN_FLAGS) -rdynamic $(CXX_STDLIB_FLAGS) $(SYS_LIB_FLAGS)
  TORCH_LDFLAGS := $(SAN_FLAGS) $(CXX_STDLIB_FLAGS) -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(XPU_RPATH) $(CUDA_RPATH) $(SYS_LIB_FLAGS)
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
  HAS_QT_GUI  := $(wildcard $(QT6_INC_DIR)/QtWidgets/QWidget)

  VIDEO_SO   := build/liblitorch_video.so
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

  SYCL_INC_DIR      := $(firstword $(wildcard $(XPU_EXTRA_LIBDIR)/../include /opt/intel/oneapi/compiler/latest/include))
  TRITON_INCLUDES   := $(if $(and $(ENABLE_XPU),$(SYCL_INC_DIR)),-isystem $(SYCL_INC_DIR) -isystem $(SYCL_INC_DIR)/sycl,)
  TRITON_EXTRA_LIBS := $(if $(ENABLE_XPU),-lsycl,)
  HAS_TRITON_GPU    := $(or $(and $(ENABLE_XPU),$(SYCL_INC_DIR)),$(and $(ENABLE_CUDA),$(HAS_CUDA_HDR)))
endif

OV_LIBDIR   := $(abspath $(if $(wildcard $(OPENVINO_PREFIX)/lib/libopenvino.so),$(OPENVINO_PREFIX)/lib,$(OPENVINO_PREFIX)/lib/intel64))
OV_INCLUDES := -isystem $(OPENVINO_PREFIX)/include
OV_LDFLAGS  := -L$(OV_LIBDIR) -Wl,-rpath,$(OV_LIBDIR)
OV_LIBS     := -lopenvino

CORE_SRCS := src/gc.cpp src/value.cpp src/reader.cpp src/vm.cpp src/eval.cpp src/builtins.cpp src/ffi.cpp src/torch_hooks.cpp src/remote.cpp src/debug.cpp src/trace.cpp src/main.cpp
TORCH_SRCS := src/tensor.cpp

CORE_OBJS := $(patsubst src/%.cpp,build/%.o,$(CORE_SRCS))
TORCH_OBJS := $(patsubst src/%.cpp,build/%.o,$(TORCH_SRCS))

TARGET := litorch
TORCH_SO := build/liblitorch_torch.so
EXT_SO := build/libcpp_ext_sample.so
DATA_SO := build/liblitorch_data.so
OS_SO   := build/liblitorch_os.so
GUI_SO    := build/liblitorch_qt.so
OV_SO     := build/liblitorch_ov.so
TRITON_SO := build/liblitorch_triton.so
PJRT_SO   := build/liblitorch_pjrt.so

OPTIONAL_SOS := $(if $(HAS_QT_GUI),$(GUI_SO),) $(if $(HAS_VIDEO),$(VIDEO_SO),) $(if $(HAS_TRITON_GPU),$(TRITON_SO),)

.PHONY: all core torch test test-core test-ci test-san test-translate ext data os gui video openvino triton pjrt clean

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

$(TARGET): $(CORE_OBJS) Makefile
	$(CXX) $(CORE_OBJS) $(CORE_LDFLAGS) $(CORE_LIBS) -o $@

$(TORCH_SO): $(TORCH_OBJS) Makefile | build
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) $(TORCH_OBJS) $(TORCH_LDFLAGS) $(TORCH_LIBS) -o $@

$(EXT_SO): examples/core/cpp_ext_sample.cpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) $(INCLUDES) $< -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(XPU_RPATH) $(CUDA_RPATH) $(TORCH_LIBS) -o $@

$(DATA_SO): src/dataloader_ext.cpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) $(INCLUDES) $< -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(XPU_RPATH) $(CUDA_RPATH) $(TORCH_LIBS) -pthread -o $@

$(OS_SO): src/os_ext.cpp include/litorch_ffi_core.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) -Isrc -Iinclude $< -pthread -o $@

$(GUI_SO): src/gui_qt.cpp src/qt_handle.hpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) $(INCLUDES) $(QT_INCLUDES) $< $(CXX_STDLIB_FLAGS) -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(XPU_RPATH) $(CUDA_RPATH) $(SYS_LIB_FLAGS) $(TORCH_LIBS) $(QT_LIBS) -o $@

ifeq ($(UNAME_S),Darwin)
$(VIDEO_SO): src/video_ext.cpp src/video_macos.mm include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(VIDEO_FLAGS) $(SHARED_FLAGS) $(INCLUDES) $(VIDEO_INCLUDES) -ObjC++ -fobjc-arc src/video_macos.mm -x c++ src/video_ext.cpp -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(SYS_LIB_FLAGS) $(VIDEO_LDFLAGS) $(TORCH_LIBS) $(VIDEO_LIBS) -o $@
else
$(VIDEO_SO): src/video_ext.cpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(VIDEO_FLAGS) $(SHARED_FLAGS) $(INCLUDES) $(VIDEO_INCLUDES) $< $(CXX_STDLIB_FLAGS) -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(XPU_RPATH) $(CUDA_RPATH) $(SYS_LIB_FLAGS) $(VIDEO_LDFLAGS) $(TORCH_LIBS) $(VIDEO_LIBS) -o $@
endif

$(OV_SO): src/openvino_ext.cpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) $(INCLUDES) $(OV_INCLUDES) $< -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(XPU_RPATH) $(CUDA_RPATH) $(OV_LDFLAGS) $(TORCH_LIBS) $(OV_LIBS) -o $@

ifeq ($(UNAME_S),Darwin)
$(TRITON_SO): src/triton_ext.cpp src/triton_mps.mm include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(TRITON_FLAGS) $(SHARED_FLAGS) $(INCLUDES) -ObjC++ -fobjc-arc src/triton_mps.mm -x c++ src/triton_ext.cpp $(TORCH_LDFLAGS) $(TORCH_LIBS) $(TRITON_EXTRA_LIBS) -ldl -o $@
else
$(TRITON_SO): src/triton_ext.cpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) $(INCLUDES) $(TRITON_INCLUDES) $< $(TORCH_LDFLAGS) $(TORCH_LIBS) $(TRITON_EXTRA_LIBS) -ldl -o $@
endif

$(PJRT_SO): src/pjrt_ext.cpp include/third_party/pjrt_c_api.h include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) $(INCLUDES) $< $(TORCH_LDFLAGS) $(TORCH_LIBS) -ldl -o $@

ext: $(EXT_SO)
data: $(DATA_SO)
os: $(OS_SO)
gui: $(GUI_SO)
video: $(VIDEO_SO)
openvino: $(OV_SO)
triton: $(TRITON_SO)
pjrt: $(PJRT_SO)

# Core Scheme/VM/GC/OOP/Package tests
test-core: $(TARGET) $(TORCH_SO) $(OS_SO)
	./$(TARGET) tests/test_scheme.scm
	./$(TARGET) tests/test_hardening.scm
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

# Portable CPU CI suite (Core + LibTorch + nnlib + Native Compiler + Core DL/Symbolic packages)
test-ci: $(TARGET) $(TORCH_SO) $(EXT_SO) $(DATA_SO) $(OS_SO) test-core
	./$(TARGET) tests/test_ffi.scm
	./$(TARGET) tests/test_tensor.scm
	./$(TARGET) tests/test_infix.scm
	./$(TARGET) tests/test_nnlib.scm
	./$(TARGET) tests/test_native.scm
	./$(TARGET) tests/test_sym.scm
	./$(TARGET) tests/test_dl_opt.scm
	./$(TARGET) tests/test_ad_compile.scm
	./$(TARGET) tests/test_gpu_codegen.scm
	./$(TARGET) tests/test_systems.scm
	./$(TARGET) tests/test_data.scm
	./$(TARGET) tests/test_translate.scm
	./$(TARGET) tests/test_ebm.scm
	./$(TARGET) tests/test_jepa.scm
	./$(TARGET) tests/test_diffusion.scm
	./$(TARGET) tests/test_fixedpoint.scm

test-san:
	ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 $(MAKE) USE_XPU=0 USE_CUDA=0 SANITIZE=1 test-core
	ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./$(TARGET) tests/test_ffi.scm
	ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./$(TARGET) tests/test_tensor.scm

test: all test-ci
	./$(TARGET) tests/test_memory.scm
	./$(TARGET) tests/test_hub.scm
	./$(TARGET) tests/test_audio.scm
	./$(TARGET) tests/test_autotune.scm
	@if [ -f .opt/z3/z3/lib/libz3.so ] || [ -f .opt/z3/z3/lib/libz3.dylib ]; then ./$(TARGET) tests/test_z3.scm && ./$(TARGET) tests/test_shape_verify.scm; fi
	@if [ -f $(GUI_SO) ]; then QT_QPA_PLATFORM=offscreen ./$(TARGET) tests/test_gui.scm; fi
	@if [ -f $(GUI_SO) ]; then QT_QPA_PLATFORM=offscreen ./$(TARGET) tests/test_plot.scm; fi
	@if [ -f $(GUI_SO) ]; then QT_QPA_PLATFORM=offscreen ./$(TARGET) tests/test_remote_session.scm; fi
	@if [ -f $(GUI_SO) ]; then QT_QPA_PLATFORM=offscreen ./$(TARGET) tests/test_ide.scm; fi
	@if [ -f $(GUI_SO) ]; then QT_QPA_PLATFORM=offscreen ./$(TARGET) tests/test_image.scm; fi
	@if [ -f $(VIDEO_SO) ]; then ./$(TARGET) tests/test_video.scm; fi
	@if [ -d "$$HOME/Data/imagenet-1k/data" ]; then ./$(TARGET) tests/test_imagenet.scm; fi
	@if [ -f $(OV_SO) ]; then ./$(TARGET) tests/test_openvino.scm; fi
	@if [ -f $(TRITON_SO) ]; then ./$(TARGET) tests/test_triton.scm; fi
	@if [ -f $(PJRT_SO) ]; then ./$(TARGET) tests/test_xla.scm; fi

test-translate: $(TARGET)
	./$(TARGET) tests/test_translate.scm
	$(PYTHON) scripts/test_translate_roundtrip.py

clean:
	rm -rf build $(TARGET)
