CXX := g++
SYS_PREFIX ?= /home/yann/miniconda3/envs/book

# Switchable hardware acceleration options:
#   USE_XPU=auto (default): link libtorch_xpu.so automatically if present in TORCH_PREFIX/lib
#   USE_XPU=0             : force CPU-only build (for regular CPUs)
#   USE_XPU=1             : enable Intel Arc GPU (XPU) support (auto-uses .opt/torch-xpu if present)
#   NATIVE_ARCH=1         : add -march=native to core binary (default 0 for portable builds)
USE_XPU ?= auto
NATIVE_ARCH ?= 0

OPT_XPU_TORCH := $(firstword $(wildcard .opt/torch-xpu/lib/python*/site-packages/torch))
ifeq ($(USE_XPU),1)
  TORCH_PREFIX ?= $(if $(OPT_XPU_TORCH),$(OPT_XPU_TORCH),$(SYS_PREFIX))
else
  TORCH_PREFIX ?= $(SYS_PREFIX)
endif
TORCH_PREFIX_ABS := $(abspath $(TORCH_PREFIX))
SYS_PREFIX_ABS   := $(abspath $(SYS_PREFIX))

OPENVINO_PREFIX ?= $(if $(wildcard .opt/openvino/include/openvino/openvino.hpp),.opt/openvino,$(if $(wildcard $(TORCH_PREFIX_ABS)/include/openvino/openvino.hpp),$(TORCH_PREFIX_ABS),/opt/intel/openvino/runtime))

CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Wno-unused-parameter -D_GLIBCXX_USE_CXX11_ABI=1 -DLITORCH_TORCH_PREFIX=\"$(TORCH_PREFIX_ABS)\" -fPIC
ifeq ($(NATIVE_ARCH),1)
  CXXFLAGS += -march=native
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

INCLUDES := -Isrc -Iinclude -isystem $(TORCH_PREFIX_ABS)/include -isystem $(TORCH_PREFIX_ABS)/include/torch/csrc/api/include -isystem $(SYS_PREFIX_ABS)/include
LDFLAGS  := -rdynamic -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(XPU_RPATH) -L$(SYS_PREFIX_ABS)/lib -Wl,-rpath,$(SYS_PREFIX_ABS)/lib
TORCH_LIBS := -ltorch -ltorch_cpu -lc10
ifeq ($(ENABLE_XPU),1)
  TORCH_LIBS += -Wl,--no-as-needed -ltorch_xpu -lc10_xpu -Wl,--as-needed
  CXXFLAGS += -DLITORCH_WITH_XPU=1
endif
LIBS     := $(TORCH_LIBS) -lffi -lreadline -ldl -pthread

QT_INCLUDES := -isystem $(SYS_PREFIX_ABS)/include/qt6 \
               -isystem $(SYS_PREFIX_ABS)/include/qt6/QtCore \
               -isystem $(SYS_PREFIX_ABS)/include/qt6/QtGui \
               -isystem $(SYS_PREFIX_ABS)/include/qt6/QtWidgets
QT_LIBS     := -lQt6Widgets -lQt6Gui -lQt6Core

OV_LIBDIR   := $(abspath $(if $(wildcard $(OPENVINO_PREFIX)/lib/libopenvino.so),$(OPENVINO_PREFIX)/lib,$(OPENVINO_PREFIX)/lib/intel64))
OV_INCLUDES := -isystem $(OPENVINO_PREFIX)/include
OV_LDFLAGS  := -L$(OV_LIBDIR) -Wl,-rpath,$(OV_LIBDIR)
OV_LIBS     := -lopenvino

CORE_SRCS := src/gc.cpp src/value.cpp src/reader.cpp src/vm.cpp src/eval.cpp src/builtins.cpp src/ffi.cpp src/debug.cpp src/main.cpp
TORCH_SRCS := src/tensor.cpp src/remote.cpp

CORE_OBJS := $(patsubst src/%.cpp,build/%.o,$(CORE_SRCS))
TORCH_OBJS := $(patsubst src/%.cpp,build/%.o,$(TORCH_SRCS))

TARGET := litorch
EXT_SO := build/libcpp_ext_sample.so
GUI_SO := build/liblitorch_qt.so
OV_SO  := build/liblitorch_ov.so

.PHONY: all test ext gui openvino clean

all: $(TARGET) $(EXT_SO) $(GUI_SO)

build:
	mkdir -p build

HEADERS := src/gc.hpp src/value.hpp src/reader.hpp src/vm.hpp src/eval.hpp src/builtins.hpp src/ffi.hpp src/tensor.hpp src/remote.hpp src/debug.hpp

$(CORE_OBJS): build/%.o: src/%.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Isrc -Iinclude -I$(SYS_PREFIX_ABS)/include -c $< -o $@

$(TORCH_OBJS): build/%.o: src/%.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

$(TARGET): $(CORE_OBJS) $(TORCH_OBJS)
	$(CXX) $(CORE_OBJS) $(TORCH_OBJS) $(LDFLAGS) $(LIBS) -o $@

$(EXT_SO): examples/cpp_ext_sample.cpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -shared $(INCLUDES) $< -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(XPU_RPATH) $(TORCH_LIBS) -o $@

$(GUI_SO): src/gui_qt.cpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -shared $(INCLUDES) $(QT_INCLUDES) $< -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(XPU_RPATH) -L$(SYS_PREFIX_ABS)/lib -Wl,-rpath,$(SYS_PREFIX_ABS)/lib $(TORCH_LIBS) $(QT_LIBS) -o $@

$(OV_SO): src/openvino_ext.cpp include/litorch_ffi.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -shared $(INCLUDES) $(OV_INCLUDES) $< -L$(TORCH_PREFIX_ABS)/lib -Wl,-rpath,$(TORCH_PREFIX_ABS)/lib $(XPU_RPATH) $(OV_LDFLAGS) $(TORCH_LIBS) $(OV_LIBS) -o $@

ext: $(EXT_SO)
gui: $(GUI_SO)
openvino: $(OV_SO)

test: all
	./$(TARGET) tests/test_scheme.scm
	./$(TARGET) tests/test_oop.scm
	./$(TARGET) tests/test_help.scm
	./$(TARGET) tests/test_gc.scm
	./$(TARGET) tests/test_ffi.scm
	./$(TARGET) tests/test_tensor.scm
	./$(TARGET) tests/test_nnlib.scm
	./$(TARGET) tests/test_ebm.scm
	./$(TARGET) tests/test_native.scm
	./$(TARGET) tests/test_break.scm
	./$(TARGET) tests/test_dwim.scm
	./$(TARGET) tests/test_pretty.scm
	./$(TARGET) tests/test_remote.scm
	QT_QPA_PLATFORM=offscreen ./$(TARGET) tests/test_gui.scm
	@if [ -f $(OV_SO) ]; then ./$(TARGET) tests/test_openvino.scm; fi

clean:
	rm -rf build $(TARGET)
