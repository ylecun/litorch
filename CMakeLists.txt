cmake_minimum_required(VERSION 3.20)
project(litorch LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Export all symbols from litorch_core.dll and litorch_torch.dll on Windows MSVC
# so downstream plugins and `define-native` DLLs can link cleanly via import libraries.
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)

# Put executables and DLLs in the same output directory so Windows finds litorch_core.dll
# and plugin DLLs automatically without needing PATH hacks.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

# ---------------- Platform & Compiler Flags ----------------

option(LITORCH_SANITIZE "Enable AddressSanitizer + UndefinedBehaviorSanitizer" OFF)

if(MSVC)
    add_compile_options(/EHsc /bigobj /utf-8 /W3 /wd4244 /wd4267 /wd4996 /wd4251 /wd4275)
    add_compile_definitions(
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
        WIN32_LEAN_AND_MEAN
    )
else()
    if(LITORCH_SANITIZE)
        add_compile_options(-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wno-unused-parameter -fPIC)
        add_link_options(-fsanitize=address,undefined)
    else()
        add_compile_options(-O3 -Wall -Wextra -Wno-unused-parameter -fPIC)
    endif()
    if(UNIX AND NOT APPLE)
        add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=1)
    endif()
endif()

# ---------------- Locate LibTorch ----------------

set(TORCH_PREFIX "" CACHE PATH "Path to LibTorch or Python site-packages/torch directory")
if(NOT TORCH_PREFIX AND DEFINED ENV{TORCH_PREFIX})
    set(TORCH_PREFIX "$ENV{TORCH_PREFIX}")
endif()

if(NOT TORCH_PREFIX)
    if(NOT Python3_EXECUTABLE)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python3")
            set(Python3_EXECUTABLE "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python3")
        elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.venv/Scripts/python.exe")
            set(Python3_EXECUTABLE "${CMAKE_CURRENT_SOURCE_DIR}/.venv/Scripts/python.exe")
        endif()
    endif()
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_FOUND)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -c "import torch, os; print(os.path.dirname(torch.__file__))"
            OUTPUT_VARIABLE _PY_TORCH_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(_PY_TORCH_DIR AND EXISTS "${_PY_TORCH_DIR}/include")
            set(TORCH_PREFIX "${_PY_TORCH_DIR}")
        endif()
    endif()
endif()

if(TORCH_PREFIX)
    file(TO_CMAKE_PATH "${TORCH_PREFIX}" TORCH_PREFIX_NORM)
    list(PREPEND CMAKE_PREFIX_PATH "${TORCH_PREFIX_NORM}")
    list(PREPEND CMAKE_PREFIX_PATH "${TORCH_PREFIX_NORM}/share/cmake/Torch")
endif()

set(LITORCH_HAS_TORCH OFF)
set(LITORCH_TORCH_INCLUDE_DIRS "")
set(LITORCH_TORCH_LIBS "")
set(LITORCH_TORCH_LIB_DIR "")

if(WIN32 AND TORCH_PREFIX_NORM AND EXISTS "${TORCH_PREFIX_NORM}/lib/torch_cpu.lib")
    # Python LibTorch wheels on Windows ship import libraries in lib/ and headers
    # under torch/csrc/api/include. Their TorchConfig also calls
    # enable_language(CUDA), which requires a full CUDA Visual Studio toolset
    # even though LiTorch has no .cu sources. Link the wheel directly instead.
    set(LITORCH_HAS_TORCH ON)
    set(LITORCH_TORCH_INCLUDE_DIRS
        "${TORCH_PREFIX_NORM}/include"
        "${TORCH_PREFIX_NORM}/include/torch/csrc/api/include"
    )
    set(LITORCH_TORCH_LIB_DIR "${TORCH_PREFIX_NORM}/lib")
    find_library(_LT_TORCH     NAMES torch     PATHS "${LITORCH_TORCH_LIB_DIR}" NO_DEFAULT_PATH)
    find_library(_LT_TORCH_CPU NAMES torch_cpu PATHS "${LITORCH_TORCH_LIB_DIR}" NO_DEFAULT_PATH)
    find_library(_LT_C10       NAMES c10       PATHS "${LITORCH_TORCH_LIB_DIR}" NO_DEFAULT_PATH)
    if(_LT_TORCH AND _LT_TORCH_CPU AND _LT_C10)
        set(LITORCH_TORCH_LIBS "${_LT_TORCH};${_LT_TORCH_CPU};${_LT_C10}")
        find_library(_LT_TORCH_CUDA NAMES torch_cuda PATHS "${LITORCH_TORCH_LIB_DIR}" NO_DEFAULT_PATH)
        find_library(_LT_C10_CUDA   NAMES c10_cuda   PATHS "${LITORCH_TORCH_LIB_DIR}" NO_DEFAULT_PATH)
        if(_LT_TORCH_CUDA AND _LT_C10_CUDA)
            list(APPEND LITORCH_TORCH_LIBS "${_LT_TORCH_CUDA}" "${_LT_C10_CUDA}")
            message(STATUS "LiTorch: Windows PyTorch wheel includes CUDA libraries")
        endif()
    else()
        set(LITORCH_HAS_TORCH OFF)
    endif()
elseif(TORCH_PREFIX AND EXISTS "${TORCH_PREFIX_NORM}/include/torch/torch.h")
    set(LITORCH_HAS_TORCH ON)
    set(LITORCH_TORCH_INCLUDE_DIRS
        "${TORCH_PREFIX_NORM}/include"
        "${TORCH_PREFIX_NORM}/include/torch/csrc/api/include"
    )
    set(LITORCH_TORCH_LIB_DIR "${TORCH_PREFIX_NORM}/lib")
    find_library(_LT_TORCH     NAMES torch     PATHS "${LITORCH_TORCH_LIB_DIR}" NO_DEFAULT_PATH)
    find_library(_LT_TORCH_CPU NAMES torch_cpu PATHS "${LITORCH_TORCH_LIB_DIR}" NO_DEFAULT_PATH)
    find_library(_LT_C10       NAMES c10       PATHS "${LITORCH_TORCH_LIB_DIR}" NO_DEFAULT_PATH)
    if(_LT_TORCH AND _LT_TORCH_CPU AND _LT_C10)
        list(APPEND LITORCH_TORCH_LIBS "${_LT_TORCH}" "${_LT_TORCH_CPU}" "${_LT_C10}")
    else()
        find_package(Torch CONFIG QUIET)
        if(Torch_FOUND)
            set(LITORCH_TORCH_LIBS "${TORCH_LIBRARIES}")
            set(LITORCH_TORCH_INCLUDE_DIRS "${TORCH_INCLUDE_DIRS}")
        else()
            set(LITORCH_HAS_TORCH OFF)
        endif()
    endif()
else()
    find_package(Torch CONFIG QUIET)
    if(Torch_FOUND)
        set(LITORCH_HAS_TORCH ON)
        set(LITORCH_TORCH_LIBS "${TORCH_LIBRARIES}")
        set(LITORCH_TORCH_INCLUDE_DIRS "${TORCH_INCLUDE_DIRS}")
        if(NOT TORCH_PREFIX AND Torch_DIR)
            get_filename_component(TORCH_PREFIX_NORM "${Torch_DIR}/../../.." ABSOLUTE)
            set(LITORCH_TORCH_LIB_DIR "${TORCH_PREFIX_NORM}/lib")
        endif()
    endif()
endif()

if(LITORCH_HAS_TORCH)
    message(STATUS "LiTorch: Found LibTorch at ${TORCH_PREFIX_NORM}")
    set(_TORCH_NEEDS_CXX20 FALSE)
    if(EXISTS "${TORCH_PREFIX_NORM}/share/cmake/Torch/TorchConfig.cmake")
        file(READ "${TORCH_PREFIX_NORM}/share/cmake/Torch/TorchConfig.cmake" _TORCH_CFG_CONTENT)
        if(_TORCH_CFG_CONTENT MATCHES "std=c\\+\\+20|/std:c\\+\\+20|cxx_std_20")
            set(_TORCH_NEEDS_CXX20 TRUE)
        endif()
    endif()
    if(NOT _TORCH_NEEDS_CXX20 AND EXISTS "${TORCH_PREFIX_NORM}/include/torch/csrc/api/include/torch/all.h")
        file(READ "${TORCH_PREFIX_NORM}/include/torch/csrc/api/include/torch/all.h" _TORCH_ALL_H)
        if(_TORCH_ALL_H MATCHES "202002L|C\\+\\+20 or later")
            set(_TORCH_NEEDS_CXX20 TRUE)
        endif()
    endif()
    if(_TORCH_NEEDS_CXX20)
        set(CMAKE_CXX_STANDARD 20)
        message(STATUS "LiTorch: LibTorch requires C++20 — upgrading CMAKE_CXX_STANDARD to 20")
    endif()
else()
    message(WARNING "LiTorch: LibTorch not found — building core Scheme interpreter without litorch_torch. Pass -DTORCH_PREFIX=/path/to/libtorch or install PyTorch.")
endif()

# ---------------- Locate libffi & Readline ----------------

set(LIBFFI_TARGET "")
find_package(unofficial-libffi CONFIG QUIET)
if(TARGET unofficial::libffi::libffi)
    set(LIBFFI_TARGET unofficial::libffi::libffi)
else()
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(PKG_LIBFFI QUIET IMPORTED_TARGET libffi)
        if(TARGET PkgConfig::PKG_LIBFFI)
            set(LIBFFI_TARGET PkgConfig::PKG_LIBFFI)
        endif()
    endif()
    if(NOT LIBFFI_TARGET)
        find_path(LIBFFI_INCLUDE_DIR NAMES ffi.h PATH_SUFFIXES include)
        find_library(LIBFFI_LIBRARY NAMES ffi libffi)
        if(LIBFFI_INCLUDE_DIR AND LIBFFI_LIBRARY)
            add_library(litorch_libffi INTERFACE)
            target_include_directories(litorch_libffi INTERFACE "${LIBFFI_INCLUDE_DIR}")
            target_link_libraries(litorch_libffi INTERFACE "${LIBFFI_LIBRARY}")
            set(LIBFFI_TARGET litorch_libffi)
        else()
            message(FATAL_ERROR
                "libffi not found. On Windows install with: vcpkg install libffi:x64-windows "
                "(and pass -DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake). "
                "On Linux: sudo apt install libffi-dev. On macOS: brew install libffi.")
        endif()
    endif()
endif()

find_package(Threads REQUIRED)

set(LITORCH_READLINE_LIBS "")
set(LITORCH_READLINE_INC "")
if(NOT WIN32)
    find_path(READLINE_INCLUDE_DIR NAMES readline/readline.h)
    find_library(READLINE_LIBRARY NAMES readline)
    if(NOT READLINE_INCLUDE_DIR OR NOT READLINE_LIBRARY)
        message(FATAL_ERROR "GNU Readline not found (install libreadline-dev or brew install readline).")
    endif()
    set(LITORCH_READLINE_INC "${READLINE_INCLUDE_DIR}")
    set(LITORCH_READLINE_LIBS "${READLINE_LIBRARY}")
endif()

# ---------------- Core Shared Runtime (litorch_core) ----------------

set(CORE_LIB_SRCS
    src/gc.cpp
    src/value.cpp
    src/reader.cpp
    src/vm.cpp
    src/eval.cpp
    src/builtins.cpp
    src/ffi.cpp
    src/torch_hooks.cpp
    src/remote.cpp
    src/debug.cpp
    src/trace.cpp
)

add_library(litorch_core SHARED ${CORE_LIB_SRCS})
target_compile_definitions(litorch_core PRIVATE LITORCH_BUILDING_CORE)
if(TORCH_PREFIX_NORM)
    target_compile_definitions(litorch_core PUBLIC "LITORCH_TORCH_PREFIX=\"${TORCH_PREFIX_NORM}\"")
endif()
target_include_directories(litorch_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
if(LITORCH_READLINE_INC)
    target_include_directories(litorch_core PRIVATE "${LITORCH_READLINE_INC}")
endif()
target_link_libraries(litorch_core PUBLIC ${LIBFFI_TARGET} Threads::Threads)
if(WIN32)
    target_link_libraries(litorch_core PRIVATE ws2_32)
else()
    target_link_libraries(litorch_core PRIVATE ${LITORCH_READLINE_LIBS} ${CMAKE_DL_LIBS})
endif()

# ---------------- Main Executable (litorch / litorch.exe) ----------------

add_executable(litorch src/main.cpp)
target_link_libraries(litorch PRIVATE litorch_core)
if(UNIX AND NOT APPLE)
    target_link_options(litorch PRIVATE -rdynamic)
    set_target_properties(litorch PROPERTIES BUILD_RPATH "$ORIGIN")
elseif(APPLE)
    target_link_options(litorch PRIVATE -Wl,-export_dynamic)
    set_target_properties(litorch PROPERTIES BUILD_RPATH "@executable_path")
endif()

if(UNIX)
    add_library(litorch_os SHARED src/os_ext.cpp)
    target_link_libraries(litorch_os PRIVATE litorch_core)
endif()

# ---------------- PyTorch Backend Plugin (litorch_torch) ----------------

if(LITORCH_HAS_TORCH)
    add_library(litorch_torch SHARED src/tensor.cpp)
    target_compile_definitions(litorch_torch PRIVATE LITORCH_BUILDING_TORCH)
    target_include_directories(litorch_torch SYSTEM PUBLIC ${LITORCH_TORCH_INCLUDE_DIRS})
    target_link_libraries(litorch_torch PUBLIC litorch_core ${LITORCH_TORCH_LIBS})
    if(UNIX AND NOT APPLE AND LITORCH_TORCH_LIB_DIR)
        set_target_properties(litorch_torch PROPERTIES BUILD_RPATH "$ORIGIN:${LITORCH_TORCH_LIB_DIR}")
    elseif(APPLE AND LITORCH_TORCH_LIB_DIR)
        set_target_properties(litorch_torch PROPERTIES BUILD_RPATH "@loader_path:${LITORCH_TORCH_LIB_DIR}")
    endif()

    # Fast C++ DataLoader extension
    add_library(litorch_data SHARED src/dataloader_ext.cpp)
    target_link_libraries(litorch_data PRIVATE litorch_core litorch_torch)

    # Sample C++ FFI extension
    add_library(cpp_ext_sample SHARED examples/core/cpp_ext_sample.cpp)
    target_link_libraries(cpp_ext_sample PRIVATE litorch_core litorch_torch)

    # Optional Qt 6 GUI extension (`packages/gui`, `packages/plot`, `packages/ide`, `packages/remote_session`)
    find_package(Qt6 COMPONENTS Widgets QUIET)
    if(Qt6_FOUND)
        message(STATUS "LiTorch: Found Qt 6 — enabling litorch_qt")
        add_library(litorch_qt SHARED src/gui_qt.cpp)
        target_link_libraries(litorch_qt PRIVATE litorch_core litorch_torch Qt6::Widgets)
    endif()

    # Optional Windows FFmpeg Video extension (VideoReader / VideoWriter)
    if(WIN32)
        find_path(FFMPEG_INCLUDE_DIR NAMES libavformat/avformat.h)
        find_library(AVFORMAT_LIB NAMES avformat)
        find_library(AVCODEC_LIB  NAMES avcodec)
        find_library(AVUTIL_LIB   NAMES avutil)
        find_library(SWSCALE_LIB  NAMES swscale)
        if(FFMPEG_INCLUDE_DIR AND AVFORMAT_LIB AND AVCODEC_LIB AND AVUTIL_LIB AND SWSCALE_LIB)
            message(STATUS "LiTorch: Found FFmpeg — enabling litorch_video_win32")
            add_library(litorch_video_win32 SHARED src/video_ext.cpp)
            target_compile_definitions(litorch_video_win32 PRIVATE LITORCH_WITH_FFMPEG=1)
            target_include_directories(litorch_video_win32 SYSTEM PRIVATE "${FFMPEG_INCLUDE_DIR}")
            target_link_libraries(litorch_video_win32 PRIVATE
                litorch_core litorch_torch
                "${AVFORMAT_LIB}" "${AVCODEC_LIB}" "${AVUTIL_LIB}" "${SWSCALE_LIB}")
        endif()
    endif()

    # Optional: copy LibTorch DLLs next to litorch.exe on Windows so it runs out of the box
    option(LITORCH_COPY_TORCH_DLLS "Copy LibTorch DLLs next to litorch.exe on Windows" ON)
    if(WIN32 AND LITORCH_COPY_TORCH_DLLS AND LITORCH_TORCH_LIB_DIR)
        file(GLOB _TORCH_DLLS "${LITORCH_TORCH_LIB_DIR}/*.dll")
        if(_TORCH_DLLS)
            add_custom_command(TARGET litorch_torch POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_TORCH_DLLS} "$<TARGET_FILE_DIR:litorch_torch>"
                COMMENT "Copying LibTorch runtime DLLs to $<TARGET_FILE_DIR:litorch_torch>"
            )
        endif()
    endif()
endif()
