cmake_minimum_required(VERSION 3.18)
project(litorch LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Torch REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBFFI REQUIRED libffi)

if(APPLE)
    execute_process(COMMAND brew --prefix readline
                    OUTPUT_VARIABLE HOMEBREW_READLINE_PREFIX
                    OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET)
    if(HOMEBREW_READLINE_PREFIX)
        set(READLINE_INCLUDE_DIRS "${HOMEBREW_READLINE_PREFIX}/include")
        set(READLINE_LINK_DIRS    "${HOMEBREW_READLINE_PREFIX}/lib")
    endif()
endif()

add_executable(litorch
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
    src/main.cpp
)

target_include_directories(litorch PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${LIBFFI_INCLUDE_DIRS}
    ${READLINE_INCLUDE_DIRS}
)

target_link_directories(litorch PRIVATE
    ${LIBFFI_LIBRARY_DIRS}
    ${READLINE_LINK_DIRS}
)

target_compile_options(litorch PRIVATE -Wall -Wextra -Wno-unused-parameter)
if(APPLE)
    target_link_options(litorch PRIVATE -Wl,-export_dynamic)
else()
    target_link_options(litorch PRIVATE -rdynamic)
endif()
target_link_libraries(litorch PRIVATE ${LIBFFI_LIBRARIES} readline dl pthread)

add_library(litorch_torch SHARED src/tensor.cpp)
target_include_directories(litorch_torch PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(litorch_torch PRIVATE -Wall -Wextra -Wno-unused-parameter)
if(APPLE)
    target_link_options(litorch_torch PRIVATE -undefined dynamic_lookup)
endif()
target_link_libraries(litorch_torch PRIVATE "${TORCH_LIBRARIES}")

add_library(cpp_ext_sample SHARED examples/core/cpp_ext_sample.cpp)
target_include_directories(cpp_ext_sample PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
if(APPLE)
    target_link_options(cpp_ext_sample PRIVATE -undefined dynamic_lookup)
endif()
target_link_libraries(cpp_ext_sample PRIVATE "${TORCH_LIBRARIES}")

add_library(litorch_os SHARED src/os_ext.cpp)
target_include_directories(litorch_os PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(litorch_os PRIVATE -Wall -Wextra -Wno-unused-parameter)
if(APPLE)
    target_link_options(litorch_os PRIVATE -undefined dynamic_lookup)
endif()
target_link_libraries(litorch_os PRIVATE pthread)
