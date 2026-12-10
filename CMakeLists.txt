cmake_minimum_required(VERSION 3.18)
project(litorch LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Torch REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBFFI REQUIRED libffi)

add_executable(litorch
    src/gc.cpp
    src/value.cpp
    src/reader.cpp
    src/vm.cpp
    src/eval.cpp
    src/builtins.cpp
    src/ffi.cpp
    src/tensor.cpp
    src/remote.cpp
    src/debug.cpp
    src/main.cpp
)

target_include_directories(litorch PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${LIBFFI_INCLUDE_DIRS}
)

target_compile_options(litorch PRIVATE -Wall -Wextra -Wno-unused-parameter)
target_link_options(litorch PRIVATE -rdynamic)
target_link_libraries(litorch PRIVATE "${TORCH_LIBRARIES}" ${LIBFFI_LIBRARIES} readline dl pthread)

add_library(cpp_ext_sample SHARED examples/cpp_ext_sample.cpp)
target_include_directories(cpp_ext_sample PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(cpp_ext_sample PRIVATE "${TORCH_LIBRARIES}")
