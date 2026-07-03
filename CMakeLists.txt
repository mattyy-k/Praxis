cmake_minimum_required(VERSION 3.16)
project(Praxis VERSION 0.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Compile flags (important for systems work)
add_compile_options(
    -Wall
    -Wextra
    -Wpedantic
    -Werror
)

# Debug vs Release
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

include_directories(include)

add_library(Praxis
    src/cache.cpp
)

target_include_directories(Praxis PUBLIC include)

# Benchmark executable
add_executable(bench bench/bench.cpp)
target_link_libraries(bench PRIVATE Praxis)

# Python extension (optional, enabled by scikit-build or -DBUILD_PYTHON=ON)
option(BUILD_PYTHON "Build PyBind11 Python extension" OFF)

if(BUILD_PYTHON)
    find_package(Python COMPONENTS Interpreter Development REQUIRED)
    find_package(pybind11 CONFIG REQUIRED)

    pybind11_add_module(_praxis python/bindings.cpp)
    target_link_libraries(_praxis PRIVATE Praxis)
    target_include_directories(_praxis PRIVATE include)

    install(TARGETS _praxis DESTINATION praxis)
endif()
