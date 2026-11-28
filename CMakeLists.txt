cmake_minimum_required(VERSION 3.20)
project(cu_nest LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(CUNEST_ENABLE_CUDA "Enable CUDA backend when nvcc is available" ON)
option(CUNEST_BUILD_GUI "Build SDL2 interactive desktop app" ON)
option(CUNEST_NATIVE "Tune CPU code for the build machine (AVX2 / NEON)" ON)

include(CheckLanguage)
include(CheckCXXCompilerFlag)

set(CUNEST_HAS_CUDA OFF)
if(CUNEST_ENABLE_CUDA)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89)
        endif()
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 20)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        find_package(CUDAToolkit REQUIRED)
        set(CUNEST_HAS_CUDA ON)
    endif()
endif()

set(CUNEST_WARNINGS)
if(MSVC)
    set(CUNEST_WARNINGS /W4 /permissive-)
else()
    set(CUNEST_WARNINGS -Wall -Wextra -Wpedantic -Wshadow)
endif()

set(CUNEST_CPU_TUNE)
if(CUNEST_NATIVE AND NOT MSVC)
    check_cxx_compiler_flag(-march=native CUNEST_HAS_MARCH_NATIVE)
    check_cxx_compiler_flag(-mcpu=native CUNEST_HAS_MCPU_NATIVE)
    if(CUNEST_HAS_MARCH_NATIVE)
        set(CUNEST_CPU_TUNE -march=native)
    elseif(CUNEST_HAS_MCPU_NATIVE)
        set(CUNEST_CPU_TUNE -mcpu=native)
    endif()
endif()

set(CORE_SOURCES
    src/bitboard.cpp
    src/geometry.cpp
    src/kits.cpp
    src/svg_io.cpp
    src/esicup_io.cpp
    src/engine_cpu.cpp
    src/solver.cpp
)

if(CUNEST_HAS_CUDA)
    list(APPEND CORE_SOURCES src/engine_cuda.cu)
endif()

add_library(cunest_core STATIC ${CORE_SOURCES})
target_include_directories(cunest_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(cunest_core SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/nanosvg)
target_compile_definitions(cunest_core PUBLIC CUNEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
target_compile_options(cunest_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${CUNEST_WARNINGS} ${CUNEST_CPU_TUNE}>
)

if(CUNEST_HAS_CUDA)
    target_compile_definitions(cunest_core PUBLIC CUNEST_HAS_CUDA=1)
    target_link_libraries(cunest_core PUBLIC CUDA::cudart)
    target_compile_options(cunest_core PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo -Xcompiler=-Wall>
    )
endif()

find_package(Threads REQUIRED)
target_link_libraries(cunest_core PUBLIC Threads::Threads)

function(cunest_tool name)
    add_executable(${name} ${ARGN})
    target_link_libraries(${name} PRIVATE cunest_core)
    target_compile_options(${name} PRIVATE ${CUNEST_WARNINGS} ${CUNEST_CPU_TUNE})
endfunction()

cunest_tool(cunest_bench src/bench.cpp)
cunest_tool(cunest_test tests/test_main.cpp)
target_compile_definitions(cunest_test PRIVATE CUNEST_TEST_ASSETS="${CMAKE_CURRENT_SOURCE_DIR}/tests/assets")

enable_testing()
add_test(NAME cunest_test COMMAND cunest_test WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

if(CUNEST_BUILD_GUI)
    find_package(SDL2 QUIET CONFIG)
    if(TARGET SDL2::SDL2)
        cunest_tool(cunest_app src/app.cpp)
        target_link_libraries(cunest_app PRIVATE SDL2::SDL2)
    else()
        find_path(SDL2_INC_DIR SDL.h PATH_SUFFIXES SDL2 HINTS /opt/homebrew/include /usr/local/include)
        find_library(SDL2_LIB SDL2 HINTS /opt/homebrew/lib /usr/local/lib)
        if(SDL2_INC_DIR AND SDL2_LIB)
            cunest_tool(cunest_app src/app.cpp)
            target_include_directories(cunest_app SYSTEM PRIVATE ${SDL2_INC_DIR})
            target_link_libraries(cunest_app PRIVATE ${SDL2_LIB})
        else()
            message(WARNING "SDL2 not found; skipping cunest_app GUI target")
        endif()
    endif()
endif()
