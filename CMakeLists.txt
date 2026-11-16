cmake_minimum_required(VERSION 3.20)
project(cu_nest LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(CUNEST_ENABLE_CUDA "Enable CUDA backend when nvcc is available" ON)
option(CUNEST_BUILD_GUI "Build SDL2 interactive desktop app" ON)

include(CheckLanguage)
set(CUNEST_HAS_CUDA OFF)
if(CUNEST_ENABLE_CUDA)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 20)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set(CUNEST_HAS_CUDA ON)
    endif()
endif()

set(CORE_SOURCES
    src/bitboard.cpp
    src/svg_io.cpp
    src/cpu_solver.cpp
)

if(CUNEST_HAS_CUDA)
    list(APPEND CORE_SOURCES src/cuda_solver.cu)
endif()

add_library(cunest_core STATIC ${CORE_SOURCES})
target_include_directories(cunest_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(MSVC)
    target_compile_options(cunest_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/O2 /W4>)
else()
    target_compile_options(cunest_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>)
endif()

if(CUNEST_HAS_CUDA)
    target_compile_definitions(cunest_core PUBLIC CUNEST_HAS_CUDA=1)
    set_target_properties(cunest_core PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES "75;80;86;89"
    )
    target_compile_options(cunest_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)
endif()

find_package(Threads REQUIRED)
target_link_libraries(cunest_core PUBLIC Threads::Threads)

add_executable(cunest_bench src/bench.cpp)
target_link_libraries(cunest_bench PRIVATE cunest_core)

add_executable(cunest_test tests/test_bitboard.cpp)
target_link_libraries(cunest_test PRIVATE cunest_core)

if(CUNEST_BUILD_GUI)
    find_package(SDL2 QUIET)
    if(SDL2_FOUND)
        add_executable(cunest_app src/app.cpp)
        target_link_libraries(cunest_app PRIVATE cunest_core SDL2::SDL2)
    else()
        find_path(SDL2_INC_DIR SDL.h PATH_SUFFIXES SDL2 HINTS /opt/homebrew/include /usr/local/include)
        find_library(SDL2_LIB SDL2 HINTS /opt/homebrew/lib /usr/local/lib)
        if(SDL2_INC_DIR AND SDL2_LIB)
            add_executable(cunest_app src/app.cpp)
            target_include_directories(cunest_app PRIVATE ${SDL2_INC_DIR})
            target_link_libraries(cunest_app PRIVATE cunest_core ${SDL2_LIB})
        else()
            message(WARNING "SDL2 not found; skipping cunest_app GUI target")
        endif()
    endif()
endif()
