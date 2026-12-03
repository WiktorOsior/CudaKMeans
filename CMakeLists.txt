cmake_minimum_required(VERSION 4.4)
project(KMeans LANGUAGES CXX CUDA)
set(CMAKE_CUDA_ARCHITECTURES native)
set(CMAKE_CUDA_STANDARD 20)
option(KMEANS_ENABLE_GUI "Show gui" ON)

add_executable(KMeans main.cu
        file_handling.h
        file_handling.cpp
        naiveKMeans.cu
        naiveKmeans.cuh
        cpuKMeans.h
        cpuKMeans.cpp
        optimalKMeans.cu
        optimalKMeans.cuh)

set_target_properties(KMeans PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON)

if(KMEANS_ENABLE_GUI)
    find_package(OpenGL REQUIRED)
    target_sources(KMeans PRIVATE viewer.cu viewer.h)
    target_compile_definitions(KMeans PRIVATE KMEANS_ENABLE_GUI=1)
    target_link_libraries(KMeans PRIVATE OpenGL::GL user32 gdi32)
endif()
