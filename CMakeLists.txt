cmake_minimum_required(VERSION 4.4)
project(KMeans LANGUAGES CXX CUDA)
set(CMAKE_CUDA_ARCHITECTURES native)
set(CMAKE_CUDA_STANDARD 20)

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
