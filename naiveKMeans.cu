#include <memory>
#include <pplinterface.h>
#include <vector>
#include <cstdio>
#include <cfloat>
#include <cuda_runtime.h>
#include <memory>
#include <vector>

#include "naiveKmeans.cuh"
#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d\n%s: %s\n", \
                __FILE__, __LINE__, #call, cudaGetErrorString(err)); \
        status = 1; \
        goto cleanup; \
    } \
} while (0)

__global__ void calculateDistances(int N, int d, int k,double* points, double* accumulators, double* cents, int* clusters, int* counts, int * flag) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double min_dist = DBL_MAX;
    int cent = 0;

    for (int j =0; j < k; j++) {
        double sum = 0;
        for (int l = 0; l < d; l++) {
            sum += (points[l * N + i] - cents[l * k + j]) * (points[l * N + i] - cents[l * k + j]);
        }
        if (sum < min_dist) {
            min_dist = sum;
            cent = j;
        }
    }
    if (clusters[i] != cent) {
        clusters[i] = cent;
        atomicAdd(flag, 1);
    }
    for (int j = 0; j < d; j++) {
        atomicAdd(&accumulators[k * j + cent], points[N * j + i]);
    }
    atomicAdd(&counts[cent], 1);


}

__global__ void updateCentroids(int d, int k,const double* accumulators,double* cents,const int* counts
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d * k) return;
    int cent = i % k;
    if (counts[cent] > 0) {
        cents[i] = accumulators[i] / counts[cent];
    }
}

int naiveKMeans( int N, int d, int k, std::unique_ptr<double[]>& data, std::vector<double>& centroids, std::vector<int>& clusters) {

    int device_count = 0;
    int device = 0;
    double* points = nullptr;
    double* cents = nullptr;
    double* accumulators = nullptr;
    int* assigns = nullptr;
    int *flag = nullptr;
    int* counts = nullptr;
    constexpr int THREADS = 256;
    int block_count = (N + THREADS - 1) / THREADS;
    int centroid_blocks = (k * d + THREADS - 1) / THREADS;
    int i = 0;
    int nflag = 1;
    cudaDeviceProp prop{};
    int status = 0;
    cudaEvent_t timing_events[3] = {};
    float initialization_ms = 0.0f;
    float kernel_ms[2] = {};
    double kernel_totals_ms[2] = {};

     CUDA_CHECK(cudaGetDeviceCount(&device_count));

    if (device_count == 0) {
        fprintf(stderr, "No CUDA devices available\n");
        return 1;
    }


     CUDA_CHECK(cudaSetDevice(device));
     CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
     for (cudaEvent_t& event : timing_events) {
         CUDA_CHECK(cudaEventCreate(&event));
     }
     CUDA_CHECK(cudaEventRecord(timing_events[0]));
     // Execute the start marker before host-blocking allocations and copies.
     CUDA_CHECK(cudaEventSynchronize(timing_events[0]));
     CUDA_CHECK(cudaMalloc(&points, N * d * sizeof(double)));
     CUDA_CHECK(cudaMemcpy(points, data.get(), sizeof(double) * N * d,cudaMemcpyHostToDevice ));
     CUDA_CHECK(cudaMalloc(&cents, d * k * sizeof(double)));
     CUDA_CHECK(cudaMemcpy(cents, centroids.data(), sizeof(double) * d * k,cudaMemcpyHostToDevice ));
     CUDA_CHECK(cudaMalloc(&accumulators, d * k * sizeof(double)));
     CUDA_CHECK(cudaMemset(accumulators, 0,sizeof(double) * k * d ));
     CUDA_CHECK(cudaMalloc(&assigns, N * sizeof(int)));
     CUDA_CHECK(cudaMemset(assigns, -1,sizeof(int) * N ));
     CUDA_CHECK(cudaMalloc(&flag, sizeof(int)));
     CUDA_CHECK(cudaMalloc(&counts, k * sizeof(int)));
     CUDA_CHECK(cudaEventRecord(timing_events[1]));
     CUDA_CHECK(cudaEventSynchronize(timing_events[1]));
     CUDA_CHECK(cudaEventElapsedTime(&initialization_ms, timing_events[0], timing_events[1]));
     printf("GPU1 memory initialization: %.6f ms\n", initialization_ms);

    while (i < 100 && nflag != 0) {
        CUDA_CHECK(cudaMemset(flag, 0, sizeof(int)));
        CUDA_CHECK(cudaMemset(counts, 0, k * sizeof(int)));
        CUDA_CHECK(cudaMemset(accumulators, 0, k * d * sizeof(double)));

        CUDA_CHECK(cudaEventRecord(timing_events[0]));
        calculateDistances<<<block_count, 256>>>(N,d,k,points,accumulators,cents, assigns,counts, flag);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(timing_events[1]));
        updateCentroids<<<centroid_blocks, THREADS>>>(d, k, accumulators, cents, counts);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(timing_events[2]));

        CUDA_CHECK(cudaMemcpy(&nflag,flag,sizeof(int),cudaMemcpyDeviceToHost));
        // The blocking D2H copy above completes all preceding event records.
        CUDA_CHECK(cudaEventElapsedTime(&kernel_ms[0], timing_events[0], timing_events[1]));
        CUDA_CHECK(cudaEventElapsedTime(&kernel_ms[1], timing_events[1], timing_events[2]));
        kernel_totals_ms[0] += kernel_ms[0];
        kernel_totals_ms[1] += kernel_ms[1];
        printf("Iteration %d: changed = %d\n", i, nflag);
        printf("  Kernel calculateDistances: %.6f ms\n", kernel_ms[0]);
        printf("  Kernel updateCentroids: %.6f ms\n", kernel_ms[1]);
        i++;
    }
    CUDA_CHECK(cudaMemcpy(clusters.data(),assigns,N * sizeof(int), cudaMemcpyDeviceToHost ));
    CUDA_CHECK(cudaMemcpy(centroids.data(), cents, k * d * sizeof(double), cudaMemcpyDeviceToHost));
    printf("GPU1 kernel totals:\n");
    printf("  Total calculateDistances: %.6f ms\n", kernel_totals_ms[0]);
    printf("  Total updateCentroids: %.6f ms\n", kernel_totals_ms[1]);

    cleanup:
    void* allocations[] = {

        points,
        cents,
        accumulators,
        flag,
        assigns,
        counts,
    };
    for (void* ptr : allocations) {
        if (ptr != nullptr) {
            cudaError_t err = cudaFree(ptr);
            if (err != cudaSuccess) {
                fprintf(stderr, "cudaFree failed: %s\n",cudaGetErrorString(err));
                status = 1;
            }
        }
    }
    for (cudaEvent_t event : timing_events) {
        if (event != nullptr) {
            cudaError_t err = cudaEventDestroy(event);
            if (err != cudaSuccess) {
                fprintf(stderr, "cudaEventDestroy failed: %s\n", cudaGetErrorString(err));
                status = 1;
            }
        }
    }
    return status;
}
