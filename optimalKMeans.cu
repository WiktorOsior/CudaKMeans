#include <memory>
#include <pplinterface.h>
#include <vector>
#include <cstdio>
#include <cfloat>
#include <cuda_runtime.h>
#include <memory>
#include <vector>

#include "optimalKmeans.cuh"

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d\n%s: %s\n", \
                __FILE__, __LINE__, #call, cudaGetErrorString(err)); \
        status = 1; \
        goto cleanup; \
    } \
} while (0)

__constant__ double const_centroids[20 * 20];
constexpr int THREADS = 256;

__global__ void calculateDistancesAndPartials(int N, int d, int k, int warps_per_block, double* points, int* assignments_points, double* partial_sums, int* partial_counts, int* changes_count) {

    extern __shared__ double shared_mem[];
    int warp_id = threadIdx.x / warpSize;
    double* loc_sums_whole = shared_mem;
    double* loc_sums = loc_sums_whole + warp_id * k * d;
    int* loc_counts_whole = reinterpret_cast<int*>(loc_sums_whole + k * d * warps_per_block);
    int* loc_counts = loc_counts_whole + warp_id * k;
    int* loc_changes_count = loc_counts_whole + warps_per_block * k;
    int local_changed = 0;

    //zerowanie shared mem
    for (int j = threadIdx.x; j < warps_per_block * k * d; j += blockDim.x)
        loc_sums_whole[j] = 0.0;

    for (int j = threadIdx.x; j < warps_per_block * k; j += blockDim.x)
        loc_counts_whole[j] = 0;

    __syncthreads();

    //petla liczaca przypisane i akumulatory
    int stride = gridDim.x * blockDim.x;
    for (int curr_point = blockIdx.x * blockDim.x + threadIdx.x; curr_point < N; curr_point += stride) {
        double min_dist = DBL_MAX;
        int cent = 0;

        for (int j =0; j < k; j++) {
            double sum = 0;
            for (int l = 0; l < d; l++) {
                sum += (points[l * N + curr_point] - const_centroids[l * k + j]) * (points[l * N + curr_point] - const_centroids[l * k + j]);
            }
            if (sum < min_dist) {
                min_dist = sum;
                cent = j;
            }
        }
        if (assignments_points[curr_point] != cent) {
            assignments_points[curr_point] = cent;
            local_changed ++;
        }
        for (int j = 0; j < d; j++) {
            atomicAdd(&loc_sums[k * j + cent], points[N * j + curr_point]);
        }
        atomicAdd(&loc_counts[cent], 1);
    }

    // liczymy liczbe zmian przypisan w calym bloku zaczynajac od sumy po warpach
    int inwarp_id = threadIdx.x % warpSize;

    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        local_changed += __shfl_down_sync(0xffffffff, local_changed, offset);
    }

    if (inwarp_id == 0) {
        loc_changes_count[warp_id] = local_changed;
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        int sum = 0;
        for (int l = 0; l < warps_per_block; l++) sum+= loc_changes_count[l];
        changes_count[blockIdx.x] = sum;
    }

    // redukcja shared mem dla sum wspolrzednych
    for ( int j = threadIdx.x; j < k * d; j += blockDim.x) {
        double sum = 0.0;
        for ( int l = 0; l < warps_per_block; l ++) {
            sum += loc_sums_whole[l * k * d + j];
        }
        partial_sums[j *  gridDim.x + blockIdx.x] = sum;

    }

    // redukcja shared mem dla ilosci watku w danym klustrze
    if ( threadIdx.x < k) {
        int sum = 0;
        for (int l = 0; l < warps_per_block; l ++) {
            sum += loc_counts_whole[k * l + threadIdx.x];
        }
        partial_counts[gridDim.x * threadIdx.x + blockIdx.x] = sum;
    }



}

__global__ void reducePartials(int d, int k, int block_count,int* count, double* partial_sums, int* partial_counts, int* changes_count,double* new_centroids_coords, int * points_per_cluster) {
    __shared__ int reduction[256];
    __shared__ double reduction_double[256];
    if (blockIdx.x < k * d) {
        // redukcja wspolrzednych centroidow

        int i = threadIdx.x;
        int coordinate_id = blockIdx.x;
        double sum = 0.0;
        for (int j = i; j < block_count; j += blockDim.x) {
            sum += partial_sums[coordinate_id * block_count + j];
        }
        reduction_double[i] = sum;
        __syncthreads();
        for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
            if (i < offset) {
                reduction_double[i] += reduction_double[i + offset];
            }
            __syncthreads();
        }
        if (i == 0) {
            new_centroids_coords[coordinate_id] = reduction_double[0];
        }
    }else if (blockIdx.x < k * d + k) {
        // redukcja iloscu punktow w klastrze

        int i = threadIdx.x;
        int cluster_id = blockIdx.x - (k * d);
        int sum = 0;
        for (int j = i; j < block_count; j += blockDim.x) {
            sum += partial_counts[block_count * cluster_id + j];
        }
        reduction[i] = sum;
        __syncthreads();
        for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
            if (i < offset) {
                reduction[i] += reduction[i + offset];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            points_per_cluster[cluster_id] = reduction[0];
        }
    }else {
        // redukcja ilosci zmian przypisan
        int i = threadIdx.x;
        int sum = 0;
        for (int j = i; j < block_count; j += blockDim.x) {
            sum += changes_count[j];
        }
        reduction[i] = sum;
        __syncthreads();
        for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
            if (i < offset) {
                reduction[i] += reduction[i + offset];
            }
            __syncthreads();
        }
        if (i == 0) {
            *count = reduction[0];
        }
    }

}

__global__ void updateCentroids(int d, int k, double* new_centroids_coords, int * points_per_cluster) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= d * k) return;
    if (points_per_cluster[ i % k] != 0){
        new_centroids_coords[i] /= points_per_cluster[i % k];
    }else {
        new_centroids_coords[i] = const_centroids[i];
    }
}

int optimalKMeans( int N, int d, int k, std::unique_ptr<double[]>& data, std::vector<double>& centroids, std::vector<int>& clusters) {

    int device_count = 0;
    int device = 0;
    int blocks_per_sm = 0;
    cudaDeviceProp prop{};
    int warps_per_block = 0;
    int shared_bytes = 0;
    int block_count = 0;
    int thread_count = 0;
    int points_per_thread = 0;
    double* points = nullptr;
    double* new_centroids_coords = nullptr;
    int* assignments_points = nullptr;
    int* points_per_cluster = nullptr;
    double* partial_sums = nullptr;
    int* partial_counts = nullptr;
    int* changes_count = nullptr;
    int* count = nullptr;
    int i = 0;
    int changes = 1;
    int status = 0;
    cudaEvent_t timing_events[4] = {};
    float initialization_ms = 0.0f;
    float kernel_ms[3] = {};
    double kernel_totals_ms[3] = {};

    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count == 0) {
        fprintf(stderr, "No CUDA devices available\n");
        return 1;
    }

    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    warps_per_block = (THREADS + prop.warpSize - 1) / prop.warpSize;
    shared_bytes = (k * d * sizeof(double) + k * sizeof(int) + sizeof(int)) * warps_per_block ;

    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm,calculateDistancesAndPartials,THREADS,shared_bytes));

    block_count = blocks_per_sm * prop.multiProcessorCount;
    if (block_count <= 0) {
        fprintf(stderr, "Invalid block count\n");
        status = 1;
        goto cleanup;
    }

    for (cudaEvent_t& event : timing_events) {
        CUDA_CHECK(cudaEventCreate(&event));
    }
    CUDA_CHECK(cudaEventRecord(timing_events[0]));
    // Execute the start marker before host-blocking allocations and copies.
    CUDA_CHECK(cudaEventSynchronize(timing_events[0]));
    CUDA_CHECK(cudaMemcpyToSymbol(const_centroids, centroids.data(),k * d * sizeof(double), 0,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&points, N * d * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(points, data.get(), sizeof(double) * N * d,cudaMemcpyHostToDevice ));
    CUDA_CHECK(cudaMalloc(&new_centroids_coords, d * k * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&assignments_points, N * sizeof(int)));
    CUDA_CHECK(cudaMemset(assignments_points, -1,sizeof(int) * N ));
    CUDA_CHECK(cudaMalloc(&points_per_cluster, k * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&partial_sums, k * d * block_count * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&partial_counts, k * block_count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&changes_count, block_count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&count, sizeof(int)));
    CUDA_CHECK(cudaEventRecord(timing_events[1]));
    CUDA_CHECK(cudaEventSynchronize(timing_events[1]));
    CUDA_CHECK(cudaEventElapsedTime(&initialization_ms, timing_events[0], timing_events[1]));
    printf("GPU2 memory initialization: %.6f ms\n", initialization_ms);

    while (i < 100 && changes != 0) {

        CUDA_CHECK(cudaEventRecord(timing_events[0]));
        calculateDistancesAndPartials<<<block_count, THREADS, shared_bytes>>>(N,d,k,warps_per_block,points, assignments_points, partial_sums, partial_counts, changes_count);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(timing_events[1]));
        reducePartials<<<1 + k + k * d , THREADS>>>(d, k, block_count, count, partial_sums, partial_counts, changes_count, new_centroids_coords, points_per_cluster);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(timing_events[2]));
        updateCentroids<<<(k * d + THREADS - 1) / THREADS, THREADS>>>(d,k, new_centroids_coords, points_per_cluster);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(timing_events[3]));

        CUDA_CHECK(cudaMemcpyToSymbol(const_centroids, new_centroids_coords,k * d * sizeof(double), 0,cudaMemcpyDeviceToDevice));

        CUDA_CHECK(cudaMemcpy(&changes,count,sizeof(int),cudaMemcpyDeviceToHost));
        // The blocking D2H copy above completes all preceding event records.
        CUDA_CHECK(cudaEventElapsedTime(&kernel_ms[0], timing_events[0], timing_events[1]));
        CUDA_CHECK(cudaEventElapsedTime(&kernel_ms[1], timing_events[1], timing_events[2]));
        CUDA_CHECK(cudaEventElapsedTime(&kernel_ms[2], timing_events[2], timing_events[3]));
        for (int kernel = 0; kernel < 3; ++kernel) {
            kernel_totals_ms[kernel] += kernel_ms[kernel];
        }
        printf("Iteration %d: changed = %d\n", i, changes);
        printf("  Kernel calculateDistancesAndPartials: %.6f ms\n", kernel_ms[0]);
        printf("  Kernel reducePartials: %.6f ms\n", kernel_ms[1]);
        printf("  Kernel updateCentroids: %.6f ms\n", kernel_ms[2]);
        i++;
    }
    CUDA_CHECK(cudaMemcpy(clusters.data(),assignments_points,N * sizeof(int), cudaMemcpyDeviceToHost ));
    CUDA_CHECK(cudaMemcpy(centroids.data(), new_centroids_coords,k * d * sizeof(double), cudaMemcpyDeviceToHost));
    printf("GPU2 kernel totals:\n");
    printf("  Total calculateDistancesAndPartials: %.6f ms\n", kernel_totals_ms[0]);
    printf("  Total reducePartials: %.6f ms\n", kernel_totals_ms[1]);
    printf("  Total updateCentroids: %.6f ms\n", kernel_totals_ms[2]);

    cleanup:
    void* allocations[] = {
        points,
        new_centroids_coords,
        assignments_points,
        points_per_cluster,
        partial_sums,
        partial_counts,
        changes_count,
        count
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
