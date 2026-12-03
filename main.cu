#include <cstdio>
#include <chrono>
#include <cstring>
#include <memory>
#include <vector>
#include "file_handling.h"
#include "naiveKmeans.cuh"
#include "cpuKMeans.h"
#include "optimalKMeans.cuh"
#ifdef KMEANS_ENABLE_GUI
#include "viewer.h"
#endif
void usage() {
    printf("KMeans {txt|bin} {gpu1|gpu2|cpu} input_file output_file");
}
int main(int argc, char **argv) {
    if (argc < 5) {
        usage();
        return 1;
    }
    char *filetype = argv[1];
    char *method = argv[2];
    char *input_file = argv[3];
    char *output_file = argv[4];
    int k,N,d;
    std::unique_ptr<double[]> data;
    using Clock = std::chrono::steady_clock;
    const auto total_start = Clock::now();
    auto phase_start = Clock::now();
    printf("Reading data from %s ...\nData format: %s\n", input_file, filetype);
    fflush(stdout);
    if ( strcmp(filetype,"txt") == 0) {
        if ( load_txt(input_file,&N,&d,&k,data) != 0) {
            printf("txt load failed");
            return 1;
        }
    }else if ( strcmp(filetype,"bin") == 0) {
        if (load_bin(input_file,&N,&d,&k,data) != 0) {
            printf("bin load failed");
            return 1;
        }
    }else {
        printf("unknown filetype %s", filetype);
        usage();
        return 1;
    }

    printf("Points: %d\nDimensions: %d\nClusters: %d\n", N, d, k);
    printf("Reading completed, time: %.3f seconds\n",
           std::chrono::duration<double>(Clock::now() - phase_start).count());

    printf("Computing, method: %s ...\n", method);
    fflush(stdout);
    phase_start = Clock::now();
    std::vector<double> centroids(k * d);
    std::vector<int>clusters(N);

    for (int p = 0; p < k; p ++) {
        for (int i = 0; i < d; i++) {
            centroids[i * k + p] = data[i * N + p];
        }
    }
    if (strcmp(method,"gpu1") == 0) {
        if ( naiveKMeans(N,d,k,data,centroids,clusters)!= 0) {
            printf("cuda failed");
            return 1;
        }
    }else if (strcmp(method,"gpu2") == 0) {
        if ( optimalKMeans(N,d,k,data,centroids,clusters)!= 0) {
            printf("cuda failed");
            return 1;
        }
    }else if (strcmp(method,"cpu") == 0) {
        if ( cpuKMeans(N,d,k,data,centroids,clusters)!= 0) {
            printf("cuda failed");
            return 1;
        }
    }else {
        printf("unknown method %s", method);
        usage();
        return 1;
    }
    printf("Computation completed, time: %.3f seconds\n",
           std::chrono::duration<double>(Clock::now() - phase_start).count());
    printf("Saving results to %s ...\n", output_file);
    fflush(stdout);
    phase_start = Clock::now();
    if (save_txt(output_file,N,d, k, centroids, clusters) != 0) {
        printf("save failed");
        return 1;
    }
    printf("Results saved, time: %.3f seconds\n",
           std::chrono::duration<double>(Clock::now() - phase_start).count());
    printf("Total execution time: %.3f seconds\n",
           std::chrono::duration<double>(Clock::now() - total_start).count());
#ifdef KMEANS_ENABLE_GUI
    if (d == 3) {
        return showClusters3D(N, k, data.get(), clusters.data());
    }
#endif
    return 0;
}
