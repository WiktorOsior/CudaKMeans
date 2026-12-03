#include "cpuKMeans.h"
#include <cstdio>
#include <cfloat>
#include <algorithm>
int cpuKMeans(int N, int d, int k,std::unique_ptr<double[]>& data,std::vector<double>& centroids,std::vector<int>& clusters) {
    std::vector<double> accumulators(k * d, 0.0);
    std::vector<int> counts(k, 0);
    std::fill(clusters.begin(), clusters.end(), -1);
    int nflag = N;
    int iter = 0;
    while (iter < 100 && nflag != 0) {
        nflag = 0;
        std::fill(accumulators.begin(), accumulators.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);
        for (int i = 0; i < N; i++) {
            double min_dist = DBL_MAX;
            int cent = 0;
            for (int j = 0; j < k; j++) {
                double sum = 0.0;
                for (int l = 0; l < d; l++) {
                    double diff = data[l * N + i] - centroids[l * k + j];
                    sum += diff * diff;
                }
                if (sum < min_dist) {
                    min_dist = sum;
                    cent = j;
                }
            }
            if (clusters[i] != cent) {
                clusters[i] = cent;
                nflag++;
            }
            for (int l = 0; l < d; l++) {
                accumulators[l * k + cent] += data[l * N + i];
            }
            counts[cent]++;
        }
        for (int j = 0; j < k; j++) {
            if (counts[j] == 0)
                continue;
            for (int l = 0; l < d; l++) {
                centroids[l * k + j] = accumulators[l * k + j] / counts[j];
            }
        }
        iter++;
        printf("Iteration %d: changed = %d\n", iter, nflag);
    }
    return 0;
}