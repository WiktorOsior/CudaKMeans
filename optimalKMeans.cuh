//
// Created by wikto on 02.12.2026.
//

#ifndef KMEANS_OPTIMALKMEANS_CUH
#define KMEANS_OPTIMALKMEANS_CUH
int optimalKMeans( int N, int d, int k, std::unique_ptr<double[]>& data, std::vector<double>& centroids, std::vector<int>& clusters);
#endif //KMEANS_OPTIMALKMEANS_CUH
