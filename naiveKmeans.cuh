//
// Created by wikto on 01.12.2026.
//

#ifndef KMEANS_NAIVEKMEANS_CUH
#define KMEANS_NAIVEKMEANS_CUH

int naiveKMeans(int N,int d,int k,std::unique_ptr<double[]>& data,std::vector<double>& centroids,std::vector<int>& cluster);

#endif //KMEANS_NAIVEKMEANS_CUH
