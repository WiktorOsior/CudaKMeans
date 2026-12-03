//
// Created by wikto on 02.12.2026.
//

#ifndef KMEANS_CPUKMEANS_H
#define KMEANS_CPUKMEANS_H
#pragma once

#include <memory>
#include <vector>

int cpuKMeans(int N, int d, int k,std::unique_ptr<double[]>& data,std::vector<double>& centroids,std::vector<int>& clusters);
#endif //KMEANS_CPUKMEANS_H
