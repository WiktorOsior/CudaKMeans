#ifndef CUDA_KMEANS_FILE_HANDLING_H
#define CUDA_KMEANS_FILE_HANDLING_H
#include <memory>

int load_txt(char *path, int * N, int* d, int* k, std::unique_ptr<double[]>& data);
int load_bin(const char* path,int* N,int* d,int* k,std::unique_ptr<double[]>& data);
int save_txt(const char* path,int N,int d,int k,const std::vector<double>& centroids,const std::vector<int>& clusters);
#endif
