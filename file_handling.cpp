#include <vector>
#include <cstdio>
#include <cstdlib>
#include <memory>

int load_txt(char *path, int * N, int* d, int* k, std::unique_ptr<double[]>& data) {
    FILE *fp = fopen(path, "r");
    if(!fp) return 1;
    if (fscanf(fp, "%d %d %d", N, d , k) != 3) {
        fclose(fp);
        return 1;
    }

    if (*N < 1 || *N > 50'000'000 || *d < 1 || *d > 20 || *k < 2 || *k > 20 || *k > *N) {
        fclose(fp);
        return 1;
    }

    data.reset(new double[static_cast<size_t>(*N) * *d]);

    for (int i=0; i<*N; i++) {
        for (int j =0; j<*d; j++) {
             if (fscanf(fp,"%lf", &data[j * *N + i]) != 1) {
                fclose(fp);
                 return 1;
             }
        }
    }
    fclose(fp);

    return 0;

}
int load_bin(const char* path,int* N,int* d,int* k,std::unique_ptr<double[]>& data
) {
    FILE* fp = fopen(path, "rb");

    if (!fp) return 1;

    int header[3];

    if (fread(header, sizeof(int), 3, fp) != 3) {
        fclose(fp);
        return 1;
    }

    *N = header[0];
    *d = header[1];
    *k = header[2];

    if (*N < 1 || *N > 50'000'000 ||*d < 1 || *d > 20 ||*k < 2 || *k > 20 || *k > *N) {
        fclose(fp);
        return 1;
        }
    data.reset(new double[static_cast<size_t>(*N) * *d]);
    int base_buffer = 1024 * 1024;
    int buff_size = base_buffer / (sizeof(double) * (*d));
    std::unique_ptr<double[]> buffer(new double[static_cast<size_t>(buff_size) * *d]);

    for (int offset = 0; offset < *N; offset += buff_size) {

        int count = std::min(buff_size, *N - offset);

        size_t elements = static_cast<size_t>(count) * *d;

        if (fread(buffer.get(), sizeof(double),
                  elements, fp) != elements) {

            fclose(fp);
            data.reset();
            return 1;
                  }

        for (int j = 0; j < *d; j++) {

            double* dest =
                data.get() + static_cast<size_t>(j) * *N + offset;

            for (int i = 0; i < count; i++) {
                dest[i] = buffer[i * (*d) + j];
            }
        }
    }

    fclose(fp);
    return 0;
}


int save_txt(const char* path,int N,int d,int k,const std::vector<double>& centroids,const std::vector<int>& clusters) {
    FILE* fp = fopen(path, "w");
    if (!fp)
        return 1;
    for (int i = 0; i < k; i++) {
        for (int j = 0; j < d; j++) {
            fprintf(fp, "%.17g", centroids[j * k + i]);

            if (j < d - 1)
                fputc(' ', fp);
        }

        fputc('\n', fp);
    }

    for (int i = 0; i < N; i++) {
        fprintf(fp, "%d\n", clusters[i]);
    }

    int error = ferror(fp);
    int close_result = fclose(fp);
    return (error || close_result != 0) ? 1 : 0;
}