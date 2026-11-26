// SAXPY Question 2 support experiment: host<->device copy bandwidth for pageable
// (new[]) vs pinned (cudaMallocHost) host memory, using the same transfer size as
// one SAXPY input array (100M floats = 400 MB). Best of 3, decimal GB/s.
// Build: nvcc -O3 -o pinned_bw pinned_bw.cu
#include <cstdio>
#include <cuda_runtime.h>
#include <chrono>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); return 1; } } while (0)

static double bestCopy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) {
    double best = 1e30;
    for (int i = 0; i < 3; i++) {
        auto t0 = std::chrono::steady_clock::now();
        cudaMemcpy(dst, src, bytes, kind);
        cudaDeviceSynchronize();
        auto t1 = std::chrono::steady_clock::now();
        double s = std::chrono::duration<double>(t1 - t0).count();
        if (s < best) best = s;
    }
    return bytes / best / 1e9;
}

int main() {
    const size_t N = 100 * 1000 * 1000, bytes = N * sizeof(float);
    float* dev; CK(cudaMalloc(&dev, bytes));
    float* pageable = new float[N];
    for (size_t i = 0; i < N; i++) pageable[i] = 1.f;   // touch pages
    float* pinned; CK(cudaMallocHost(&pinned, bytes));
    for (size_t i = 0; i < N; i++) pinned[i] = 1.f;
    printf("transfer size: %.1f MB\n", bytes / 1e6);
    printf("pageable H2D: %.2f GB/s\n", bestCopy(dev, pageable, bytes, cudaMemcpyHostToDevice));
    printf("pageable D2H: %.2f GB/s\n", bestCopy(pageable, dev, bytes, cudaMemcpyDeviceToHost));
    printf("pinned   H2D: %.2f GB/s\n", bestCopy(dev, pinned, bytes, cudaMemcpyHostToDevice));
    printf("pinned   D2H: %.2f GB/s\n", bestCopy(pinned, dev, bytes, cudaMemcpyDeviceToHost));
    CK(cudaFreeHost(pinned)); delete[] pageable; CK(cudaFree(dev));
    return 0;
}
