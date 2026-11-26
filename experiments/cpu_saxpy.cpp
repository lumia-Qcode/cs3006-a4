// Same-host reference for SAXPY Question 1: a plain sequential SAXPY loop on the
// Colab host CPU, N = 100M (same N as saxpy/main.cpp). Best of 3 runs.
// Build: g++ -O3 -march=native -o cpu_saxpy cpu_saxpy.cpp
#include <chrono>
#include <cstdio>
#include <vector>

int main() {
    const long N = 100 * 1000 * 1000;
    const float a = 2.f;
    std::vector<float> x(N), y(N), r(N);
    for (long i = 0; i < N; i++) { x[i] = (float)(i % 1000); y[i] = (float)(i % 777); }
    double best = 1e30;
    for (int run = 0; run < 3; run++) {
        auto t0 = std::chrono::steady_clock::now();
        for (long i = 0; i < N; i++) r[i] = a * x[i] + y[i];
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("run %d: %.3f ms\n", run, ms);
        if (ms < best) best = ms;
    }
    volatile float sink = r[N / 2];
    (void)sink;
    double gbs = 3.0 * 4.0 * N / (best / 1e3) / 1e9;
    printf("CPU SAXPY best: %.3f ms  [%.2f GB/s decimal]\n", best, gbs);
    return 0;
}
