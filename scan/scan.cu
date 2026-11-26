#include <stdio.h>
#include <stdlib.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <driver_functions.h>

#include <thrust/scan.h>
#include <thrust/device_ptr.h>
#include <thrust/device_malloc.h>
#include <thrust/device_free.h>

#include "CycleTimer.h"

#define THREADS_PER_BLOCK 256

// Error-check macro for CUDA API calls: prints file/line and aborts on failure.
#define cudaCheckError(ans) { cudaAssert((ans), __FILE__, __LINE__); }
static inline void cudaAssert(cudaError_t code, const char *file, int line, bool abort = true)
{
    if (code != cudaSuccess) {
        fprintf(stderr, "CUDA Error: %s at %s:%d\n", cudaGetErrorString(code), file, line);
        if (abort) exit(code);
    }
}
// Checks for kernel launch errors (non-blocking; does not synchronize).
#define cudaCheckLaunch() cudaCheckError(cudaGetLastError())

// ceil-div helper: number of blocks needed to cover `n` threads
static inline int numBlocksFor(int n) {
    return (n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
}


// helper function to round an integer up to the next power of 2
static inline int nextPow2(int n) {
    n--;
    n |= n >> 1;
    n |= n >> 2;
    n |= n >> 4;
    n |= n >> 8;
    n |= n >> 16;
    n++;
    return n;
}

// exclusive_scan --
//
// Implementation of an exclusive scan on global memory array `input`,
// with results placed in global memory `result`.
//
// N is the logical size of the input and output arrays, however
// students can assume that both the start and result arrays we
// allocated with next power-of-two sizes as described by the comments
// in cudaScan().  This is helpful, since your parallel scan
// will likely write to memory locations beyond N, but of course not
// greater than N rounded up to the next power of 2.
//
// Also, as per the comments in cudaScan(), you can implement an
// "in-place" scan, since the timing harness makes a copy of input and
// places it in result
// ---------------------------------------------------------------------
// Scan kernels (work-efficient Blelloch scan, one kernel launch per level)
//
// At level `two_d` the pseudocode's parallel loop is
//     parallel_for (i = 0; i < rounded; i += 2*two_d)
// which has exactly rounded / (2*two_d) iterations. We launch exactly that
// many CUDA threads (numThreads), and thread `idx` handles i = idx*2*two_d.
// Extra threads in the last (ceil-div) block exit via the bounds check.
// ---------------------------------------------------------------------
__global__ void upsweep_kernel(int* data, int two_d, int numThreads)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numThreads) return;
    int two_dplus1 = 2 * two_d;
    int i = idx * two_dplus1;            // < rounded, so no overflow
    data[i + two_dplus1 - 1] += data[i + two_d - 1];
}

__global__ void downsweep_kernel(int* data, int two_d, int numThreads)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numThreads) return;
    int two_dplus1 = 2 * two_d;
    int i = idx * two_dplus1;
    int t = data[i + two_d - 1];
    data[i + two_d - 1] = data[i + two_dplus1 - 1];
    data[i + two_dplus1 - 1] += t;
}

void exclusive_scan(int* input, int N, int* result)
{
    // In-place scan on `result` (the harness already copied input into
    // result, and `input` may alias `result` when called from
    // find_repeats), so `input` is not read here.
    (void)input;
    if (N <= 0) return;

    // result is allocated with nextPow2(N) elements (see cudaScan()).
    int rounded = nextPow2(N);

    // Elements [N, rounded) are uninitialized; zero them so they act as
    // identity values and non-power-of-two sizes scan correctly.
    if (rounded > N) {
        cudaCheckError(cudaMemset(result + N, 0, sizeof(int) * (rounded - N)));
    }

    // Upsweep: two_d = 1, 2, 4, ..., rounded/2.
    // Threads per launch = rounded / (2*two_d) (computed below as numThreads).
    // First launch: rounded/2 threads. Last launch (two_d = rounded/2):
    // rounded / rounded = 1 thread, i.e. 1 block with 1 live thread.
    for (int two_d = 1; two_d <= rounded / 2; two_d *= 2) {
        int numThreads = rounded / (2 * two_d);
        upsweep_kernel<<<numBlocksFor(numThreads), THREADS_PER_BLOCK>>>(result, two_d, numThreads);
        cudaCheckLaunch();
    }

    // Clear the last element (root of the tree) -> identity for exclusive scan.
    // For N == 1 (rounded == 1) no loop runs and this sets result[0] = 0.
    cudaCheckError(cudaMemset(result + rounded - 1, 0, sizeof(int)));

    // Downsweep: two_d = rounded/2, ..., 2, 1.
    // Threads per launch = rounded / (2*two_d): 1 thread first, rounded/2 last.
    for (int two_d = rounded / 2; two_d >= 1; two_d /= 2) {
        int numThreads = rounded / (2 * two_d);
        downsweep_kernel<<<numBlocksFor(numThreads), THREADS_PER_BLOCK>>>(result, two_d, numThreads);
        cudaCheckLaunch();
    }
}


//
// cudaScan --
//
// This function is a timing wrapper around the student's
// implementation of scan - it copies the input to the GPU
// and times the invocation of the exclusive_scan() function
// above. Students should not modify it.
double cudaScan(int* inarray, int* end, int* resultarray)
{
    int* device_result;
    int* device_input;
    int N = end - inarray;  

    // This code rounds the arrays provided to exclusive_scan up
    // to a power of 2, but elements after the end of the original
    // input are left uninitialized and not checked for correctness.
    //
    // Student implementations of exclusive_scan may assume an array's
    // allocated length is a power of 2 for simplicity. This will
    // result in extra work on non-power-of-2 inputs, but it's worth
    // the simplicity of a power of two only solution.

    int rounded_length = nextPow2(end - inarray);
    
    cudaMalloc((void **)&device_result, sizeof(int) * rounded_length);
    cudaMalloc((void **)&device_input, sizeof(int) * rounded_length);

    // For convenience, both the input and output vectors on the
    // device are initialized to the input values. This means that
    // students are free to implement an in-place scan on the result
    // vector if desired.  If you do this, you will need to keep this
    // in mind when calling exclusive_scan from find_repeats.
    cudaMemcpy(device_input, inarray, (end - inarray) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(device_result, inarray, (end - inarray) * sizeof(int), cudaMemcpyHostToDevice);

    double startTime = CycleTimer::currentSeconds();

    exclusive_scan(device_input, N, device_result);

    // Wait for completion
    cudaDeviceSynchronize();
    double endTime = CycleTimer::currentSeconds();
       
    cudaMemcpy(resultarray, device_result, (end - inarray) * sizeof(int), cudaMemcpyDeviceToHost);

    double overallDuration = endTime - startTime;
    return overallDuration; 
}


// cudaScanThrust --
//
// Wrapper around the Thrust library's exclusive scan function
// As above in cudaScan(), this function copies the input to the GPU
// and times only the execution of the scan itself.
//
// Students are not expected to produce implementations that achieve
// performance that is competition to the Thrust version, but it is fun to try.
double cudaScanThrust(int* inarray, int* end, int* resultarray) {

    int length = end - inarray;
    thrust::device_ptr<int> d_input = thrust::device_malloc<int>(length);
    thrust::device_ptr<int> d_output = thrust::device_malloc<int>(length);
    
    cudaMemcpy(d_input.get(), inarray, length * sizeof(int), cudaMemcpyHostToDevice);

    double startTime = CycleTimer::currentSeconds();

    thrust::exclusive_scan(d_input, d_input + length, d_output);

    cudaDeviceSynchronize();
    double endTime = CycleTimer::currentSeconds();
   
    cudaMemcpy(resultarray, d_output.get(), length * sizeof(int), cudaMemcpyDeviceToHost);

    thrust::device_free(d_input);
    thrust::device_free(d_output);

    double overallDuration = endTime - startTime;
    return overallDuration; 
}


// find_repeats --
//
// Given an array of integers `device_input`, returns an array of all
// indices `i` for which `device_input[i] == device_input[i+1]`.
//
// Returns the total number of pairs found
// flags[i] = 1 if i < length-1 and A[i] == A[i+1], else 0.
// Launched with `rounded` = nextPow2(length) threads so the padded region of
// the flag buffer is also written (with 0). A[i+1] is only read when
// i+1 < length, so we never read past the valid input.
__global__ void flag_repeats_kernel(const int* A, int length, int rounded, int* flags)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rounded) return;
    int f = 0;
    if (i < length - 1 && A[i] == A[i + 1]) f = 1;
    flags[i] = f;
}

// After exclusive scan, scan[i] = number of repeats at indices < i, which is
// exactly the output slot for index i. Launched with `length` threads; the
// flag is recomputed from A (the flag buffer was scanned in place).
__global__ void scatter_repeats_kernel(const int* A, int length, const int* scan, int* output)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= length - 1) return;
    if (A[i] == A[i + 1]) output[scan[i]] = i;
}

int find_repeats(int* device_input, int length, int* device_output) {

    if (length <= 1) return 0;   // need at least two elements for a pair

    int rounded = nextPow2(length);

    // Scratch buffer: flags, scanned in place (sized to next power of two
    // as exclusive_scan requires).
    int* device_scan = nullptr;
    cudaCheckError(cudaMalloc((void**)&device_scan, sizeof(int) * rounded));

    // 1) Flag kernel: `rounded` threads total.
    flag_repeats_kernel<<<numBlocksFor(rounded), THREADS_PER_BLOCK>>>(device_input, length, rounded, device_scan);
    cudaCheckLaunch();

    // 2) In-place exclusive scan of the flags.
    exclusive_scan(device_scan, length, device_scan);

    // 3) Total count = scan[length-1] + flag[length-1]; flag[length-1] is
    //    always 0 (no element after the last), so total = scan[length-1].
    int total = 0;
    cudaCheckError(cudaMemcpy(&total, device_scan + length - 1, sizeof(int), cudaMemcpyDeviceToHost));

    // 4) Scatter kernel: `length` threads total (bounds check i < length-1).
    scatter_repeats_kernel<<<numBlocksFor(length), THREADS_PER_BLOCK>>>(device_input, length, device_scan, device_output);
    cudaCheckLaunch();

    cudaCheckError(cudaFree(device_scan));   // implicitly waits for scatter
    return total;
}


//
// cudaFindRepeats --
//
// Timing wrapper around find_repeats. You should not modify this function.
double cudaFindRepeats(int *input, int length, int *output, int *output_length) {

    int *device_input;
    int *device_output;
    int rounded_length = nextPow2(length);
    
    cudaMalloc((void **)&device_input, rounded_length * sizeof(int));
    cudaMalloc((void **)&device_output, rounded_length * sizeof(int));
    cudaMemcpy(device_input, input, length * sizeof(int), cudaMemcpyHostToDevice);

    cudaDeviceSynchronize();
    double startTime = CycleTimer::currentSeconds();
    
    int result = find_repeats(device_input, length, device_output);

    cudaDeviceSynchronize();
    double endTime = CycleTimer::currentSeconds();

    // set output count and results array
    *output_length = result;
    cudaMemcpy(output, device_output, length * sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(device_input);
    cudaFree(device_output);

    float duration = endTime - startTime; 
    return duration;
}



void printCudaInfo()
{
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);

    printf("---------------------------------------------------------\n");
    printf("Found %d CUDA devices\n", deviceCount);

    for (int i=0; i<deviceCount; i++)
    {
        cudaDeviceProp deviceProps;
        cudaGetDeviceProperties(&deviceProps, i);
        printf("Device %d: %s\n", i, deviceProps.name);
        printf("   SMs:        %d\n", deviceProps.multiProcessorCount);
        printf("   Global mem: %.0f MB\n",
               static_cast<float>(deviceProps.totalGlobalMem) / (1024 * 1024));
        printf("   CUDA Cap:   %d.%d\n", deviceProps.major, deviceProps.minor);
    }
    printf("---------------------------------------------------------\n"); 
}
