#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <driver_functions.h>

#include <thrust/scan.h>
#include <thrust/device_ptr.h>
#include <thrust/device_malloc.h>
#include <thrust/device_free.h>

#include "CycleTimer.h"

// Block size for the simple per-element kernels of find_repeats.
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

// =====================================================================
// FAST HIERARCHICAL SCAN  (GPU Gems 3 ch. 39 hierarchy, "reduce-then-scan")
// =====================================================================
//
// Tiling constants (THE place where threads-per-launch is decided):
//
//   SCAN_BLOCK = 256 threads per block            (8 warps of 32)
//   SCAN_ITEMS = 4   consecutive ints per thread  (one int4 = 16 bytes)
//   SCAN_TILE  = SCAN_BLOCK * SCAN_ITEMS = 1024 elements per block
//
// Every launch below uses exactly SCAN_BLOCK = 256 threads per block.
// The number of blocks of a launch over an array of n elements is
//   numTilesFor(n) = ceil(n / 1024)            (see numTilesFor()).
//
// Algorithm for an array of n elements, scan_level(data, n):
//
//   if n <= 1024:   ONE launch of scan_tiles_kernel<<<1, 256>>> scans
//                   the whole array in a single block.            (base case)
//   else:
//     (a) reduce_tiles_kernel<<<T, 256>>>, T = ceil(n/1024):
//           block b sums tile b (elements [1024b, 1024b+1024)) and writes
//           the tile total to sums[b].  Reads data only, writes nothing
//           to data.
//     (b) scan_level(sums, T)  -- recursive exclusive scan of the T tile
//           totals; afterwards sums[b] = sum of all tiles before tile b.
//     (c) scan_tiles_kernel<<<T, 256>>>:
//           block b re-loads tile b, scans it in registers / warp shuffles
//           and writes  sums[b] + (exclusive scan of tile b)  in place.
//
// So every level above the base costs 2 launches, and the base costs 1:
//     launches = 2 * (#levels with n > 1024) + 1.
//
// Why reduce-then-scan instead of scan-then-add-offsets: the "add" variant
// moves 4 x n ints through DRAM (scan: read+write, add: read+write); this
// one moves 3 x n (reduce: read, scan: read+write) for the same number of
// launches. The scan is memory bound, so that is ~25% less time.
//
// Zero padding: the pseudocode zero-fills [N, nextPow2(N)). Here the
// padding is "virtual": every load with index >= n returns 0 (identity of
// +) and every store with index >= n is skipped. This is exactly the same
// math as a memset to zero, but costs nothing (for N = 40M a memset would
// write 27M extra ints, and we would scan 64M instead of 40M elements).
// Elements >= N are therefore never read or written by the scan.
//
// Inside one block (both kernels), for thread t of block b:
//   base = b*1024 + 4*t        -> thread owns data[base .. base+3]
//   1. load 4 consecutive ints (one coalesced int4 load when the 4 are all
//      in range and the pointer is 16-byte aligned; otherwise 4 scalar
//      bounds-checked loads, out-of-range -> 0)
//   2. sequential scan of the 4 values in registers  -> thread total
//   3. warp-level inclusive scan of thread totals with __shfl_up_sync
//      (5 steps, no shared memory, no bank conflicts)
//   4. lane 31 of each warp writes the warp total to shared warpSums[8];
//      warp 0 scans those 8 values with shuffles (exclusive)
//   5. thread prefix = tileOffset + warpPrefix + (exclusive prefix within
//      warp); write 4 outputs (int4 store or bounds-checked scalars)
// Shared memory is only 8 ints per block, read with distinct or broadcast
// addresses, so there are no bank conflicts.
// =====================================================================

#define SCAN_BLOCK 256                        // threads per block (all scan launches)
#define SCAN_ITEMS 4                          // elements per thread
#define SCAN_TILE  (SCAN_BLOCK * SCAN_ITEMS)  // 1024 elements per block
#define SCAN_WARPS (SCAN_BLOCK / 32)          // 8 warps per block
#define FULL_MASK  0xffffffffu

// Blocks for a launch over n elements = number of 1024-element tiles.
static inline int numTilesFor(int n) {
    return (n + SCAN_TILE - 1) / SCAN_TILE;
}

// Round up to a multiple of 4 ints (16 bytes) so every sub-array carved
// out of the scratch buffer stays int4-aligned.
static inline int align4(int n) {
    return (n + 3) & ~3;
}

// Load the 4 elements data[base..base+3]; indices >= n read as 0
// (virtual zero padding). `vec` = pointer is 16-byte aligned.
// `base <= n - 4` (rather than base + 3 < n) cannot overflow.
__device__ __forceinline__ void load4(const int* data, int base, int n, int vec,
                                      int& v0, int& v1, int& v2, int& v3)
{
    if (vec && base <= n - 4) {
        int4 q = *reinterpret_cast<const int4*>(data + base);   // coalesced 16B load
        v0 = q.x; v1 = q.y; v2 = q.z; v3 = q.w;
    } else {
        v0 = (base     < n) ? data[base]     : 0;
        v1 = (base + 1 < n) ? data[base + 1] : 0;
        v2 = (base + 2 < n) ? data[base + 2] : 0;
        v3 = (base + 3 < n) ? data[base + 3] : 0;
    }
}

// Store 4 elements to data[base..base+3]; indices >= n are skipped.
__device__ __forceinline__ void store4(int* data, int base, int n, int vec,
                                       int o0, int o1, int o2, int o3)
{
    if (vec && base <= n - 4) {
        *reinterpret_cast<int4*>(data + base) = make_int4(o0, o1, o2, o3);
    } else {
        if (base     < n) data[base]     = o0;
        if (base + 1 < n) data[base + 1] = o1;
        if (base + 2 < n) data[base + 2] = o2;
        if (base + 3 < n) data[base + 3] = o3;
    }
}

// ---------------------------------------------------------------------
// reduce_tiles_kernel  (step (a))
// Grid  = numTilesFor(n) blocks, Block = SCAN_BLOCK (256) threads.
// Block b writes tileSums[b] = sum of data[1024b .. min(1024b+1024, n)).
// ---------------------------------------------------------------------
__global__ void __launch_bounds__(SCAN_BLOCK)
reduce_tiles_kernel(const int* __restrict__ data, int n, int* __restrict__ tileSums, int vec)
{
    __shared__ int warpSums[SCAN_WARPS];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int base = blockIdx.x * SCAN_TILE + threadIdx.x * SCAN_ITEMS;

    int v0, v1, v2, v3;
    load4(data, base, n, vec, v0, v1, v2, v3);
    int s = (v0 + v1) + (v2 + v3);

    // Warp reduction (butterfly): afterwards every lane holds the warp sum.
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        s += __shfl_xor_sync(FULL_MASK, s, off);

    if (lane == 0) warpSums[warp] = s;
    __syncthreads();

    // Warp 0 reduces the 8 warp sums. All 32 lanes of warp 0 take part in
    // the shuffles (lanes >= 8 contribute 0), so FULL_MASK is valid.
    if (warp == 0) {
        int w = (lane < SCAN_WARPS) ? warpSums[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            w += __shfl_xor_sync(FULL_MASK, w, off);
        if (lane == 0) tileSums[blockIdx.x] = w;
    }
}

// ---------------------------------------------------------------------
// scan_tiles_kernel  (step (c), and the single-block base case)
// Grid  = numTilesFor(n) blocks (1 block in the base case),
// Block = SCAN_BLOCK (256) threads.
// In place: data[i] = tileOffsets[b] + sum_{1024b <= j < i} data[j]
// for every i < n in tile b. tileOffsets == nullptr means offset 0.
// No thread returns early: every thread must reach the full-mask
// shuffles and __syncthreads; out-of-range threads just carry zeros.
// ---------------------------------------------------------------------
__global__ void __launch_bounds__(SCAN_BLOCK)
scan_tiles_kernel(int* data, int n, const int* __restrict__ tileOffsets, int vec)
{
    __shared__ int warpSums[SCAN_WARPS];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int base = blockIdx.x * SCAN_TILE + threadIdx.x * SCAN_ITEMS;

    // 1. Load 4 consecutive elements (zeros past n).
    int v0, v1, v2, v3;
    load4(data, base, n, vec, v0, v1, v2, v3);

    // 2. Thread-local sequential inclusive scan.
    const int s1 = v0 + v1;
    const int s2 = s1 + v2;
    const int threadTotal = s2 + v3;

    // 3. Warp-level inclusive scan of thread totals (Kogge-Stone, 5 steps).
    int x = threadTotal;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int y = __shfl_up_sync(FULL_MASK, x, off);
        if (lane >= off) x += y;
    }
    // x = sum of threadTotal over lanes 0..lane of this warp.

    // 4. Warp totals -> shared memory; warp 0 turns them into exclusive
    //    warp prefixes.
    if (lane == 31) warpSums[warp] = x;
    __syncthreads();

    if (warp == 0) {
        int w = (lane < SCAN_WARPS) ? warpSums[lane] : 0;
        int wi = w;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int y = __shfl_up_sync(FULL_MASK, wi, off);
            if (lane >= off) wi += y;
        }
        if (lane < SCAN_WARPS) warpSums[lane] = wi - w;   // exclusive
    }
    __syncthreads();

    // 5. Exclusive prefix of this thread's first element.
    const int tileOffset = (tileOffsets != nullptr) ? tileOffsets[blockIdx.x] : 0;
    const int p = tileOffset + warpSums[warp] + (x - threadTotal);

    store4(data, base, n, vec, p, p + v0, p + s1, p + s2);
}

// ---------------------------------------------------------------------
// Scratch buffer for the tile sums of all levels, cached across calls
// (cudaScan is called 3 times by main.cpp; only the first call, or a
// call needing more space, pays for cudaMalloc). Kept for the life of
// the process; the driver frees it at exit.
// ---------------------------------------------------------------------
static int*   g_scratch     = nullptr;
static size_t g_scratchInts = 0;

// Ints of scratch needed to scan n elements: one align4(T) slot per level
// with n > SCAN_TILE, where T = numTilesFor(n) at that level.
static size_t scratchIntsFor(int n) {
    size_t total = 0;
    while (n > SCAN_TILE) {
        int t = numTilesFor(n);
        total += (size_t)align4(t);
        n = t;
    }
    return total;
}

static inline int isAligned16(const void* p) {
    return ((uintptr_t)p & 15) == 0;
}

// Recursive exclusive scan of data[0..n), in place. `scratch` holds at
// least scratchIntsFor(n) ints. Kernel launches made here are listed in
// the header comment; launches on the same (default) stream run in order,
// so no explicit synchronization is needed between levels.
static void scan_level(int* data, int n, int* scratch)
{
    const int vec = isAligned16(data);

    if (n <= SCAN_TILE) {
        // Base case: 1 block x 256 threads scans up to 1024 elements.
        scan_tiles_kernel<<<1, SCAN_BLOCK>>>(data, n, nullptr, vec);
        cudaCheckLaunch();
        return;
    }

    const int numTiles = numTilesFor(n);          // blocks for this level
    int* tileSums = scratch;                      // numTiles ints (16B aligned)
    int* deeper   = scratch + align4(numTiles);   // scratch for the next level

    // (a) numTiles blocks x 256 threads: tile totals.
    reduce_tiles_kernel<<<numTiles, SCAN_BLOCK>>>(data, n, tileSums, vec);
    cudaCheckLaunch();

    // (b) exclusive scan of the numTiles tile totals (recursion).
    scan_level(tileSums, numTiles, deeper);

    // (c) numTiles blocks x 256 threads: scan each tile + its offset.
    scan_tiles_kernel<<<numTiles, SCAN_BLOCK>>>(data, n, tileSums, vec);
    cudaCheckLaunch();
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
//
// Launch count for N = 40,000,000 (computed by scan_level):
//   level 0: n = 40,000,000 -> T0 = ceil(n/1024) = 39,063 tiles
//   level 1: n = 39,063     -> T1 = ceil(n/1024) = 39 tiles
//   level 2: n = 39 <= 1024 -> base case
//   1. reduce_tiles_kernel <<<39063, 256>>>   10,000,128 threads
//   2. reduce_tiles_kernel <<<39,    256>>>        9,984 threads
//   3. scan_tiles_kernel   <<<1,     256>>>          256 threads
//   4. scan_tiles_kernel   <<<39,    256>>>        9,984 threads
//   5. scan_tiles_kernel   <<<39063, 256>>>   10,000,128 threads
//   = 5 kernel launches, no memsets.
void exclusive_scan(int* input, int N, int* result)
{
    // In-place scan on `result` (the harness already copied input into
    // result, and `input` may alias `result` when called from
    // find_repeats), so `input` is not read here.
    (void)input;
    if (N <= 0) return;

    // Lazily grow the cached scratch buffer for the tile sums.
    size_t need = scratchIntsFor(N);
    if (need > g_scratchInts) {
        if (g_scratch) cudaCheckError(cudaFree(g_scratch));
        cudaCheckError(cudaMalloc((void**)&g_scratch, sizeof(int) * need));
        g_scratchInts = need;
    }

    scan_level(result, N, g_scratch);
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
// Launched with `length` threads (one per flag). The new exclusive_scan
// never touches indices >= length (virtual zero padding), so the padded
// region of the flag buffer no longer needs to be written. A[i+1] is only
// read when i+1 < length, so we never read past the valid input.
__global__ void flag_repeats_kernel(const int* A, int length, int* flags)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= length) return;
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
    // to honour the exclusive_scan allocation contract).
    int* device_scan = nullptr;
    cudaCheckError(cudaMalloc((void**)&device_scan, sizeof(int) * rounded));

    // 1) Flag kernel: `length` threads total, THREADS_PER_BLOCK per block.
    flag_repeats_kernel<<<numBlocksFor(length), THREADS_PER_BLOCK>>>(device_input, length, device_scan);
    cudaCheckLaunch();

    // 2) In-place exclusive scan of the flags (the fast hierarchical scan).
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
