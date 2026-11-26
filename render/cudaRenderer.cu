#include <string>
#include <algorithm>
#include <math.h>
#include <stdio.h>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>
#include <driver_functions.h>

// CUB (ships with the CUDA toolkit as part of CCCL) provides the device-wide
// exclusive scan and the stable radix sort used by the binning pre-pass.
#include <cub/device/device_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <climits>

#include "cudaRenderer.h"
#include "image.h"
#include "noise.h"
#include "sceneLoader.h"
#include "util.h"

#include <stdlib.h>

// error-check wrapper for CUDA API calls
#define cudaCheckError(ans) { cudaAssert((ans), __FILE__, __LINE__); }
inline void cudaAssert(cudaError_t code, const char* file, int line) {
    if (code != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s at %s:%d\n", cudaGetErrorString(code), file, line);
        exit(code);
    }
}

////////////////////////////////////////////////////////////////////////////////////////
// Putting all the cuda kernels here
///////////////////////////////////////////////////////////////////////////////////////

struct GlobalConstants {

    SceneName sceneName;

    int numCircles;
    float* position;
    float* velocity;
    float* color;
    float* radius;

    int imageWidth;
    int imageHeight;
    float* imageData;
};

// Global variable that is in scope, but read-only, for all cuda
// kernels.  The __constant__ modifier designates this variable will
// be stored in special "constant" memory on the GPU. (we didn't talk
// about this type of memory in class, but constant memory is a fast
// place to put read-only variables).
__constant__ GlobalConstants cuConstRendererParams;

// read-only lookup tables used to quickly compute noise (needed by
// advanceAnimation for the snowflake scene)
__constant__ int    cuConstNoiseYPermutationTable[256];
__constant__ int    cuConstNoiseXPermutationTable[256];
__constant__ float  cuConstNoise1DValueTable[256];

// color ramp table needed for the color ramp lookup shader
#define COLOR_MAP_SIZE 5
__constant__ float  cuConstColorRamp[COLOR_MAP_SIZE][3];


// including parts of the CUDA code from external files to keep this
// file simpler and to seperate code that should not be modified
#include "noiseCuda.cu_inl"
#include "lookupColor.cu_inl"


// kernelClearImageSnowflake -- (CUDA device code)
//
// Clear the image, setting the image to the white-gray gradation that
// is used in the snowflake image
__global__ void kernelClearImageSnowflake() {

    int imageX = blockIdx.x * blockDim.x + threadIdx.x;
    int imageY = blockIdx.y * blockDim.y + threadIdx.y;

    int width = cuConstRendererParams.imageWidth;
    int height = cuConstRendererParams.imageHeight;

    if (imageX >= width || imageY >= height)
        return;

    int offset = 4 * (imageY * width + imageX);
    float shade = .4f + .45f * static_cast<float>(height-imageY) / height;
    float4 value = make_float4(shade, shade, shade, 1.f);

    // write to global memory: As an optimization, I use a float4
    // store, that results in more efficient code than if I coded this
    // up as four seperate fp32 stores.
    *(float4*)(&cuConstRendererParams.imageData[offset]) = value;
}

// kernelClearImage --  (CUDA device code)
//
// Clear the image, setting all pixels to the specified color rgba
__global__ void kernelClearImage(float r, float g, float b, float a) {

    int imageX = blockIdx.x * blockDim.x + threadIdx.x;
    int imageY = blockIdx.y * blockDim.y + threadIdx.y;

    int width = cuConstRendererParams.imageWidth;
    int height = cuConstRendererParams.imageHeight;

    if (imageX >= width || imageY >= height)
        return;

    int offset = 4 * (imageY * width + imageX);
    float4 value = make_float4(r, g, b, a);

    // write to global memory: As an optimization, I use a float4
    // store, that results in more efficient code than if I coded this
    // up as four seperate fp32 stores.
    *(float4*)(&cuConstRendererParams.imageData[offset]) = value;
}

// kernelAdvanceFireWorks
// 
// Update the position of the fireworks (if circle is firework)
__global__ void kernelAdvanceFireWorks() {
    const float dt = 1.f / 60.f;
    const float pi = 3.14159;
    const float maxDist = 0.25f;

    float* velocity = cuConstRendererParams.velocity;
    float* position = cuConstRendererParams.position;
    float* radius = cuConstRendererParams.radius;

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= cuConstRendererParams.numCircles)
        return;

    if (0 <= index && index < NUM_FIREWORKS) { // firework center; no update 
        return;
    }

    // determine the fire-work center/spark indices
    int fIdx = (index - NUM_FIREWORKS) / NUM_SPARKS;
    int sfIdx = (index - NUM_FIREWORKS) % NUM_SPARKS;

    int index3i = 3 * fIdx;
    int sIdx = NUM_FIREWORKS + fIdx * NUM_SPARKS + sfIdx;
    int index3j = 3 * sIdx;

    float cx = position[index3i];
    float cy = position[index3i+1];

    // update position
    position[index3j] += velocity[index3j] * dt;
    position[index3j+1] += velocity[index3j+1] * dt;

    // fire-work sparks
    float sx = position[index3j];
    float sy = position[index3j+1];

    // compute vector from firework-spark
    float cxsx = sx - cx;
    float cysy = sy - cy;

    // compute distance from fire-work 
    float dist = sqrt(cxsx * cxsx + cysy * cysy);
    if (dist > maxDist) { // restore to starting position 
        // random starting position on fire-work's rim
        float angle = (sfIdx * 2 * pi)/NUM_SPARKS;
        float sinA = sin(angle);
        float cosA = cos(angle);
        float x = cosA * radius[fIdx];
        float y = sinA * radius[fIdx];

        position[index3j] = position[index3i] + x;
        position[index3j+1] = position[index3i+1] + y;
        position[index3j+2] = 0.0f;

        // travel scaled unit length 
        velocity[index3j] = cosA/5.0;
        velocity[index3j+1] = sinA/5.0;
        velocity[index3j+2] = 0.0f;
    }
}

// kernelAdvanceHypnosis   
//
// Update the radius/color of the circles
__global__ void kernelAdvanceHypnosis() { 
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= cuConstRendererParams.numCircles) 
        return; 

    float* radius = cuConstRendererParams.radius; 

    float cutOff = 0.5f;
    // place circle back in center after reaching threshold radisus 
    if (radius[index] > cutOff) { 
        radius[index] = 0.02f; 
    } else { 
        radius[index] += 0.01f; 
    }   
}   


// kernelAdvanceBouncingBalls
// 
// Update the positino of the balls
__global__ void kernelAdvanceBouncingBalls() { 
    const float dt = 1.f / 60.f;
    const float kGravity = -2.8f; // sorry Newton
    const float kDragCoeff = -0.8f;
    const float epsilon = 0.001f;

    int index = blockIdx.x * blockDim.x + threadIdx.x; 
   
    if (index >= cuConstRendererParams.numCircles) 
        return; 

    float* velocity = cuConstRendererParams.velocity; 
    float* position = cuConstRendererParams.position; 

    int index3 = 3 * index;
    // reverse velocity if center position < 0
    float oldVelocity = velocity[index3+1];
    float oldPosition = position[index3+1];

    if (oldVelocity == 0.f && oldPosition == 0.f) { // stop-condition 
        return;
    }

    if (position[index3+1] < 0 && oldVelocity < 0.f) { // bounce ball 
        velocity[index3+1] *= kDragCoeff;
    }

    // update velocity: v = u + at (only along y-axis)
    velocity[index3+1] += kGravity * dt;

    // update positions (only along y-axis)
    position[index3+1] += velocity[index3+1] * dt;

    if (fabsf(velocity[index3+1] - oldVelocity) < epsilon
        && oldPosition < 0.0f
        && fabsf(position[index3+1]-oldPosition) < epsilon) { // stop ball 
        velocity[index3+1] = 0.f;
        position[index3+1] = 0.f;
    }
}

// kernelAdvanceSnowflake -- (CUDA device code)
//
// move the snowflake animation forward one time step.  Updates circle
// positions and velocities.  Note how the position of the snowflake
// is reset if it moves off the left, right, or bottom of the screen.
__global__ void kernelAdvanceSnowflake() {

    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= cuConstRendererParams.numCircles)
        return;

    const float dt = 1.f / 60.f;
    const float kGravity = -1.8f; // sorry Newton
    const float kDragCoeff = 2.f;

    int index3 = 3 * index;

    float* positionPtr = &cuConstRendererParams.position[index3];
    float* velocityPtr = &cuConstRendererParams.velocity[index3];

    // loads from global memory
    float3 position = *((float3*)positionPtr);
    float3 velocity = *((float3*)velocityPtr);

    // hack to make farther circles move more slowly, giving the
    // illusion of parallax
    float forceScaling = fmin(fmax(1.f - position.z, .1f), 1.f); // clamp

    // add some noise to the motion to make the snow flutter
    float3 noiseInput;
    noiseInput.x = 10.f * position.x;
    noiseInput.y = 10.f * position.y;
    noiseInput.z = 255.f * position.z;
    float2 noiseForce = cudaVec2CellNoise(noiseInput, index);
    noiseForce.x *= 7.5f;
    noiseForce.y *= 5.f;

    // drag
    float2 dragForce;
    dragForce.x = -1.f * kDragCoeff * velocity.x;
    dragForce.y = -1.f * kDragCoeff * velocity.y;

    // update positions
    position.x += velocity.x * dt;
    position.y += velocity.y * dt;

    // update velocities
    velocity.x += forceScaling * (noiseForce.x + dragForce.y) * dt;
    velocity.y += forceScaling * (kGravity + noiseForce.y + dragForce.y) * dt;

    float radius = cuConstRendererParams.radius[index];

    // if the snowflake has moved off the left, right or bottom of
    // the screen, place it back at the top and give it a
    // pseudorandom x position and velocity.
    if ( (position.y + radius < 0.f) ||
         (position.x + radius) < -0.f ||
         (position.x - radius) > 1.f)
    {
        noiseInput.x = 255.f * position.x;
        noiseInput.y = 255.f * position.y;
        noiseInput.z = 255.f * position.z;
        noiseForce = cudaVec2CellNoise(noiseInput, index);

        position.x = .5f + .5f * noiseForce.x;
        position.y = 1.35f + radius;

        // restart from 0 vertical velocity.  Choose a
        // pseudo-random horizontal velocity.
        velocity.x = 2.f * noiseForce.y;
        velocity.y = 0.f;
    }

    // store updated positions and velocities to global memory
    *((float3*)positionPtr) = position;
    *((float3*)velocityPtr) = velocity;
}

// ===========================================================================
// Tiled renderer with a global binning pre-pass (Part 3)
//
// Why binning: the plain tiled renderer makes every tile block read and test
// all N circles (4096 tiles x 2M circles at 1024^2). Binning first builds, for
// every 16x16 tile, the list of circles whose bounding box touches that tile,
// so each tile block only reads the circles that can actually matter to it.
//
// Per frame, render() runs (for numCircles >= BIN_MIN_CIRCLES):
//
//   A  kernelBinCount      1 thread per circle: count[i] = #tiles its
//                          (conservative, image-clipped) bbox overlaps.
//   S  cub ExclusiveSum    offset[i] = sum_{k<i} count[k]; offset[N] = P,
//                          the total number of (tile, circle) pairs. P is
//                          copied back to the host to size the next steps.
//   B  kernelBinWrite      1 thread per circle: writes its pairs
//                          (key = tileId, value = circleIdx) into slots
//                          [offset[i], offset[i]+count[i]). Because offsets are
//                          a prefix sum over circle index, the pair array is in
//                          circle-major order: all pairs of circle 0, then all
//                          of circle 1, ...
//   R  cub radix SortPairs sort pairs by tile key. LSD radix sort is STABLE, so
//                          pairs with equal key keep their input order, i.e.
//                          inside each tile the circle indices stay ascending.
//                          end_bit = ceil(log2(numTiles)) -> fewer passes.
//   C  kernelTileRanges    1 thread per sorted pair: thread j is the first pair
//                          of its tile if key[j] != key[j-1] (writes
//                          tileStart[key] = j), and the last if
//                          key[j] != key[j+1] (writes tileEnd[key] = j+1).
//                          tileStart/tileEnd are memset to 0 first, so tiles
//                          with no circles get the empty range [0, 0).
//   Shade kernelRenderPixels<SNOW, true>
//                          one block per tile reads circle indices
//                          binCircle[tileStart[t] .. tileEnd[t]) in batches of
//                          256 and shades exactly like the unbinned kernel.
//
// No atomics anywhere:
//   * A and B: thread i writes only count[i] and only its own disjoint slot
//     range [offset[i], offset[i+1]) (disjoint by construction of the scan).
//   * C: a tile's start boundary (and its end boundary) is a single unique
//     position j in the sorted array, so exactly one thread writes
//     tileStart[k] and exactly one writes tileEnd[k].
//   * Shade: every pixel is owned by exactly one thread of the whole grid.
//
// Tiny scenes (rgb, rgby, pattern, hypnosis, fireworks: < BIN_MIN_CIRCLES) skip
// the pre-pass: its fixed cost (several launches plus a device->host copy of
// P) would exceed what it saves, so they use the original unbinned kernel
// (the same template with BINNED = false, i.e. identical to the old code).
// ===========================================================================

#define TILE_DIM 16
#define BLOCKSIZE (TILE_DIM * TILE_DIM)   // 256 threads == 256 circles per batch

// Scenes with fewer circles than this use the unbinned kernel
// (rgb, rgby, pattern (1217 circles), hypnosis, fireworks). Measured on the T4:
// with threshold 1024, binned pattern took 0.60 ms vs 0.48 ms ref (score 8/9),
// because the fixed pre-pass cost dominates such a small scene.
#define BIN_MIN_CIRCLES 2048

// Initial capacity of the pair buffers (grown lazily if a frame needs more).
#define INITIAL_PAIR_CAPACITY (16u * 1024u * 1024u)

typedef unsigned int uint;
typedef unsigned long long u64;           // counts/offsets: P cannot overflow
#include "circleBoxTest.cu_inl"

// ---------------------------------------------------------------------------
// circleTileBBox -- conservative tile bounding box of circle i, clipped to the
// image. Returns false if the circle cannot touch any pixel center.
//
// Pixel px (center (px+0.5)/W) can only be covered if
//     (cx - r) * W - 0.5 <= px <= (cx + r) * W - 0.5.
// We use the looser integer bounds floor((cx-r)*W) .. floor((cx+r)*W), which
// keep ~half a pixel of slack on each side; together with the slightly padded
// radius this absorbs any float rounding, so a circle is never dropped from a
// tile it really contributes to (over-inclusion is harmless: the shading
// kernel re-tests and the per-pixel test rejects it).
// Computing in float and clamping BEFORE converting to int avoids integer
// overflow for circles far off screen. The negated comparisons also reject NaN.
// ---------------------------------------------------------------------------
__device__ __inline__ bool
circleTileBBox(int i, int& tx0, int& tx1, int& ty0, int& ty1) {
    const int width  = cuConstRendererParams.imageWidth;
    const int height = cuConstRendererParams.imageHeight;

    const float3 p = *(const float3*)(&cuConstRendererParams.position[3 * i]);
    const float  r = cuConstRendererParams.radius[i] * 1.0001f + 1e-6f;

    const float fx0 = floorf((p.x - r) * static_cast<float>(width));
    const float fx1 = floorf((p.x + r) * static_cast<float>(width));
    const float fy0 = floorf((p.y - r) * static_cast<float>(height));
    const float fy1 = floorf((p.y + r) * static_cast<float>(height));

    const float maxX = static_cast<float>(width  - 1);
    const float maxY = static_cast<float>(height - 1);

    if (!(fx1 >= 0.f && fx0 <= maxX && fy1 >= 0.f && fy0 <= maxY))
        return false;   // entirely off screen (or NaN)

    const int px0 = static_cast<int>(fmaxf(fx0, 0.f));
    const int px1 = static_cast<int>(fminf(fx1, maxX));
    const int py0 = static_cast<int>(fmaxf(fy0, 0.f));
    const int py1 = static_cast<int>(fminf(fy1, maxY));

    tx0 = px0 / TILE_DIM;  tx1 = px1 / TILE_DIM;
    ty0 = py0 / TILE_DIM;  ty1 = py1 / TILE_DIM;
    return true;
}

// Kernel A: thread i owns circle i and writes only count[i].
__global__ void kernelBinCount(u64* count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cuConstRendererParams.numCircles)
        return;
    int tx0, tx1, ty0, ty1;
    u64 c = 0;
    if (circleTileBBox(i, tx0, tx1, ty0, ty1))
        c = static_cast<u64>(tx1 - tx0 + 1) * static_cast<u64>(ty1 - ty0 + 1);
    count[i] = c;
}

// Kernel B: thread i owns circle i and writes only the pair slots
// [offset[i], offset[i] + count[i]) -- disjoint from every other circle's.
// The bbox is recomputed with the same function, so it yields exactly
// count[i] pairs.
__global__ void kernelBinWrite(const u64* offset, uint* keys, uint* vals, int tilesX) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cuConstRendererParams.numCircles)
        return;
    int tx0, tx1, ty0, ty1;
    if (!circleTileBBox(i, tx0, tx1, ty0, ty1))
        return;
    u64 o = offset[i];
    for (int ty = ty0; ty <= ty1; ty++) {
        for (int tx = tx0; tx <= tx1; tx++) {
            keys[o] = static_cast<uint>(ty * tilesX + tx);
            vals[o] = static_cast<uint>(i);
            o++;
        }
    }
}

// Kernel C: thread j owns sorted pair j. Writes tileStart/tileEnd only at
// the (unique) boundaries of a run of equal keys, so no two threads ever
// write the same entry.
__global__ void kernelTileRanges(const uint* keys, int numPairs,
                                 uint* tileStart, uint* tileEnd) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= numPairs)
        return;
    const uint k = keys[j];
    if (j == 0 || keys[j - 1] != k)
        tileStart[k] = static_cast<uint>(j);
    if (j == numPairs - 1 || keys[j + 1] != k)
        tileEnd[k] = static_cast<uint>(j + 1);
}

// ---------------------------------------------------------------------------
// kernelRenderPixels -- (CUDA device code)
//
// What a block owns : one TILE_DIM x TILE_DIM (16x16) tile of pixels; tile id
//                     = blockIdx.y * gridDim.x + blockIdx.x, the same
//                     numbering kernel B used for the keys.
// What a thread owns: exactly one pixel of that tile (its color lives in a
//                     register for the whole frame and is written back once).
//
// Circle list of the block:
//   BINNED = false : circles 0 .. numCircles-1        (original kernel)
//   BINNED = true  : binCircle[tileStart[t] .. tileEnd[t]), which is
//                    ascending circle index thanks to the stable sort.
// The list is processed in batches of BLOCKSIZE (256) entries, front to back.
//
// Ordering: within a batch, a warp-ballot exclusive scan compacts the circles that pass
//   the exact tile-box test into a dense list *without reordering them* (the
//   slot of an entry is the number of passing entries before it). Each thread
//   walks that list front to back and batches are processed in order, so
//   every pixel receives its updates in exactly increasing circle order.
//
// Atomicity: no atomics -- a pixel is read and written by one thread only.
//
// The re-test against the exact tile box is still useful in the binned path:
//   the bin only uses the circle's square bbox, so a big circle is binned to
//   tiles near its bbox corners that it does not actually touch.
//
// SNOW selects the snowflake shading path at compile time so the scene test
// is not evaluated in the inner loop. The shading math is unchanged.
// ---------------------------------------------------------------------------
template <bool SNOW, bool BINNED>
__global__ void kernelRenderPixels(const uint* __restrict__ tileStart,
                                   const uint* __restrict__ tileEnd,
                                   const uint* __restrict__ binCircle) {

    // Shared memory (~7 KB per block):
    //   sWarpCount : number of overlapping entries found by each of 8 warps  32 B
    //   sCircle    : compacted overlapping circles, in order: (x, y, z, rad) 4 KB
    //   sColor     : per compacted circle: rgb (normal scenes), or           3 KB
    //                (maxAlpha, -, -) for the snowflake scenes
    // (An earlier version used sharedMemExclusiveScan from exclusiveScan.cu_inl
    //  over 256 flags; the warp-ballot compaction below replaced it because it
    //  needs one __syncthreads instead of ~10 and was measurably faster.)
    __shared__ uint   sWarpCount[BLOCKSIZE / 32];
    __shared__ float4 sCircle[BLOCKSIZE];
    __shared__ float3 sColor[BLOCKSIZE];

    // linear index must be y-major so that 32 consecutive indices form a warp
    // (required by the warp-ballot compaction: warp w = rows 2w and 2w+1)
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;

    const int width  = cuConstRendererParams.imageWidth;
    const int height = cuConstRendererParams.imageHeight;
    const float* position = cuConstRendererParams.position;
    const float* radius   = cuConstRendererParams.radius;
    const float* color    = cuConstRendererParams.color;

    // This block's circle list [listBegin, listEnd). Both values are the
    // same for every thread of the block, so the batch loop below (and all
    // the __syncthreads inside it) is executed uniformly by the whole block.
    int listBegin = 0;
    int listEnd   = cuConstRendererParams.numCircles;
    if (BINNED) {
        const int tileId = blockIdx.y * gridDim.x + blockIdx.x;
        listBegin = static_cast<int>(tileStart[tileId]);
        listEnd   = static_cast<int>(tileEnd[tileId]);
    }

    // pixel range of this tile, clamped for images not divisible by 16
    const int tileX0 = blockIdx.x * TILE_DIM;
    const int tileY0 = blockIdx.y * TILE_DIM;
    const int tileX1 = min(tileX0 + TILE_DIM, width);
    const int tileY1 = min(tileY0 + TILE_DIM, height);

    const int pixelX = tileX0 + threadIdx.x;
    const int pixelY = tileY0 + threadIdx.y;
    // NOTE: out-of-image threads must NOT return: they still take part in
    // loading circles, the scan and every __syncthreads below.
    const bool inImage = (pixelX < width) && (pixelY < height);

    const float invWidth  = 1.f / width;
    const float invHeight = 1.f / height;

    // Pixel center in normalized coords, computed exactly like the reference.
    const float2 pixelCenter = make_float2(invWidth  * (static_cast<float>(pixelX) + 0.5f),
                                           invHeight * (static_cast<float>(pixelY) + 0.5f));

    // Tile box in normalized coords. Using the pixel *edges* (x0 and x1)
    // gives a box that contains every pixel center of the tile, so the
    // culling test below can only over-include, never drop, a circle.
    const float boxL = invWidth  * static_cast<float>(tileX0);
    const float boxR = invWidth  * static_cast<float>(tileX1);
    const float boxB = invHeight * static_cast<float>(tileY0);
    const float boxT = invHeight * static_cast<float>(tileY1);

    // the pixel's running color is kept in a register (image already cleared)
    float4* imgPtr = NULL;
    float4 pix = make_float4(0.f, 0.f, 0.f, 0.f);
    if (inImage) {
        imgPtr = (float4*)(&cuConstRendererParams.imageData[4 * (pixelY * width + pixelX)]);
        pix = *imgPtr;
    }

    for (int batchStart = listBegin; batchStart < listEnd; batchStart += BLOCKSIZE) {

        // ---- 1. each thread loads one list entry and tests it against the tile
        const int j = batchStart + tid;
        uint flag = 0;
        int ci = 0;
        float3 p = make_float3(0.f, 0.f, 0.f);
        float rad = 0.f;
        if (j < listEnd) {
            ci = BINNED ? static_cast<int>(binCircle[j]) : j;
            p = *(const float3*)(&position[3 * ci]);
            rad = radius[ci];
            // slightly padded radius: guards against float rounding
            // differences between this test and the per-pixel test
            const float r = rad * 1.0001f + 1e-6f;
            flag = (circleInBoxConservative(p.x, p.y, r, boxL, boxR, boxT, boxB) &&
                    circleInBox(p.x, p.y, r, boxL, boxR, boxT, boxB)) ? 1u : 0u;
        }
        // ---- 2. order-preserving exclusive scan of the flags, warp-ballot style.
        // Every one of the 256 threads executes the ballot (full mask is valid).
        // Within a warp, a thread's rank = number of set flags in lower lanes;
        // across warps, warp w's offset = sum of the counts of warps 0..w-1.
        // Lower tid => lower list entry => lower circle index, so slots are
        // assigned in ascending circle order (this is what guarantees ORDER).
        const unsigned lane = tid & 31;
        const unsigned warp = tid >> 5;
        const unsigned ballot = __ballot_sync(0xffffffffu, flag);
        const unsigned rankInWarp = __popc(ballot & ((1u << lane) - 1u));
        if (lane == 0) sWarpCount[warp] = __popc(ballot);
        // SYNC 1: all 8 per-warp counts visible before anyone sums them
        __syncthreads();

        uint warpOffset = 0, count = 0;
        #pragma unroll
        for (int w = 0; w < BLOCKSIZE / 32; w++) {
            const uint c = sWarpCount[w];
            warpOffset += (w < (int)warp) ? c : 0u;
            count += c;
        }

        // ---- 3. order-preserving compaction into shared memory
        if (flag) {
            const uint slot = warpOffset + rankInWarp;
            sCircle[slot] = make_float4(p.x, p.y, p.z, rad);
            if (SNOW) {
                const float kCircleMaxAlpha = .5f;
                float maxAlpha = .6f + .4f * (1.f - p.z);
                maxAlpha = kCircleMaxAlpha * fmaxf(fminf(maxAlpha, 1.f), 0.f);
                sColor[slot] = make_float3(maxAlpha, 0.f, 0.f);
            } else {
                sColor[slot] = *(const float3*)(&color[3 * ci]);
            }
        }
        // SYNC 2: compacted list fully written before anyone shades with it
        // (this also guarantees every thread has finished reading sWarpCount)
        __syncthreads();

        // ---- 4. shade own pixel with the compacted circles, in order
        if (inImage) {
            for (uint i = 0; i < count; i++) {
                const float4 c = sCircle[i];
                const float diffX = c.x - pixelCenter.x;
                const float diffY = c.y - pixelCenter.y;
                const float pixelDist = diffX * diffX + diffY * diffY;
                const float crad = c.w;

                // circle does not contribute to this pixel
                if (pixelDist > crad * crad)
                    continue;

                float3 rgb;
                float alpha;
                if (SNOW) {
                    const float falloffScale = 4.f;
                    const float normPixelDist = sqrt(pixelDist) / crad;
                    rgb = lookupColor(normPixelDist);
                    alpha = sColor[i].x * exp(-1.f * falloffScale * normPixelDist * normPixelDist);
                } else {
                    rgb = sColor[i];
                    alpha = .5f;
                }

                const float oneMinusAlpha = 1.f - alpha;
                pix.x = alpha * rgb.x + oneMinusAlpha * pix.x;
                pix.y = alpha * rgb.y + oneMinusAlpha * pix.y;
                pix.z = alpha * rgb.z + oneMinusAlpha * pix.z;
                pix.w = alpha + pix.w;
            }
        }
        // SYNC 3: everyone finished reading sCircle/sColor before the next
        // batch overwrites them
        __syncthreads();
    }

    // single global write per pixel
    if (inImage)
        *imgPtr = pix;
}
////////////////////////////////////////////////////////////////////////////////////////

// ---------------------------------------------------------------------------
// Device buffers of the binning pre-pass. cudaRenderer.h is not modified, so
// they live at file scope (one renderer object exists per process).
//   gBinCount   [numCircles+1] u64  : kernel A output (entry N stays 0)
//   gBinOffset  [numCircles+1] u64  : exclusive scan of gBinCount; [N] = P
//   gKeysIn/gValsIn   [cap]   uint  : pairs in circle-major order (kernel B)
//   gKeysOut/gValsOut [cap]   uint  : pairs sorted by tile (radix sort)
//   gTileStart/gTileEnd [numTiles] uint : per-tile range into gValsOut
//   gTemp                            : CUB temporary storage (scan and sort)
// ---------------------------------------------------------------------------
static u64*   gBinCount    = NULL;
static u64*   gBinOffset   = NULL;
static uint*  gKeysIn      = NULL;
static uint*  gValsIn      = NULL;
static uint*  gKeysOut     = NULL;
static uint*  gValsOut     = NULL;
static size_t gPairCap     = 0;
static uint*  gTileStart   = NULL;
static uint*  gTileEnd     = NULL;
static int    gNumTilesCap = 0;
static void*  gTemp        = NULL;
static size_t gTempBytes   = 0;

static void freePairBuffers() {
    if (gKeysIn)  cudaFree(gKeysIn);
    if (gValsIn)  cudaFree(gValsIn);
    if (gKeysOut) cudaFree(gKeysOut);
    if (gValsOut) cudaFree(gValsOut);
    gKeysIn = gValsIn = gKeysOut = gValsOut = NULL;
    gPairCap = 0;
}

static void ensurePairCapacity(size_t numPairs) {
    if (numPairs <= gPairCap)
        return;
    // first allocation: at least INITIAL_PAIR_CAPACITY; regrowth: +25%
    // headroom so an animated scene does not reallocate every frame
    size_t cap = (gPairCap == 0) ? numPairs : numPairs + numPairs / 4;
    if (cap < INITIAL_PAIR_CAPACITY) cap = INITIAL_PAIR_CAPACITY;
    if (cap > static_cast<size_t>(INT_MAX)) cap = static_cast<size_t>(INT_MAX);
    freePairBuffers();   // contents need not survive: pairs are rebuilt each frame
    cudaCheckError(cudaMalloc(&gKeysIn,  sizeof(uint) * cap));
    cudaCheckError(cudaMalloc(&gValsIn,  sizeof(uint) * cap));
    cudaCheckError(cudaMalloc(&gKeysOut, sizeof(uint) * cap));
    cudaCheckError(cudaMalloc(&gValsOut, sizeof(uint) * cap));
    gPairCap = cap;
}

static void ensureTileCapacity(int numTiles) {
    if (numTiles <= gNumTilesCap)
        return;
    if (gTileStart) cudaFree(gTileStart);
    if (gTileEnd)   cudaFree(gTileEnd);
    cudaCheckError(cudaMalloc(&gTileStart, sizeof(uint) * numTiles));
    cudaCheckError(cudaMalloc(&gTileEnd,   sizeof(uint) * numTiles));
    gNumTilesCap = numTiles;
}

static void ensureTempCapacity(size_t bytes) {
    if (bytes <= gTempBytes)
        return;
    if (gTemp) cudaFree(gTemp);
    cudaCheckError(cudaMalloc(&gTemp, bytes));
    gTempBytes = bytes;
}

static void freeBinningBuffers() {
    freePairBuffers();
    if (gBinCount)  cudaFree(gBinCount);
    if (gBinOffset) cudaFree(gBinOffset);
    if (gTileStart) cudaFree(gTileStart);
    if (gTileEnd)   cudaFree(gTileEnd);
    if (gTemp)      cudaFree(gTemp);
    gBinCount = gBinOffset = NULL;
    gTileStart = gTileEnd = NULL;
    gTemp = NULL;
    gNumTilesCap = 0;
    gTempBytes = 0;
}


CudaRenderer::CudaRenderer() {
    image = NULL;

    numCircles = 0;
    position = NULL;
    velocity = NULL;
    color = NULL;
    radius = NULL;

    cudaDevicePosition = NULL;
    cudaDeviceVelocity = NULL;
    cudaDeviceColor = NULL;
    cudaDeviceRadius = NULL;
    cudaDeviceImageData = NULL;
}

CudaRenderer::~CudaRenderer() {

    if (image) {
        delete image;
    }

    if (position) {
        delete [] position;
        delete [] velocity;
        delete [] color;
        delete [] radius;
    }

    if (cudaDevicePosition) {
        cudaFree(cudaDevicePosition);
        cudaFree(cudaDeviceVelocity);
        cudaFree(cudaDeviceColor);
        cudaFree(cudaDeviceRadius);
        cudaFree(cudaDeviceImageData);
    }

    freeBinningBuffers();
}

const Image*
CudaRenderer::getImage() {

    // need to copy contents of the rendered image from device memory
    // before we expose the Image object to the caller

    printf("Copying image data from device\n");

    cudaMemcpy(image->data,
               cudaDeviceImageData,
               sizeof(float) * 4 * image->width * image->height,
               cudaMemcpyDeviceToHost);

    return image;
}

void
CudaRenderer::loadScene(SceneName scene, int seed) {
    sceneName = scene;
    loadCircleScene(sceneName, numCircles, position, velocity, color, radius, seed);
}

void
CudaRenderer::setup() {

    int deviceCount = 0;
    std::string name;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);

    printf("---------------------------------------------------------\n");
    printf("Initializing CUDA for CudaRenderer\n");
    printf("Found %d CUDA devices\n", deviceCount);

    for (int i=0; i<deviceCount; i++) {
        cudaDeviceProp deviceProps;
        cudaGetDeviceProperties(&deviceProps, i);
        name = deviceProps.name;

        printf("Device %d: %s\n", i, deviceProps.name);
        printf("   SMs:        %d\n", deviceProps.multiProcessorCount);
        printf("   Global mem: %.0f MB\n", static_cast<float>(deviceProps.totalGlobalMem) / (1024 * 1024));
        printf("   CUDA Cap:   %d.%d\n", deviceProps.major, deviceProps.minor);
    }
    printf("---------------------------------------------------------\n");
    
    // By this time the scene should be loaded.  Now copy all the key
    // data structures into device memory so they are accessible to
    // CUDA kernels
    //
    // See the CUDA Programmer's Guide for descriptions of
    // cudaMalloc and cudaMemcpy

    cudaCheckError(cudaMalloc(&cudaDevicePosition, sizeof(float) * 3 * numCircles));
    cudaCheckError(cudaMalloc(&cudaDeviceVelocity, sizeof(float) * 3 * numCircles));
    cudaCheckError(cudaMalloc(&cudaDeviceColor, sizeof(float) * 3 * numCircles));
    cudaCheckError(cudaMalloc(&cudaDeviceRadius, sizeof(float) * numCircles));
    cudaCheckError(cudaMalloc(&cudaDeviceImageData, sizeof(float) * 4 * image->width * image->height));

    cudaMemcpy(cudaDevicePosition, position, sizeof(float) * 3 * numCircles, cudaMemcpyHostToDevice);
    cudaMemcpy(cudaDeviceVelocity, velocity, sizeof(float) * 3 * numCircles, cudaMemcpyHostToDevice);
    cudaMemcpy(cudaDeviceColor, color, sizeof(float) * 3 * numCircles, cudaMemcpyHostToDevice);
    cudaMemcpy(cudaDeviceRadius, radius, sizeof(float) * numCircles, cudaMemcpyHostToDevice);

    // Initialize parameters in constant memory.  We didn't talk about
    // constant memory in class, but the use of read-only constant
    // memory here is an optimization over just sticking these values
    // in device global memory.  NVIDIA GPUs have a few special tricks
    // for optimizing access to constant memory.  Using global memory
    // here would have worked just as well.  See the Programmer's
    // Guide for more information about constant memory.

    GlobalConstants params;
    params.sceneName = sceneName;
    params.numCircles = numCircles;
    params.imageWidth = image->width;
    params.imageHeight = image->height;
    params.position = cudaDevicePosition;
    params.velocity = cudaDeviceVelocity;
    params.color = cudaDeviceColor;
    params.radius = cudaDeviceRadius;
    params.imageData = cudaDeviceImageData;

    cudaMemcpyToSymbol(cuConstRendererParams, &params, sizeof(GlobalConstants));

    // also need to copy over the noise lookup tables, so we can
    // implement noise on the GPU
    int* permX;
    int* permY;
    float* value1D;
    getNoiseTables(&permX, &permY, &value1D);
    cudaMemcpyToSymbol(cuConstNoiseXPermutationTable, permX, sizeof(int) * 256);
    cudaMemcpyToSymbol(cuConstNoiseYPermutationTable, permY, sizeof(int) * 256);
    cudaMemcpyToSymbol(cuConstNoise1DValueTable, value1D, sizeof(float) * 256);

    // last, copy over the color table that's used by the shading
    // function for circles in the snowflake demo

    float lookupTable[COLOR_MAP_SIZE][3] = {
        {1.f, 1.f, 1.f},
        {1.f, 1.f, 1.f},
        {.8f, .9f, 1.f},
        {.8f, .9f, 1.f},
        {.8f, 0.8f, 1.f},
    };

    cudaMemcpyToSymbol(cuConstColorRamp, lookupTable, sizeof(float) * 3 * COLOR_MAP_SIZE);

    // ---- binning buffers (only needed when the binned path will be used).
    // Allocated here so that no cudaMalloc happens inside the timed render()
    // unless a frame needs more pairs than the current capacity.
    if (numCircles >= BIN_MIN_CIRCLES) {
        cudaCheckError(cudaMalloc(&gBinCount,  sizeof(u64) * (numCircles + 1)));
        cudaCheckError(cudaMalloc(&gBinOffset, sizeof(u64) * (numCircles + 1)));
        // kernel A never writes entry [numCircles]; it stays 0 so that the
        // scan's last output gBinOffset[numCircles] is the total P
        cudaCheckError(cudaMemset(gBinCount, 0, sizeof(u64) * (numCircles + 1)));

        const int tilesX = (image->width  + TILE_DIM - 1) / TILE_DIM;
        const int tilesY = (image->height + TILE_DIM - 1) / TILE_DIM;
        ensureTileCapacity(tilesX * tilesY);
        ensurePairCapacity(INITIAL_PAIR_CAPACITY);

        // pre-size CUB temp storage for the scan and for a full-capacity sort
        size_t scanBytes = 0, sortBytes = 0;
        cudaCheckError(cub::DeviceScan::ExclusiveSum(
            NULL, scanBytes, gBinCount, gBinOffset, numCircles + 1));
        cudaCheckError(cub::DeviceRadixSort::SortPairs(
            NULL, sortBytes, gKeysIn, gKeysOut, gValsIn, gValsOut,
            static_cast<int>(gPairCap), 0, static_cast<int>(sizeof(uint) * 8),
            (cudaStream_t)0));
        ensureTempCapacity(scanBytes > sortBytes ? scanBytes : sortBytes);
    }
}


// allocOutputImage --
//
// Allocate buffer the renderer will render into.  Check status of
// image first to avoid memory leak.
void
CudaRenderer::allocOutputImage(int width, int height) {

    if (image)
        delete image;
    image = new Image(width, height);
}

// clearImage --
//
// Clear's the renderer's target image.  The state of the image after
// the clear depends on the scene being rendered.
void
CudaRenderer::clearImage() {

    // 256 threads per block is a healthy number
    dim3 blockDim(16, 16, 1);
    dim3 gridDim(
        (image->width + blockDim.x - 1) / blockDim.x,
        (image->height + blockDim.y - 1) / blockDim.y);

    if (sceneName == SNOWFLAKES || sceneName == SNOWFLAKES_SINGLE_FRAME) {
        kernelClearImageSnowflake<<<gridDim, blockDim>>>();
    } else {
        kernelClearImage<<<gridDim, blockDim>>>(1.f, 1.f, 1.f, 1.f);
    }
    cudaDeviceSynchronize();
}

// advanceAnimation --
//
// Advance the simulation one time step.  Updates all circle positions
// and velocities
void
CudaRenderer::advanceAnimation() {
     // 256 threads per block is a healthy number
    dim3 blockDim(256, 1);
    dim3 gridDim((numCircles + blockDim.x - 1) / blockDim.x);

    // only the snowflake scene has animation
    if (sceneName == SNOWFLAKES) {
        kernelAdvanceSnowflake<<<gridDim, blockDim>>>();
    } else if (sceneName == BOUNCING_BALLS) {
        kernelAdvanceBouncingBalls<<<gridDim, blockDim>>>();
    } else if (sceneName == HYPNOSIS) {
        kernelAdvanceHypnosis<<<gridDim, blockDim>>>();
    } else if (sceneName == FIREWORKS) { 
        kernelAdvanceFireWorks<<<gridDim, blockDim>>>(); 
    }
    cudaDeviceSynchronize();
}


void
CudaRenderer::render() {

    // one 16x16 thread block per 16x16 pixel tile, one thread per pixel
    const int tilesX = (image->width  + TILE_DIM - 1) / TILE_DIM;
    const int tilesY = (image->height + TILE_DIM - 1) / TILE_DIM;
    const int numTiles = tilesX * tilesY;
    dim3 blockDim(TILE_DIM, TILE_DIM, 1);
    dim3 gridDim(tilesX, tilesY);

    const bool snow = (sceneName == SNOWFLAKES || sceneName == SNOWFLAKES_SINGLE_FRAME);

    // ---------------- small scenes: original unbinned renderer -------------
    if (numCircles < BIN_MIN_CIRCLES || gBinCount == NULL) {
        if (snow) {
            kernelRenderPixels<true,  false><<<gridDim, blockDim>>>(NULL, NULL, NULL);
        } else {
            kernelRenderPixels<false, false><<<gridDim, blockDim>>>(NULL, NULL, NULL);
        }
        cudaCheckError(cudaGetLastError());
        cudaCheckError(cudaDeviceSynchronize());
        return;
    }

    // ---------------- binning pre-pass --------------------------------------
    // (all launches go to the default stream, so each step sees the results
    //  of the previous one without explicit synchronisation)
    ensureTileCapacity(numTiles);   // no-op unless the image grew after setup

    const int threads = 256;
    const int circleBlocks = (numCircles + threads - 1) / threads;

    // A: per-circle tile counts
    kernelBinCount<<<circleBlocks, threads>>>(gBinCount);
    cudaCheckError(cudaGetLastError());

    // S: exclusive scan over numCircles+1 entries -> gBinOffset[N] = P
    size_t scanBytes = 0;
    cudaCheckError(cub::DeviceScan::ExclusiveSum(
        NULL, scanBytes, gBinCount, gBinOffset, numCircles + 1));
    ensureTempCapacity(scanBytes);
    cudaCheckError(cub::DeviceScan::ExclusiveSum(
        gTemp, scanBytes, gBinCount, gBinOffset, numCircles + 1));

    // read back the total number of (tile, circle) pairs (synchronises)
    u64 totalPairs = 0;
    cudaCheckError(cudaMemcpy(&totalPairs, gBinOffset + numCircles, sizeof(u64),
                              cudaMemcpyDeviceToHost));
    if (totalPairs > static_cast<u64>(INT_MAX)) {
        fprintf(stderr, "binning: %llu pairs exceeds supported maximum\n", totalPairs);
        exit(1);
    }
    const int P = static_cast<int>(totalPairs);

    // every tile starts with the empty range [0, 0)
    cudaCheckError(cudaMemset(gTileStart, 0, sizeof(uint) * numTiles));
    cudaCheckError(cudaMemset(gTileEnd,   0, sizeof(uint) * numTiles));

    if (P > 0) {
        ensurePairCapacity(static_cast<size_t>(P));   // grows only if needed

        // B: write pairs in circle-major order
        kernelBinWrite<<<circleBlocks, threads>>>(gBinOffset, gKeysIn, gValsIn, tilesX);
        cudaCheckError(cudaGetLastError());

        // R: stable radix sort on the tile key, only the bits that can be set
        int endBit = 1;
        while ((1 << endBit) < numTiles) endBit++;
        size_t sortBytes = 0;
        cudaCheckError(cub::DeviceRadixSort::SortPairs(
            NULL, sortBytes, gKeysIn, gKeysOut, gValsIn, gValsOut,
            P, 0, endBit, (cudaStream_t)0));
        ensureTempCapacity(sortBytes);
        cudaCheckError(cub::DeviceRadixSort::SortPairs(
            gTemp, sortBytes, gKeysIn, gKeysOut, gValsIn, gValsOut,
            P, 0, endBit, (cudaStream_t)0));

        // C: per-tile [start, end) ranges into the sorted arrays
        kernelTileRanges<<<(P + threads - 1) / threads, threads>>>(
            gKeysOut, P, gTileStart, gTileEnd);
        cudaCheckError(cudaGetLastError());
    }

    // ---------------- shading ----------------------------------------------
    if (snow) {
        kernelRenderPixels<true,  true><<<gridDim, blockDim>>>(gTileStart, gTileEnd, gValsOut);
    } else {
        kernelRenderPixels<false, true><<<gridDim, blockDim>>>(gTileStart, gTileEnd, gValsOut);
    }
    cudaCheckError(cudaGetLastError());
    cudaCheckError(cudaDeviceSynchronize());
}
