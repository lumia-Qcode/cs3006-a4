#ifndef __PARALLEL_CPU_RENDERER_H__
#define __PARALLEL_CPU_RENDERER_H__

// Parallel CPU-only circle renderer (CS149 asst3 extra credit).
//
// Implements the same CircleRenderer interface as RefRenderer, and produces
// the same image, but uses every core (OpenMP) and the SIMD units (AVX2
// intrinsics, with a `#pragma omp simd` fallback) of the machine:
//
//   1. Binning   : circles -> 32x32 pixel tiles, in parallel over circle
//                  chunks, with a count / prefix-sum / scatter scheme that
//                  keeps every tile's circle list in increasing circle order.
//   2. Shading   : one tile per task (dynamic schedule).  A tile is owned by
//                  exactly one thread, so the read-modify-write blend needs no
//                  atomics, and circles are applied in list (= input) order.
//                  Pixels of a tile row are shaded 8 at a time in SIMD lanes.

#include <vector>

#include "circleRenderer.h"

// A circle's render data copied into a tile bin.  Shading then streams
// through each bin sequentially, not gathering from the global circle
// arrays at random (which costs a cache miss per circle on rand1M/micro2M).
struct alignas(32) BinnedCircle {
    float px, py, pz, rad;
    float r, g, b;
    int   id;
};

class ParallelCpuRenderer : public CircleRenderer {

public:
    static const int TILE = 32;       // tile edge in pixels
    static const int VEC  = 8;        // SIMD chunk width (8 floats = 1 AVX2 reg)

    ParallelCpuRenderer();
    virtual ~ParallelCpuRenderer();

    const Image* getImage();
    void setup();
    void loadScene(SceneName name, int seed = 0);
    void allocOutputImage(int width, int height);
    void clearImage();
    void advanceAnimation();
    void render();

private:
    Image* image;
    SceneName sceneName;

    int numCircles;
    float* position;
    float* velocity;
    float* color;
    float* radius;

    // Binning data structures (reused across frames to avoid reallocation).
    int numTilesX, numTilesY, numTiles;
    std::vector<int> threadCounts;    // [thread][tile] count, then write cursor
    std::vector<int> tileStart;       // CSR offsets, size numTiles + 1
    std::vector<BinnedCircle> tileCircles;  // CSR payload: circles per tile

    bool isSnowScene() const {
        return sceneName == SNOWFLAKES || sceneName == SNOWFLAKES_SINGLE_FRAME;
    }

    // Pixel-space bounding box of a circle, computed exactly like RefRenderer.
    void circleScreenBox(float px, float py, float rad,
                         int& x0, int& x1, int& y0, int& y1) const;

    // Calls fn(tileIndex) for every tile that circle c may touch.
    template <typename Fn> void forEachTileOfCircle(int c, Fn fn) const;

    void binCircles();
    void shadeTile(int tileIndex);
};

#endif
