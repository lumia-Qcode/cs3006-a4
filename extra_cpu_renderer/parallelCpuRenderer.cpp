// Parallel CPU circle renderer: OpenMP across tiles + SIMD across pixels.
// See parallelCpuRenderer.h and README.md for the design overview.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <omp.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "parallelCpuRenderer.h"
#include "image.h"
#include "noise.h"
#include "sceneLoader.h"
#include "util.h"

ParallelCpuRenderer::ParallelCpuRenderer()
    : image(nullptr), sceneName(CIRCLE_RGB), numCircles(0),
      position(nullptr), velocity(nullptr), color(nullptr), radius(nullptr),
      numTilesX(0), numTilesY(0), numTiles(0) {}

ParallelCpuRenderer::~ParallelCpuRenderer() {
    delete image;
    delete[] position;
    delete[] velocity;
    delete[] color;
    delete[] radius;
}

const Image* ParallelCpuRenderer::getImage() { return image; }

void ParallelCpuRenderer::setup() {}

void ParallelCpuRenderer::loadScene(SceneName scene, int seed) {
    sceneName = scene;
    loadCircleScene(sceneName, numCircles, position, velocity, color, radius, seed);
}

void ParallelCpuRenderer::allocOutputImage(int width, int height) {
    delete image;
    image = new Image(width, height);
    numTilesX = (width + TILE - 1) / TILE;
    numTilesY = (height + TILE - 1) / TILE;
    numTiles = numTilesX * numTilesY;
}

// Same result as RefRenderer::clearImage, parallel over rows.
void ParallelCpuRenderer::clearImage() {
    const int W = image->width, H = image->height;
    const bool snow = isSnowScene();
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < H; j++) {
        float* ptr = image->data + 4 * (size_t)j * W;
        float shade = snow ? .4f + .45f * static_cast<float>(H - j) / H : 1.f;
        for (int i = 0; i < W; i++) {
            ptr[0] = ptr[1] = ptr[2] = shade;
            ptr[3] = 1.f;
            ptr += 4;
        }
    }
}

// Physics identical to RefRenderer::advanceAnimation.  Every circle updates
// independently (vec2CellNoise is a pure table lookup), so the per-circle
// loops are parallel; fireworks is tiny (315 circles) and stays serial.
void ParallelCpuRenderer::advanceAnimation() {

    if (sceneName == SNOWFLAKES) {
        const float dt = 1.f / 60.f;
        const float kGravity = -1.8f;
        const float kDragCoeff = 2.f;

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < numCircles; i++) {
            int index3 = 3 * i;
            float forceScaling = CLAMP(1.f - position[index3+2], .1f, 1.f);

            float noiseInput[3];
            float noiseForce[2];
            noiseInput[0] = 10.f * position[index3];
            noiseInput[1] = 10.f * position[index3+1];
            noiseInput[2] = 255.f * position[index3+2];
            vec2CellNoise(noiseInput, noiseForce, i);
            noiseForce[0] *= 7.5f;
            noiseForce[1] *= 5.f;

            float dragForce[2];
            dragForce[0] = -1.f * kDragCoeff * velocity[index3];
            dragForce[1] = -1.f * kDragCoeff * velocity[index3+1];

            position[index3]   += velocity[index3] * dt;
            position[index3+1] += velocity[index3+1] * dt;
            position[index3+2] += velocity[index3+2] * dt;

            velocity[index3]   += forceScaling * (noiseForce[0] + dragForce[0]) * dt;
            velocity[index3+1] += forceScaling * (kGravity + noiseForce[1] + dragForce[1]) * dt;

            if ((position[index3+1] + radius[i] < 0.f) ||
                (position[index3] + radius[i]) < -0.f ||
                (position[index3] - radius[i]) > 1.f) {
                noiseInput[0] = 255.f * position[index3];
                noiseInput[1] = 255.f * position[index3+1];
                noiseInput[2] = 255.f * position[index3+2];
                vec2CellNoise(noiseInput, noiseForce, i);

                position[index3]   = .5f + .5f * noiseForce[0];
                position[index3+1] = 1.35f + radius[i];
                velocity[index3]   = 2.f * noiseForce[1];
                velocity[index3+1] = 0.f;
            }
        }
    } else if (sceneName == BOUNCING_BALLS) {
        const float dt = 1.f / 60.f;
        const float kGravity = -2.8f;
        const float kDragCoeff = -0.8f;
        const float epsilon = 0.001f;

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < numCircles; i++) {
            int index3 = 3 * i;
            float oldVelocity = velocity[index3+1];
            float oldPosition = position[index3+1];

            if (oldVelocity == 0.f && oldPosition == 0.f)
                continue;
            if (position[index3+1] < 0 && oldVelocity < 0.f)
                velocity[index3+1] *= kDragCoeff;

            velocity[index3+1] += kGravity * dt;
            position[index3+1] += velocity[index3+1] * dt;

            if (fabsf(velocity[index3+1] - oldVelocity) < epsilon &&
                oldPosition < 0.0f &&
                fabsf(position[index3+1] - oldPosition) < epsilon) {
                velocity[index3+1] = 0.f;
                position[index3+1] = 0.f;
            }
        }
    } else if (sceneName == HYPNOSIS) {
        const float cutOff = 0.5f;
        for (int i = 0; i < numCircles; i++)
            radius[i] = (radius[i] > cutOff) ? 0.02f : radius[i] + 0.01f;
    } else if (sceneName == FIREWORKS) {
        const float dt = 1.f / 60.f;
        const float pi = 3.14159;
        const float maxDist = 0.25f;

        for (int i = 0; i < NUM_FIREWORKS; i++) {
            int index3i = 3 * i;
            float cx = position[index3i];
            float cy = position[index3i+1];
            for (int j = 0; j < NUM_SPARKS; j++) {
                int sIdx = NUM_FIREWORKS + i * NUM_SPARKS + j;
                int index3j = 3 * sIdx;

                position[index3j]   += velocity[index3j] * dt;
                position[index3j+1] += velocity[index3j+1] * dt;

                float cxsx = position[index3j] - cx;
                float cysy = position[index3j+1] - cy;
                float dist = sqrt(cxsx * cxsx + cysy * cysy);
                if (dist > maxDist) {
                    float angle = (j * 2 * pi) / NUM_SPARKS;
                    float sinA = sin(angle);
                    float cosA = cos(angle);
                    float x = cosA * radius[i];
                    float y = sinA * radius[i];

                    position[index3j]   = position[index3i] + x;
                    position[index3j+1] = position[index3i+1] + y;
                    position[index3j+2] = 0.0f;

                    velocity[index3j]   = cosA / 5.0;
                    velocity[index3j+1] = sinA / 5.0;
                    velocity[index3j+2] = 0.0f;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Binning
// ---------------------------------------------------------------------------

// Integer pixel bounding box [x0,x1) x [y0,y1), clamped exactly as RefRenderer.
void ParallelCpuRenderer::circleScreenBox(float px, float py, float rad,
                                          int& x0, int& x1, int& y0, int& y1) const {
    const int W = image->width, H = image->height;
    x0 = CLAMP(static_cast<int>((px - rad) * W), 0, W);
    x1 = CLAMP(static_cast<int>((px + rad) * W) + 1, 0, W);
    y0 = CLAMP(static_cast<int>((py - rad) * H), 0, H);
    y1 = CLAMP(static_cast<int>((py + rad) * H) + 1, 0, H);
}

// Visits the tiles covered by the circle's pixel bounding box.  When the box
// spans several tiles, each tile is additionally tested against the circle
// (distance from circle center to the closest point of the tile's box of
// pixel centers).  The test is conservative (small slack) so no pixel that
// the reference would shade is ever dropped; the exact per-pixel test happens
// during shading.
template <typename Fn>
void ParallelCpuRenderer::forEachTileOfCircle(int c, Fn fn) const {
    int x0, x1, y0, y1;
    circleScreenBox(position[3*c], position[3*c+1], radius[c], x0, x1, y0, y1);
    if (x0 >= x1 || y0 >= y1)
        return;

    const int tx0 = x0 / TILE, tx1 = (x1 - 1) / TILE;
    const int ty0 = y0 / TILE, ty1 = (y1 - 1) / TILE;
    if (tx0 == tx1 && ty0 == ty1) {           // common case for small circles
        fn(ty0 * numTilesX + tx0);
        return;
    }

    const int W = image->width, H = image->height;
    const float invW = 1.f / W, invH = 1.f / H;
    const float px = position[3*c], py = position[3*c+1];
    const float rs = radius[c] * 1.0001f + 1e-6f;
    const float rs2 = rs * rs;

    for (int ty = ty0; ty <= ty1; ty++) {
        // range of pixel centers in this tile row (normalized coordinates)
        float lo = (ty * TILE + 0.5f) * invH;
        float hi = (std::min((ty + 1) * TILE, H) - 0.5f) * invH;
        float dy = py - std::min(std::max(py, lo), hi);
        for (int tx = tx0; tx <= tx1; tx++) {
            float l = (tx * TILE + 0.5f) * invW;
            float h = (std::min((tx + 1) * TILE, W) - 0.5f) * invW;
            float dx = px - std::min(std::max(px, l), h);
            if (dx * dx + dy * dy <= rs2)
                fn(ty * numTilesX + tx);
        }
    }
}

// Builds a CSR list (tileStart / tileCircles) of the circles touching each
// tile, in increasing circle order, copying each circle's data into the bin.  Parallel over contiguous circle chunks:
//   pass 1: every thread counts its circles per tile (private count row),
//   scan  : exclusive prefix sum in (tile, thread) order -> write cursors,
//   pass 2: every thread scatters its circles at its own cursors.
// Because thread t owns circles [t*N/T, (t+1)*N/T) and its slots sit before
// those of thread t+1 inside every tile, each tile list comes out sorted.
void ParallelCpuRenderer::binCircles() {
    const int maxThreads = omp_get_max_threads();
    threadCounts.assign((size_t)maxThreads * numTiles, 0);
    tileStart.assign(numTiles + 1, 0);

    #pragma omp parallel
    {
        const int t = omp_get_thread_num();
        const int nt = omp_get_num_threads();
        const int cBegin = (int)((long long)numCircles * t / nt);
        const int cEnd   = (int)((long long)numCircles * (t + 1) / nt);
        int* myRow = &threadCounts[(size_t)t * numTiles];

        for (int c = cBegin; c < cEnd; c++)
            forEachTileOfCircle(c, [&](int tile) { myRow[tile]++; });

        #pragma omp barrier
        #pragma omp single
        {
            int running = 0;
            for (int tile = 0; tile < numTiles; tile++) {
                tileStart[tile] = running;
                for (int tt = 0; tt < nt; tt++) {
                    int& slot = threadCounts[(size_t)tt * numTiles + tile];
                    int n = slot;
                    slot = running;            // becomes the write cursor
                    running += n;
                }
            }
            tileStart[numTiles] = running;
            if (tileCircles.size() < (size_t)running)   // grow only, no memset
                tileCircles.resize(running);
        }   // implicit barrier

        BinnedCircle* out = tileCircles.data();
        for (int c = cBegin; c < cEnd; c++) {
            BinnedCircle bc;
            bc.px = position[3*c]; bc.py = position[3*c+1]; bc.pz = position[3*c+2];
            bc.rad = radius[c];
            // (snow scenes ignore color; the loader always allocates it)
            bc.r = color ? color[3*c] : 0.f;
            bc.g = color ? color[3*c+1] : 0.f;
            bc.b = color ? color[3*c+2] : 0.f;
            bc.id = c;
            forEachTileOfCircle(c, [&](int tile) { out[myRow[tile]++] = bc; });
        }
    }
}

// ---------------------------------------------------------------------------
// Shading
// ---------------------------------------------------------------------------

// Same color ramp as the (file-static) lookupColor in refRenderer.cpp.
static inline void lookupColor(float coord, float& r, float& g, float& b) {
    const int N = 5;
    static const float lookupTable[N][3] = {
        {1.f, 1.f, 1.f},
        {1.f, 1.f, 1.f},
        {.8f, .9f, 1.f},
        {.8f, .9f, 1.f},
        {.8f, 0.8f, 1.f},
    };
    float scaledCoord = coord * (N - 1);
    int base = std::min(static_cast<int>(scaledCoord), N - 1);
    float weight = scaledCoord - static_cast<float>(base);
    float oneMinusWeight = 1.f - weight;
    r = (oneMinusWeight * lookupTable[base][0]) + (weight * lookupTable[base+1][0]);
    g = (oneMinusWeight * lookupTable[base][1]) + (weight * lookupTable[base+1][1]);
    b = (oneMinusWeight * lookupTable[base][2]) + (weight * lookupTable[base+1][2]);
}

// Shades one tile.  The tile is copied into a private SoA buffer (R,G,B,A
// planes, 32-byte aligned) so that 8 adjacent pixels map onto one AVX2
// register; every circle in the tile's list is blended in order, and the
// buffer is written back once.  The calling thread is the only writer of
// these pixels, so no synchronization is required.
void ParallelCpuRenderer::shadeTile(int tile) {
    const int begin = tileStart[tile], end = tileStart[tile + 1];
    if (begin == end)
        return;                                 // untouched: keep clear color

    const int W = image->width, H = image->height;
    const float invW = 1.f / W, invH = 1.f / H;
    const int ox = (tile % numTilesX) * TILE;   // tile origin in pixels
    const int oy = (tile / numTilesX) * TILE;
    const int tw = std::min(TILE, W - ox);
    const int th = std::min(TILE, H - oy);

    alignas(32) float R[TILE * TILE];
    alignas(32) float G[TILE * TILE];
    alignas(32) float B[TILE * TILE];
    alignas(32) float A[TILE * TILE];

    for (int y = 0; y < th; y++) {
        const float* src = image->data + 4 * ((size_t)(oy + y) * W + ox);
        for (int x = 0; x < tw; x++) {
            R[y*TILE + x] = src[4*x];
            G[y*TILE + x] = src[4*x + 1];
            B[y*TILE + x] = src[4*x + 2];
            A[y*TILE + x] = src[4*x + 3];
        }
    }

    const bool snow = isSnowScene();

    // Normalized x coordinate of every pixel-center column of this tile
    // (identical expression to RefRenderer), reused by all circles and rows.
    alignas(32) float pixelCenterX[TILE];
    for (int x = 0; x < TILE; x++)
        pixelCenterX[x] = invW * (static_cast<float>(ox + x) + 0.5f);

    for (int k = begin; k < end; k++) {
        const BinnedCircle& bc = tileCircles[k];
        const float px = bc.px, py = bc.py, pz = bc.pz;
        const float rad = bc.rad;
        const float maxDist = rad * rad;

        // circle bbox intersected with this tile, in tile-local pixels
        int x0, x1, y0, y1;
        circleScreenBox(px, py, rad, x0, x1, y0, y1);
        const int lx0 = std::max(x0, ox) - ox, lx1 = std::min(x1, ox + tw) - ox;
        const int ly0 = std::max(y0, oy) - oy, ly1 = std::min(y1, oy + th) - oy;
        if (lx0 >= lx1 || ly0 >= ly1)
            continue;

        if (!snow) {
            // ---- SIMD path: constant color, alpha = 0.5 -------------------
            const float alpha = .5f, oneMinusAlpha = 1.f - alpha;
            const float aR = alpha * bc.r;
            const float aG = alpha * bc.g;
            const float aB = alpha * bc.b;
            [[maybe_unused]] const int cStart = lx0 & ~(VEC - 1);  // first 8-wide chunk

            for (int ly = ly0; ly < ly1; ly++) {
                const float cy = invH * (static_cast<float>(oy + ly) + 0.5f);
                const float dy = py - cy;
                const float dy2 = dy * dy;
                float* r = R + ly * TILE;
                float* g = G + ly * TILE;
                float* b = B + ly * TILE;
                float* a = A + ly * TILE;

#if defined(__AVX2__)
                // AVX2: one iteration = 8 adjacent pixels in one register.
                // Lanes outside the bbox or outside the circle keep their
                // old value via a blend.  Same operation order as the
                // scalar reference, so results are bit-identical.
                const __m256 vPy2  = _mm256_set1_ps(dy2);
                const __m256 vPx   = _mm256_set1_ps(px);
                const __m256 vMax  = _mm256_set1_ps(maxDist);
                const __m256 vAR   = _mm256_set1_ps(aR);
                const __m256 vAG   = _mm256_set1_ps(aG);
                const __m256 vAB   = _mm256_set1_ps(aB);
                const __m256 vOma  = _mm256_set1_ps(oneMinusAlpha);
                const __m256 vAlp  = _mm256_set1_ps(alpha);
                const __m256i vLo  = _mm256_set1_epi32(lx0 - 1);
                const __m256i vHi  = _mm256_set1_epi32(lx1);
                const __m256i vLane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

                for (int cx = cStart; cx < lx1; cx += VEC) {
                    const __m256i vLx = _mm256_add_epi32(_mm256_set1_epi32(cx), vLane);
                    const __m256 dx = _mm256_sub_ps(vPx, _mm256_load_ps(pixelCenterX + cx));
                    const __m256 d  = _mm256_add_ps(_mm256_mul_ps(dx, dx), vPy2);
                    const __m256i inBox = _mm256_and_si256(_mm256_cmpgt_epi32(vLx, vLo),
                                                           _mm256_cmpgt_epi32(vHi, vLx));
                    const __m256 in = _mm256_and_ps(_mm256_cmp_ps(d, vMax, _CMP_LE_OQ),
                                                    _mm256_castsi256_ps(inBox));
                    if (_mm256_testz_ps(in, in))
                        continue;                       // no lane covered

                    __m256 vr = _mm256_load_ps(r + cx), vg = _mm256_load_ps(g + cx);
                    __m256 vb = _mm256_load_ps(b + cx), va = _mm256_load_ps(a + cx);
                    vr = _mm256_blendv_ps(vr, _mm256_add_ps(vAR, _mm256_mul_ps(vOma, vr)), in);
                    vg = _mm256_blendv_ps(vg, _mm256_add_ps(vAG, _mm256_mul_ps(vOma, vg)), in);
                    vb = _mm256_blendv_ps(vb, _mm256_add_ps(vAB, _mm256_mul_ps(vOma, vb)), in);
                    va = _mm256_blendv_ps(va, _mm256_add_ps(va, vAlp), in);
                    _mm256_store_ps(r + cx, vr); _mm256_store_ps(g + cx, vg);
                    _mm256_store_ps(b + cx, vb); _mm256_store_ps(a + cx, va);
                }
#else
                // Portable fallback: let the compiler vectorize (omp simd).
                #pragma omp simd aligned(r, g, b, a : 32)
                for (int lx = lx0; lx < lx1; lx++) {
                    const float dx = px - pixelCenterX[lx];
                    const float d = dx * dx + dy2;
                    const float m = (d <= maxDist) ? 1.f : 0.f;
                    const float nr = aR + oneMinusAlpha * r[lx];
                    const float ng = aG + oneMinusAlpha * g[lx];
                    const float nb = aB + oneMinusAlpha * b[lx];
                    r[lx] = m != 0.f ? nr : r[lx];
                    g[lx] = m != 0.f ? ng : g[lx];
                    b[lx] = m != 0.f ? nb : b[lx];
                    a[lx] = m != 0.f ? a[lx] + alpha : a[lx];
                }
#endif
            }
        } else {
            // ---- scalar path: snowflakes (same math as shadePixel) --------
            const float kCircleMaxAlpha = .5f;
            const float falloffScale = 4.f;
            const float maxAlpha = kCircleMaxAlpha * CLAMP(.6f + .4f * (1.f - pz), 0.f, 1.f);

            for (int ly = ly0; ly < ly1; ly++) {
                const float cy = invH * (static_cast<float>(oy + ly) + 0.5f);
                const float dy = py - cy;
                for (int lx = lx0; lx < lx1; lx++) {
                    const float dx = px - pixelCenterX[lx];
                    const float pixelDist = dx * dx + dy * dy;
                    if (pixelDist > maxDist)
                        continue;

                    float colR, colG, colB;
                    const float normPixelDist = std::sqrt(pixelDist) / rad;
                    lookupColor(normPixelDist, colR, colG, colB);
                    const float alpha = maxAlpha *
                        std::exp(-1.f * falloffScale * normPixelDist * normPixelDist);
                    const float oneMinusAlpha = 1.f - alpha;

                    const int idx = ly * TILE + lx;
                    R[idx] = alpha * colR + oneMinusAlpha * R[idx];
                    G[idx] = alpha * colG + oneMinusAlpha * G[idx];
                    B[idx] = alpha * colB + oneMinusAlpha * B[idx];
                    A[idx] += alpha;
                }
            }
        }
    }

    for (int y = 0; y < th; y++) {
        float* dst = image->data + 4 * ((size_t)(oy + y) * W + ox);
        for (int x = 0; x < tw; x++) {
            dst[4*x]     = R[y*TILE + x];
            dst[4*x + 1] = G[y*TILE + x];
            dst[4*x + 2] = B[y*TILE + x];
            dst[4*x + 3] = A[y*TILE + x];
        }
    }
}

void ParallelCpuRenderer::render() {
    binCircles();

    // Tiles have very different costs (empty vs. hundreds of circles), so use
    // dynamic scheduling with single-tile chunks for load balance.
    #pragma omp parallel for schedule(dynamic, 1)
    for (int tile = 0; tile < numTiles; tile++)
        shadeTile(tile);
}
