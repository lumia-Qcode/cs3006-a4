# Parallel CPU-only circle renderer (asst3 extra credit)

`cpuRender` renders the asst3 scenes on the CPU using every core (OpenMP) and
the 8-wide AVX2 vector units, and checks the image against the serial
`RefRenderer`. Nothing under `../render` is modified: the Makefile compiles
`sceneLoader.cpp`, `ppm.cpp`, `noise.cpp` and `refRenderer.cpp` from there
directly. None of those files need OpenGL or CUDA.

## Build and run

```bash
cd extra_cpu_renderer
make                          # g++ -O3 -fopenmp -march=native -std=c++17
./cpuRender -c rand10k        # correctness vs RefRenderer + timings
./cpuRender -t 1 -c rand10k   # single thread (SIMD only)
bash bench.sh                 # table for all scored scenes at 1024x1024
```

Options: `-s size`, `-S seed`, `-t threads`, `-c` (check frame 0),
`-n` (skip serial timing), `-f name` (write `name.ppm`).
Timing follows the checker. One run is 4 frames of clear + advance + render,
and the number is the per-frame average. The best of 3 runs is reported, and
each run starts from a freshly loaded scene. `make` links `../render/snow.par`
here because `snowsingle` reads that file from the working directory.

## Design

1. **Tiles (32x32 px).** A tile is the unit of parallel work and of
   ownership. Only one thread ever writes a tile's pixels, so the
   read-modify-write blend needs no locks or atomics.
2. **Binning (parallel, order-preserving).** Thread *t* takes the circles
   `[tN/T, (t+1)N/T)`. Pass 1 counts, for each tile, how many of its circles
   overlap that tile. A test against the circle's pixel bounding box comes
   first, then a circle-vs-tile closest-point test. An exclusive scan in
   (tile, thread) order turns the counts into write cursors. Pass 2 scatters
   the circle ids. Each tile's list ends up in increasing circle order without
   any sort, because thread *t*'s slots come before thread *t+1*'s.
3. **Shading (parallel over tiles, `schedule(dynamic,1)`).** Tile costs vary
   a lot: empty tiles sit next to tiles with thousands of circles. The tile is
   copied into a private SoA buffer (R, G, B and A planes, 32-byte aligned) and
   its circles are blended in list order. The buffer is written back once,
   which keeps the pixels in L1 for the whole tile.
4. **SIMD across pixels.** For constant-color scenes, each row segment is
   processed 8 pixels per AVX2 register. The steps are the distance test, a
   bounding-box lane mask, the blend, and `blendv` to keep uncovered lanes.
   Fully masked vectors are skipped (`testz`). Snow scenes use a scalar path
   with exactly the math of `RefRenderer::shadePixel` (sqrt, exp, color ramp).
5. **Exactness.** The float operations happen in the same order as in the
   reference. `-ffp-contract=off` is used for every file, so the output is
   bit-identical to `RefRenderer`, well inside the checker's 0.1 tolerance.
   `clearImage` and `advanceAnimation` keep the reference semantics and are
   parallelized over rows and circles.

## CPU vs GPU, for the write-up

- **Same decomposition, different granularity.** The CUDA solution also
  bins circles to tiles and gives each pixel's ordered blend to one thread.
  On the GPU there are about 1M pixel threads, and the blocks run in
  lock-step to hide memory latency. On a CPU with 2 to 8 cores, a whole tile
  is one task, and parallelism inside the tile comes from 8 SIMD lanes, not
  from threads.
- **Ordering and atomicity.** Both versions avoid atomics on pixels through
  ownership. The CPU version also skips the shared-memory prefix sum and
  `__syncthreads`, because each thread scans its tile's circle list
  sequentially.
- **Binning.** The GPU needs a global scan or sort to build the lists. On the
  CPU, a two-pass count and scatter over a few contiguous circle chunks is
  enough, and it keeps order for free.
- **Expected results.** The CPU wins easily over the serial reference, with
  about (cores x 4-8x) on the dense scenes. It still falls far behind the GPU
  on rand1M and micro2M because of memory bandwidth and FLOP rate: a T4 has
  about 300 GB/s and about 8 TFLOP/s, against about 20 GB/s and about
  100 GFLOP/s for 2 Colab vCPUs. On tiny scenes (rgb, rgby) the CPU can match
  or beat the GPU, since kernel launch and synchronization overhead dominate
  there. The snow scenes gain less from SIMD because they use the scalar
  `exp`/`sqrt` path.
