// cpuRender: benchmark / correctness driver for the parallel CPU renderer.
//
//   ./cpuRender [-s size] [-S seed] [-t threads] [-c] [-n] [-f file] scene
//
// Timing follows the asst3 checker: one run = 4 frames (clear + advance +
// render), per-frame average; the reported number is the best of 3 runs,
// each run starting from a freshly loaded scene.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <getopt.h>
#include <omp.h>
#include <string>

#include "CycleTimer.h"
#include "image.h"
#include "parallelCpuRenderer.h"
#include "ppm.h"
#include "refRenderer.h"

static const int kFramesPerRun = 4;
static const int kRuns = 3;

static void usage(const char* prog) {
    printf("Usage: %s [options] scenename\n", prog);
    printf("Scenes: rgb rgby rand10k rand100k rand1M biglittle littlebig pattern micro2M\n"
           "        bouncingballs fireworks hypnosis snow snowsingle\n");
    printf("  -s <INT>   image size (default 1024)\n");
    printf("  -S <INT>   scene seed (default 0)\n");
    printf("  -t <INT>   OpenMP threads (default: all cores)\n");
    printf("  -c         check frame 0 against RefRenderer\n");
    printf("  -n         skip timing of the serial RefRenderer\n");
    printf("  -f <NAME>  write parallel frame 0 to NAME.ppm\n");
}

static bool parseScene(const std::string& s, SceneName& out) {
    static const struct { const char* name; SceneName scene; } table[] = {
        {"rgb", CIRCLE_RGB},          {"rgby", CIRCLE_RGBY},
        {"rand10k", CIRCLE_TEST_10K}, {"rand100k", CIRCLE_TEST_100K},
        {"rand1M", CIRCLE_TEST_1M},   {"pattern", PATTERN},
        {"biglittle", BIG_LITTLE},    {"littlebig", LITTLE_BIG},
        {"micro2M", MICRO_2M},        {"bouncingballs", BOUNCING_BALLS},
        {"hypnosis", HYPNOSIS},       {"fireworks", FIREWORKS},
        {"snow", SNOWFLAKES},         {"snowsingle", SNOWFLAKES_SINGLE_FRAME},
    };
    for (const auto& e : table)
        if (s == e.name) { out = e.scene; return true; }
    return false;
}

static void renderFrame(CircleRenderer* r) {
    r->clearImage();
    r->advanceAnimation();
    r->render();
}

// Same rule as compare_images() in render/benchmark.cu: RGB tolerance 0.1,
// alpha ignored, NaN/Inf counts as a mismatch, more than 5 mismatches fails.
static bool compareImages(const Image* ref, const Image* img) {
    if (ref->width != img->width || ref->height != img->height) {
        printf("Error: image dimensions differ\n");
        return false;
    }
    int mismatches = 0;
    for (int i = 0; i < 4 * ref->width * ref->height; i++) {
        if (i % 4 == 3)
            continue;
        if (!std::isfinite(img->data[i]) || std::fabs(ref->data[i] - img->data[i]) > 0.1f) {
            int j = i / 4;
            printf("Mismatch at pixel [%d][%d], value = %f, expected %f (channel %d)\n",
                   j / img->width, j % img->width, img->data[i], ref->data[i], i % 4);
            if (++mismatches > 5)
                return false;
        }
    }
    return true;
}

// Best-of-kRuns per-frame time in ms.  A new renderer is built per run so
// animated scenes always start from frame 0 (like separate checker runs).
static double timeRenderer(const std::function<CircleRenderer*()>& make,
                           SceneName scene, int seed, int size) {
    double best = 1e30;
    for (int run = 0; run < kRuns; run++) {
        CircleRenderer* r = make();
        r->allocOutputImage(size, size);
        r->loadScene(scene, seed);
        r->setup();

        double total = 0.0;
        for (int f = 0; f < kFramesPerRun; f++) {
            double t0 = CycleTimer::currentSeconds();
            renderFrame(r);
            total += CycleTimer::currentSeconds() - t0;
        }
        best = std::min(best, 1000.0 * total / kFramesPerRun);
        delete r;
    }
    return best;
}

int main(int argc, char** argv) {
    int size = 1024, seed = 0, threads = 0;
    bool check = false, skipRef = false;
    std::string outFile;

    int opt;
    while ((opt = getopt(argc, argv, "s:S:t:cnf:?")) != -1) {
        switch (opt) {
        case 's': size = atoi(optarg); break;
        case 'S': seed = atoi(optarg); break;
        case 't': threads = atoi(optarg); break;
        case 'c': check = true; break;
        case 'n': skipRef = true; break;
        case 'f': outFile = optarg; break;
        default: usage(argv[0]); return 1;
        }
    }
    if (optind >= argc) {
        fprintf(stderr, "Error: missing scene name\n");
        usage(argv[0]);
        return 1;
    }
    const std::string sceneStr = argv[optind];
    SceneName scene;
    if (!parseScene(sceneStr, scene)) {
        fprintf(stderr, "Unknown scene name (%s)\n", sceneStr.c_str());
        usage(argv[0]);
        return 1;
    }

    omp_set_dynamic(0);
    if (threads > 0)
        omp_set_num_threads(threads);

    printf("Scene %s, %dx%d, %d OpenMP threads (%d procs)\n", sceneStr.c_str(),
           size, size, omp_get_max_threads(), omp_get_num_procs());

    auto makeRef = [] { return static_cast<CircleRenderer*>(new RefRenderer()); };
    auto makePar = [] { return static_cast<CircleRenderer*>(new ParallelCpuRenderer()); };

    bool passed = true;
    if (check || !outFile.empty()) {
        CircleRenderer* par = makePar();
        par->allocOutputImage(size, size);
        par->loadScene(scene, seed);
        par->setup();
        renderFrame(par);

        if (!outFile.empty())
            writePPMImage(par->getImage(), (outFile + ".ppm").c_str());

        if (check) {
            CircleRenderer* ref = makeRef();
            ref->allocOutputImage(size, size);
            ref->loadScene(scene, seed);
            ref->setup();
            renderFrame(ref);
            passed = compareImages(ref->getImage(), par->getImage());
            printf(passed ? "Correctness check passed\n" : "Correctness check failed\n");
            delete ref;
        }
        delete par;
    }

    double parMs = timeRenderer(makePar, scene, seed, size);
    printf("Parallel CPU: %10.3f ms/frame\n", parMs);

    if (!skipRef) {
        double refMs = timeRenderer(makeRef, scene, seed, size);
        printf("Serial ref:   %10.3f ms/frame\n", refMs);
        printf("Speedup:      %10.2fx\n", refMs / parMs);
        printf("RESULT %s %.3f %.3f %.2f\n", sceneStr.c_str(), refMs, parMs, refMs / parMs);
    } else {
        printf("RESULT %s - %.3f -\n", sceneStr.c_str(), parMs);
    }

    return passed ? 0 : 1;
}
