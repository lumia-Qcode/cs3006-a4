#!/usr/bin/env bash
# Final captures for CS3006 A4, all in one session on the declared machine
# (addendum Sections 6.1, 8.2, 8.3). Run from the repository root.
# Colab note: LD_LIBRARY_PATH contains /usr/lib64-nvidia, whose libGLdispatch
# lacks _glapi_tls_Current and breaks linking render with -lGL. We drop that
# directory for the *build* step only (Makefiles are untouched).
set -u
ROOT=$(pwd)
BUILDENV="LD_LIBRARY_PATH=$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v lib64-nvidia | paste -sd:)"
mk() { env "$BUILDENV" make "$@"; }
SAN=$(command -v compute-sanitizer || echo /usr/local/cuda/bin/compute-sanitizer)

echo "### clean normal builds"
(cd saxpy && make clean >/dev/null && mk >/dev/null) || exit 1
(cd scan && make clean >/dev/null && mk >/dev/null) || exit 1
(cd render && make clean >/dev/null && mk >/dev/null) || exit 1

echo "### checkers (Section 6.1)"
cd "$ROOT/saxpy" && ./cudaSaxpy | tee ../saxpy_output.txt
cd "$ROOT/scan" && python3 checker.py scan | tee ../checker_scan.txt
python3 checker.py find_repeats | tee ../checker_find_repeats.txt
cd "$ROOT/render" && python3 checker.py | tee ../checker_render.txt

echo "### correctness sweep (Section 8.2)"
cd "$ROOT" && bash sweep.sh 2>&1 | tee correctness_sweep.txt

echo "### compute-sanitizer (Section 8.3)"
cd "$ROOT/scan" && make clean >/dev/null && mk NVCCFLAGS="-O3 -m64 -lineinfo" >/dev/null
$SAN --tool memcheck ./cudaScan -m scan -n 1000003 2>&1 | tee ../sanitizer_scan.txt
$SAN --tool memcheck ./cudaScan -m find_repeats -n 1000003 2>&1 | tee -a ../sanitizer_scan.txt
cd "$ROOT/render" && make clean >/dev/null && mk NVCCFLAGS="-O3 -m64 -lineinfo" >/dev/null
$SAN --tool memcheck ./render -c -s 256 -f /tmp/san rand10k 2>&1 | tee ../sanitizer_render.txt
$SAN --tool memcheck ./render -c -s 256 -f /tmp/san biglittle 2>&1 | tee -a ../sanitizer_render.txt
$SAN --tool racecheck ./render -r cuda -s 256 -f /tmp/san rand10k 2>&1 | tee -a ../sanitizer_render.txt

echo "### rebuild normally (never time the -lineinfo build)"
cd "$ROOT/scan" && make clean >/dev/null && mk >/dev/null
cd "$ROOT/render" && make clean >/dev/null && mk >/dev/null
echo "### FINAL_CAPTURE_DONE"
