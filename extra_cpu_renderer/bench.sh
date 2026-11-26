#!/usr/bin/env bash
# Benchmarks the parallel CPU renderer against the serial RefRenderer.
# Usage: ./bench.sh [size] [threads]      (defaults: 1024, all cores)
set -u
cd "$(dirname "$0")"
SIZE=${1:-1024}
THREADS=${2:-0}
SCENES="rgb rgby rand10k rand100k biglittle littlebig pattern snowsingle rand1M micro2M"

make -s || exit 1                       # builds cpuRender, links snow.par

printf "%-12s %14s %16s %9s %8s\n" scene "serial ref ms" "parallel CPU ms" speedup check
printf "%-12s %14s %16s %9s %8s\n" ------------ -------------- ---------------- --------- --------
for s in $SCENES; do
    out=$(./cpuRender -c -s "$SIZE" -t "$THREADS" "$s" 2>&1)
    if echo "$out" | grep -q "Correctness check passed"; then ok=pass; else ok=FAIL; fi
    read -r _ _ ref par sp <<<"$(echo "$out" | grep '^RESULT')"
    printf "%-12s %14s %16s %8sx %8s\n" "$s" "${ref:-?}" "${par:-?}" "${sp:-?}" "$ok"
done
