#!/bin/bash
# SoftFlow v2.0 quasi-2D validation against full 3D thin-slab runs.
#
#   validation/v20_thinslab/run_all.sh BUILD_DIR OUT_DIR [threads]
#
# BUILD_DIR: a configured SoftFlow build (cmake -B BUILD_DIR, built), used to
# link the quasi-2D drivers. OUT_DIR collects all runs; analyse.py reads it.
# Runs that already have a result.txt are skipped, so the script can be
# restarted. Full set: about 3 h on 4 cores (most of it the 3D runs).
set -e
B=$(cd "$1" && pwd); OUT=$(mkdir -p "$2" && cd "$2" && pwd); T=${3:-4}
SRC=$(cd "$(dirname "$0")" && pwd); ROOT=$SRC/../..
export OMP_NUM_THREADS=$T
mkdir -p "$OUT/bin"
g++ -O3 -march=native -fopenmp -o "$OUT/bin/slab3d" "$SRC/slab3d.cpp"
for t in q2d_disc q2d_crystal; do
  g++ -O3 -march=native -fopenmp -std=c++20 -I"$ROOT/src" -I"$B/generated" -I"$B/generated/softflow" \
      "$SRC/$t.cpp" "$B/src/libsoftflow.a" -o "$OUT/bin/$t"
done
run() { local d=$1; shift; [ -f "$OUT/$d/result.txt" ] || "$@" "$OUT/$d" > "$OUT/$d.log" 2>&1; }
H=12
# 1. free discs (3D: two fixed-disc runs combined by linearity) and the matching quasi-2D runs
for R in 12 24; do L=$((6*R)); Reff=$(python3 -c "import math;R=$R;c=(6*R)/2-0.5;n=sum(1 for y in range(6*R) for x in range(6*R) if (x-c)**2+(y-c)**2<R*R);print(math.sqrt(n/math.pi))")
  for f in "3 3" "2 2" "1 1" "1 3"; do set -- $f
    run 3d/flow_R${R}_f$1_$2 "$OUT/bin/slab3d" $L $L $H $R $1 $2 1.0 1e-6 0 60000
    run 3d/move_R${R}_f$1_$2 "$OUT/bin/slab3d" $L $L $H $R $1 $2 1.0 0 -1e-4 60000
    run q2d/disc_R${R}_f$1_$2 "$OUT/bin/q2d_disc" $L $Reff $H $1 $2 1.0 1e-6 12000
    run q2d/sed_R${R}_f$1_$2 "$OUT/bin/q2d_disc" $L $Reff $H $1 $2 1.0 1e-5 12000 2
  done
done
# resolution check of the 3D reference (R12_f1_1 at twice the resolution)
run 3d/flow_H24_R24_f2_2 "$OUT/bin/slab3d" 144 144 24 24 2 2 1.0 1e-6 0 60000
run 3d/move_H24_R24_f2_2 "$OUT/bin/slab3d" 144 144 24 24 2 2 1.0 0 -1e-4 60000
# 2. full-height posts (Brinkman-Hele-Shaw)
for R in 6 12 24; do L=$((6*R))
  run 3d/post_R$R "$OUT/bin/slab3d" $L $L $H $R 0 0 1.0 1e-6 0 60000
  run q2d/post_R$R "$OUT/bin/q2d_disc" $L $R $H 0 0 1.0 1e-6 12000 1
done
# 3. pair interactions and 4. crystal phonons (H = 6, films 0.5, R = 12)
export OMP_NUM_THREADS=1
run q2d/pair_single "$OUT/bin/q2d_crystal" 1 288 144 12 6 0.5 0.5 1.0 2.8e-4 0 0 0 12000 500
for s in 30 36 48 72; do for d in 2 3; do
  run q2d/pair_d${d}_s$s "$OUT/bin/q2d_crystal" 2 144 144 12 6 0.5 0.5 1.0 2.8e-4 $d 0 $s 12000 500
done; done
run q2d/crystal_single "$OUT/bin/q2d_crystal" 1 288 72 12 6 0.5 0.5 1.0 2.8e-4 0 0 0 12000 1000
for dm in "0 1" "1 1" "0 2" "1 2"; do set -- $dm
  run q2d/crystal_d$1_m$2 "$OUT/bin/q2d_crystal" 8 36 72 12 6 0.5 0.5 1.0 2.8e-4 $1 $2 1.5 100000 1000
done
echo "all runs in $OUT; next: python3 $SRC/analyse.py $OUT"
