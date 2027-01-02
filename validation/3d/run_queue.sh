#!/bin/sh
# Long tier 2 and 3 runs: four single-thread jobs side by side, then the tube runs
# on all cores. Developed by Prof. Ram.   Usage: sh run_queue.sh [pid-to-wait-for ...]
cd "$(dirname "$0")" || exit 1
for p in "$@"; do while kill -0 "$p" 2>/dev/null; do sleep 30; done; done
mkdir -p results/logs
printf '%s\n' "t3_segre.py 0" "t3_segre.py 1" "t2_rbc.py fischer 0" "t2_rbc.py fischer 1" \
    "t2_rbc.py fischer 2" "t2_rbc.py regimes 0" "t2_rbc.py regimes 1" "t2_rbc.py regimes 2" |
    OMP_NUM_THREADS=1 WORKERS=1 xargs -P 4 -I{} sh -c 'python {} > "results/logs/$(echo {} | tr " " _).log" 2>&1'
OMP_NUM_THREADS=4 python t3_tube.py 20 25000 > results/logs/tube_20.log 2>&1
OMP_NUM_THREADS=1 python t3_tube.py 12 5500 lam1 > results/logs/tube_12.log 2>&1
OMP_NUM_THREADS=1 python t3_tube.py 12 25000 semi > results/logs/tube_12_semi.log 2>&1
for c in empty lam1 nocontact H15; do OMP_NUM_THREADS=1 python t3_tube.py 20 6000 $c; done
OMP_NUM_THREADS=4 python t3_tube.py 20 16000 Rc9 > results/logs/tube_Rc9.log 2>&1
echo queue done
