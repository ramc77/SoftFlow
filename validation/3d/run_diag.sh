# Single-cell diagnostic at four resolutions, one thread each. Developed by Prof. Ram.
export OMP_NUM_THREADS=1
for Rc in 6 9 12 15; do python t3_diag.py $Rc & done
wait
