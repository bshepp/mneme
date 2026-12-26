#!/bin/sh
# Inside a cloud job: BETSE seeds the five worlds, runs 6,000 s on each, and the tissues and
# the runs' voltages are printed to the log. Started by cloud_tissues.sh; needs the repository
# at /tmp/mneme and BETSE 1.5.0 installed.
set -e
repo=/tmp/mneme
study=$repo/studies/several_tissues
configs=$repo/studies/betse_configs/2018_PBMB_Patterns
mkdir -p /tmp/run/INITS /tmp/run/logs && cd /tmp/run
cp -r $configs/extra_configs $configs/geo .
cp $configs/patterns_2018.yaml paper_grn.yaml
export MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python $study/tissues.py make
# The same number must give the same world: T1 is seeded here and again below.
python $study/tissues.py seed 1 2>&1 | grep "^T1:"
for k in 1 2 3 4 5; do
  ( python $study/tissues.py seed $k 2>&1 | grep "^T$k:"
    betse --headless --log-file logs/init_T$k.betse.log init tissue_T$k.yaml > logs/init_T$k.out 2>&1
    echo "T$k init exit $?: $(grep -i 'completed' logs/init_T$k.out | tail -1)" ) &
done
wait
python $study/tissues.py export tissues paths
python $study/tissues.py bundle tissues paths /tmp/out.npz
python $repo/studies/direct_steady_states/transfer.py pack /tmp/out.npz
