#!/bin/sh
# Inside a cloud job: BETSE seeds the worlds of T1, T3 and T5 again and runs 30,000 s on each
# from two starts that did not settle in the solver; the tissues as BETSE had them and the
# runs' voltages are printed to the log. Started by cloud_oscillation.sh; needs the repository
# at /tmp/mneme and BETSE 1.5.0. An unplanned check: see oscillation.py.
set -e
repo=/tmp/mneme
study=$repo/studies/several_tissues
configs=$repo/studies/betse_configs/2018_PBMB_Patterns
mkdir -p /tmp/run/INITS /tmp/run/logs && cd /tmp/run
cp -r $configs/extra_configs $configs/geo .
cp $configs/patterns_2018.yaml paper_grn.yaml
export MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python $study/tissues.py make
for k in 1 3 5; do python $study/tissues.py seed $k 2>&1 | grep "^T$k:"; done
python $study/oscillation.py make
for k in T1_L25_r1185 T1_L100_r2606 T3_L25_r1049 T3_L100_r2008 T5_L25_r1442 T5_L100_r2325; do
  ( betse --headless --log-file logs/init_$k.betse.log init osc_$k.yaml > logs/init_$k.out 2>&1
    echo "$k init exit $?: $(grep -i 'completed' logs/init_$k.out | tail -1)" ) &
done
wait
python $study/oscillation.py bundle /tmp/out.npz
python $repo/studies/direct_steady_states/transfer.py pack /tmp/out.npz
