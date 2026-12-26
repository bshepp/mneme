#!/bin/sh
# Inside a cloud job: BETSE seeds tissue T1's world again and runs 6,000 s on it at three
# other couplings; the tissues as BETSE had them and the runs' voltages are printed to the
# log. Started by cloud_check.sh; needs the repository at /tmp/mneme and BETSE 1.5.0.
set -e
repo=/tmp/mneme
study=$repo/studies/sweep_direct
tissues=$repo/studies/several_tissues/tissues.py
configs=$repo/studies/betse_configs/2018_PBMB_Patterns
mkdir -p /tmp/run/INITS /tmp/run/logs && cd /tmp/run
cp -r $configs/extra_configs $configs/geo .
cp $configs/patterns_2018.yaml paper_grn.yaml
export MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python $tissues make
python $tissues seed 1 2>&1 | grep "^T1:"
python $study/betse_check.py make
for k in D0.4 D3 G0.1; do
  ( betse --headless --log-file logs/init_$k.betse.log init sweep_$k.yaml > logs/init_$k.out 2>&1
    echo "$k init exit $?: $(grep -i 'completed' logs/init_$k.out | tail -1)" ) &
done
wait
python $study/betse_check.py bundle /tmp/out.npz
python $repo/studies/direct_steady_states/transfer.py pack /tmp/out.npz
