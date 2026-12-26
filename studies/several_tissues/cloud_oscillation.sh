#!/bin/sh
# Runs the BETSE part of the oscillation check as a Hugging Face CPU job (BETSE 1.5.0 on Python 3.13, the
# versions of the workstation's BETSE install).
# usage: cloud_oscillation.sh <commit>
# Then:  hf jobs logs <id> > job.log
#        python ../direct_steady_states/transfer.py unpack job.log bundle.npz
#        python oscillation.py compare bundle.npz --out oscillation_betse.json
set -eu
commit=$1
hf jobs run --detach --flavor cpu-upgrade --timeout "${TIMEOUT:-3h}" python:3.13 sh -c "
set -e
git clone -q https://github.com/bshepp/mneme.git /tmp/mneme
cd /tmp/mneme
git checkout -q $commit
pip install -q --root-user-action=ignore betse==1.5.0 numpy==2.5.5 scipy==1.18.1 matplotlib==3.11.2 pillow==13.0.0 dill==0.4.1 ruamel.yaml==0.19.1 beartype==0.23.1
nproc
sh studies/several_tissues/in_job_oscillation.sh
"
