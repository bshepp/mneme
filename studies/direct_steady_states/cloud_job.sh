#!/bin/sh
# Runs a script of this repository as a Hugging Face CPU job; its .npz output comes back
# in the job's log.
# usage: cloud_job.sh <commit> <flavor> "<script and arguments, with OUT for the output file>"
# e.g.   cloud_job.sh $(git rev-parse HEAD) cpu-upgrade \
#            "studies/direct_steady_states/study.py starts OUT --port 100 --jobs 8"
# Then:  hf jobs logs <id> > job.log && python transfer.py unpack job.log out.npz
# TIMEOUT sets the job's time limit (default 3h).
set -eu
commit=$1; flavor=$2
command=$(printf '%s' "$3" | sed 's#OUT#/tmp/out.npz#')
hf jobs run --detach --flavor "$flavor" --timeout "${TIMEOUT:-3h}" python:3.12 sh -c "
set -e
git clone -q https://github.com/bshepp/mneme.git /tmp/mneme
cd /tmp/mneme
git checkout -q $commit
pip install -q --root-user-action=ignore numpy==2.4.2 scipy==1.16.3 numba==0.65.0 threadpoolctl
nproc
python $command
python studies/direct_steady_states/transfer.py pack /tmp/out.npz
"
