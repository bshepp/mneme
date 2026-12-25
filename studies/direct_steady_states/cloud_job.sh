#!/bin/sh
# Runs `study.py starts` as a Hugging Face CPU job; the result comes back in the job's log.
# usage: cloud_job.sh <commit> <flavor> <arguments for study.py starts, after the output file>
# e.g.   cloud_job.sh $(git rev-parse HEAD) cpu-upgrade --port 100 --jobs 8
# Then:  hf jobs logs <id> > job.log && python transfer.py unpack job.log starts.npz
set -eu
commit=$1; flavor=$2; shift 2
hf jobs run --detach --flavor "$flavor" --timeout 3h python:3.12 sh -c "
set -e
git clone -q https://github.com/bshepp/mneme.git /tmp/mneme
cd /tmp/mneme
git checkout -q $commit
pip install -q --root-user-action=ignore numpy==2.4.2 scipy==1.16.3 numba==0.65.0 threadpoolctl
nproc
python studies/direct_steady_states/study.py starts /tmp/starts.npz $*
python studies/direct_steady_states/transfer.py pack /tmp/starts.npz
"
