#!/bin/sh
# Runs `oscillation.py classify --betse` on the committed run files as a Hugging Face CPU job.
# The record comes back in the job's log between the lines @@RECORD and @@END, followed by its SHA-256.
# usage: cloud_classify.sh <commit> [more arguments for classify, such as --only T4 --part 1/4]
# Then:  hf jobs logs <id> > job.log
#        sed -n '/^@@RECORD$/,/^@@END$/p' job.log | sed '1d;$d' > oscillation.json
#        sha256sum oscillation.json        # must be the hash on the log's last line
# TIMEOUT sets the job's time limit (default 3h).
set -eu
commit=$1
shift
more="$*"
hf jobs run --detach --flavor cpu-upgrade --timeout "${TIMEOUT:-3h}" python:3.12 sh -c "
set -e
git clone -q https://github.com/bshepp/mneme.git /tmp/mneme
cd /tmp/mneme
git checkout -q $commit
pip install -q --root-user-action=ignore numpy==2.4.2 scipy==1.16.3 numba==0.65.0 threadpoolctl
nproc
python studies/several_tissues/oscillation.py classify studies/several_tissues/runs --betse --jobs 8 $more --out /tmp/record.json > /tmp/summary.json
echo @@RECORD
cat /tmp/record.json
echo @@END
sha256sum /tmp/record.json
"
