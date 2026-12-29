#!/bin/bash
# one job at a time, never more than 3.5 GB, first in line to be stopped
cd ~/.cache/fsc-vctk || exit 1; export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=2
exec flock job.lock systemd-run --user --scope -q -p MemoryMax=${MEM:-3500M} -p MemorySwapMax=0 -p OOMPolicy=kill choom -n 900 -- gpu/bin/python -u -W ignore "$@"
