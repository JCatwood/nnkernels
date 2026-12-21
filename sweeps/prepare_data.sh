#!/bin/bash
# Create the datasets under data/ (git-ignored) that the experiments read.
#
#   ./sweeps/prepare_data.sh                  # all three
#   ./sweeps/prepare_data.sh argo ghrsst      # a subset: argo | ghrsst | simlarge
#
#   argo      Argo temperature profiles, Gulf Stream, February 2010-2026 (17 replicates);
#             downloads with argopy, normalization from the training splits only
#   ghrsst    NOAA OISST v2.1 sea surface temperature, December 1 of 2006-2025 (20 replicates);
#             downloads from NOAA ERDDAP
#   simlarge  large simulated GP datasets: 4 kernels x 10 replicates, 4000 train / 1000 test
#             (generated locally, no network needed)
#
# argo and ghrsst need internet access. On the cluster, run this on a login node (compute nodes
# often have no network) or prepare data/ on the laptop and copy it over; sbatch jobs then only read it.
# Existing downloads in data/*_raw are reused. Options for one dataset go directly to its module,
# e.g. python -m neuvec_exp.prepare.simlarge --kernels MyMaternKernel --n-replicates 1 --n-total 500
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
[ -f venv/bin/activate ] && source venv/bin/activate

datasets=("$@"); [ ${#datasets[@]} -gt 0 ] || datasets=(argo ghrsst simlarge)
for name in "${datasets[@]}"; do
    case "$name" in
        argo|ghrsst|simlarge) echo "Preparing $name ..."; python3 -m "neuvec_exp.prepare.$name" || exit 1 ;;
        *) echo "usage: $0 [argo] [ghrsst] [simlarge]" >&2; exit 1 ;;
    esac
done
