#!/bin/bash
# Small-scale experiments on a laptop. The full runs on the cluster use sweeps/cluster.sbatch.
#
#   ./sweeps/local.sh sim            # simulation study: GP draws from known kernels
#   ./sweeps/local.sh data           # stored datasets under data/ (Argo, GHRSST, SimLarge_*)
#
# Settings are environment variables (the defaults are deliberately small):
#   METHODS   methods to run               default "NeuVec VGP"
#             (VGP VGP_SM VGP_Wilson2015Deep NeuVec NeuVec_BL_Coef SPGP)
#   SEEDS     training/test seeds          default "123"
#   sim:      KERNELS (default "MyMaternKernel"), M_VALUES (default "30"), D (default 3)
#   data:     DATASETS (default "Argo"), M (default 30)
# Options after the experiment name go to neuvec_exp.run, e.g. a very short training run:
#   ./sweeps/local.sh sim --n-iter 501
#   METHODS="NeuVec SPGP" DATASETS="Argo GHRSST" ./sweeps/local.sh data
#
# Each run writes results/runs/<name>.json. A run whose file already exists is skipped (run.py
# refuses to overwrite), so an interrupted sweep can simply be restarted. To keep a log:
#   ./sweeps/local.sh sim 2>&1 | tee results/logs/local_sim.out
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate

experiment=${1:-sim}; [ $# -gt 0 ] && shift
METHODS=${METHODS:-"NeuVec VGP"}
SEEDS=${SEEDS:-"123"}

if [ "$experiment" = sim ]; then
    KERNELS=${KERNELS:-"MyMaternKernel"}
    M_VALUES=${M_VALUES:-"30"}
    D=${D:-3}
    for seed in $SEEDS; do
        for m in $M_VALUES; do
            # Reference scores with the true kernel, on the same test points as the methods below.
            python3 -m neuvec_exp.true_kernel --kernels $KERNELS --d "$D" --m "$m" --seed "$seed"
            for kernel in $KERNELS; do
                for method in $METHODS; do
                    python3 -m neuvec_exp.run --method "$method" --kernel "$kernel" \
                        --d "$D" --m "$m" --seed "$seed" "$@"
                done
            done
        done
    done
elif [ "$experiment" = data ]; then
    DATASETS=${DATASETS:-"Argo"}
    M=${M:-30}
    for seed in $SEEDS; do
        for dataset in $DATASETS; do
            for method in $METHODS; do
                python3 -m neuvec_exp.run --method "$method" --dataset "$dataset" \
                    --m "$M" --seed "$seed" "$@"
            done
        done
    done
else
    echo "usage: $0 {sim|data} [neuvec_exp.run options]" >&2
    exit 1
fi
