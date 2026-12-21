#!/bin/bash
#SBATCH -J NeuVec
#SBATCH -o slurm_%x_%A_%a.out
#SBATCH --array=0-9                  # one array task per seed: seed = task id + 123
#SBATCH -t 12:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=2
#SBATCH --mem=16G                    # 16GB RAM per array task
#SBATCH --gres=gpu:1                 # 1 GPU per array task
#SBATCH --mail-user=jcao21@uh.edu
#SBATCH --mail-type=end

# Full-scale experiments on the Sabine cluster. Submit from the numerical/ folder
# (the settings below are read from the environment of the submitting shell):
#
#   sbatch sweeps/cluster.sbatch                                  # sim, m=30, 10 seeds, 4 kernels x 5 methods
#   EXPERIMENT=data DATASETS="Argo" sbatch --array=0-4 sweeps/cluster.sbatch        # Argo rerun (+4 more training seeds)
#   EXPERIMENT=data DATASETS="GHRSST" sbatch --array=0-4 sweeps/cluster.sbatch      # second real dataset
#   M_VALUES="10 30 50 70 90" sbatch --array=0-2 sweeps/cluster.sbatch              # error bars of the m-sweep
#   METHODS="VGP_Wilson2015Deep" KERNELS="PeriodicKernel" RUN_ARGS="--max-hours 40" \
#       sbatch --array=0-2 -t 48:00:00 sweeps/cluster.sbatch                        # slow method on its own
#
# Settings (environment variables):
#   EXPERIMENT   sim (default) | data
#   METHODS      default "VGP VGP_SM NeuVec NeuVec_BL_Coef SPGP"  (add VGP_Wilson2015Deep = DTSM, very slow)
#   sim:         KERNELS (default: all four), M_VALUES (default "30"), D (default 3)
#   data:        DATASETS (default "Argo"), M (default 30)
#   RUN_ARGS     extra options for neuvec_exp.run, e.g. "--max-hours 10"
#
# Seed 123 (array task 0) is the headline run; the other tasks repeat it with new seeds. Each run
# writes its own file in results/runs/ and a run whose file exists is skipped, so after a time-out
# the same sbatch command can be resubmitted: only the unfinished runs are redone.
# (Run `mkdir -p results/runs` and `python -m neuvec_exp.prepare.<dataset>` before submitting.)

# Load modules and environment
ml torchvision/0.20.0-foss-2023a-CUDA-12.1.1
source ./venv/bin/activate
cd "${SLURM_SUBMIT_DIR:-.}"

experiment=${EXPERIMENT:-sim}
METHODS=${METHODS:-"VGP VGP_SM NeuVec NeuVec_BL_Coef SPGP"}
seed=$((SLURM_ARRAY_TASK_ID + 123))

echo "Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "Calculated seed $seed"

if [ "$experiment" = sim ]; then
    KERNELS=${KERNELS:-"MyMaternKernel MyNSKernel_Lengthscale PeriodicKernel TransformedMaternKernel"}
    M_VALUES=${M_VALUES:-"30"}
    D=${D:-3}
    for m in $M_VALUES; do
        # Reference scores with the true kernel, on the same test points as the methods below.
        python3 -m neuvec_exp.true_kernel --kernels $KERNELS --d "$D" --m "$m" --seed "$seed"
        for kernel in $KERNELS; do
            for method in $METHODS; do
                echo "======================================"
                echo "Running: method=$method, kernel=$kernel, m=$m, seed=$seed"
                echo "======================================"
                python3 -m neuvec_exp.run --method "$method" --kernel "$kernel" \
                    --d "$D" --m "$m" --seed "$seed" ${RUN_ARGS:-}
            done
        done
    done
elif [ "$experiment" = data ]; then
    DATASETS=${DATASETS:-"Argo"}
    M=${M:-30}
    for dataset in $DATASETS; do
        for method in $METHODS; do
            echo "======================================"
            echo "Running: method=$method, data=$dataset, m=$M, seed=$seed"
            echo "======================================"
            python3 -m neuvec_exp.run --method "$method" --dataset "$dataset" \
                --m "$M" --seed "$seed" ${RUN_ARGS:-}
        done
    done
else
    echo "Unknown EXPERIMENT=$experiment (use sim or data)" >&2
    exit 1
fi
