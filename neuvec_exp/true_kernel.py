"""Reference scores of the Vecchia predictor with the true (data-generating) kernel.

    python -m neuvec_exp.true_kernel --d 3 --m 30

Writes one record per simulation kernel (model name ``VGP_true``) to
``results/runs/`` and prints them between ``>>>``/``<<<`` markers.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import torch

import NeuVec

from . import io, metrics
from .config import SIM_KERNEL_NAMES, default_train_config, sim_kernel_config
from .data import SimulationLoader
from .paths import RUNS_DIR
from .utils import fixed_torch_seed, git_commit, select_device, set_seed


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m neuvec_exp.true_kernel",
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--d", type=int, default=3, help="Input dimension")
    p.add_argument("--m", type=int, default=30, help="Conditioning-set size")
    p.add_argument("--kernels", nargs="+", choices=SIM_KERNEL_NAMES, default=list(SIM_KERNEL_NAMES))
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--test-seed", type=int,
                   help="Seed for the simulated test points (default: --seed; must match the runs it is compared with)")
    p.add_argument("--n-test", type=int, help="Test points (default: 10 x training batch size)")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--output-dir", type=Path, default=RUNS_DIR)
    p.add_argument("--no-save", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    device = select_device(args.device)
    n_test = args.n_test or default_train_config("simulation", device.type).n_test
    kernels = sim_kernel_config(args.d)

    for name in args.kernels:
        set_seed(args.seed)
        KernelCls, init = kernels[name]["class"], kernels[name]["init"]
        loader = SimulationLoader(KernelCls, init, args.d, "y", device=device)
        model = NeuVec.GPVecchia(NeuVec.ZeroMean, KernelCls, [], init).to(device)
        model.eval()
        test_seed = args.test_seed if args.test_seed is not None else args.seed
        with torch.no_grad(), fixed_torch_seed(test_seed):
            X, y, target = loader.get_test_batch(size=n_test, m=args.m)
            y_pred, y_sd = model(X.to(device), y.to(device))
            scores = metrics.to_record_fields(
                metrics.summarize_points(y_pred, target.to(device), y_sd)
            )
        run_name = f"sim_{name}_VGP_true_d{args.d}_m{args.m}_seed{args.seed}"
        record = {
            "data_type": "simulation", "kernel_sim": name, "model": "VGP_true",
            "d": args.d, "m": args.m, "seed": args.seed,
            **scores,
            "model_specs": {
                "MeanClass": "ZeroMean", "mean_class_init": [],
                "CovClass": KernelCls.__name__, "cov_class_init": init,
            },
            "time_total": 0,
            "run": {
                "name": run_name,
                "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                "git_commit": git_commit(),
                "n_test": n_test,
                "test_seed": test_seed,
                "device": device.type,
            },
        }
        print(io.format_block(record), flush=True)
        if not args.no_save:
            print(f"Saved {io.save_record(record, args.output_dir / f'{run_name}.json')}")


if __name__ == "__main__":
    main()
