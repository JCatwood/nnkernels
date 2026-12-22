"""Train and evaluate one method on one scenario.

Simulation study (GP draws from a known kernel)::

    python -m neuvec_exp.run --method NeuVec --kernel MyMaternKernel --d 3 --m 30

Stored datasets under ``data/`` (Argo, GHRSST, SimLarge_*)::

    python -m neuvec_exp.run --method VGP --dataset Argo --m 30

Each run writes ``results/runs/<run name>.json`` (metrics, model specs, full
configuration and training log) and prints the summary record between
``>>>`` and ``<<<`` lines. Gather runs into a table input with
``python -m neuvec_exp.collect``.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import sys
from pathlib import Path

from . import io
from .config import (
    SIM_KERNEL_NAMES, RunConfig, dataset_preset, default_train_config, sim_kernel_config,
)
from .data import DatasetLoader, SimulationLoader, count_replicates
from .models import METHODS, NET_SIZES, ModelOptions, build_model
from .paths import RUNS_DIR
from .train import evaluate, train
from .utils import git_commit, select_device, set_seed

TRAIN_FLAGS = {  # CLI flag -> TrainConfig field
    "n_iter": int, "batch_size": int, "n_test": int, "lr": float, "lr_min": float,
    "weight_decay": float, "dropout": float, "max_hours": float, "log_every": int,
    "warmup_iters": int,
}


def _dim(text: str):
    """Network-size argument: ``auto`` or a positive integer."""
    if text == "auto":
        return text
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected 'auto' or a positive integer, got {text!r}")
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m neuvec_exp.run",
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--m", type=int, default=30,
                   help="Conditioning-set size (for SPGP also the number of pseudo-inputs)")
    scen = p.add_mutually_exclusive_group(required=True)
    scen.add_argument("--kernel", choices=SIM_KERNEL_NAMES,
                      help="Simulation study with this data-generating kernel")
    scen.add_argument("--dataset", help="Dataset folder under data/ (e.g. Argo, GHRSST, SimLarge_MyMaternKernel)")
    p.add_argument("--d", type=int,
                   help="Input dimension (required for --kernel; inferred from the data for --dataset)")
    p.add_argument("--n-replicates", type=int,
                   help="Use replicates seed_0..seed_{n-1}; all found if omitted")
    p.add_argument("--seed", type=int, default=123, help="Seed for Python, NumPy and PyTorch")
    p.add_argument("--test-seed", type=int,
                   help="Seed for the simulated test points (default: --seed, so that all methods "
                        "and the true-kernel reference are scored on the same points)")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--net-size", choices=tuple(NET_SIZES),
                   help="NeuVec network size; if omitted: dataset preset, else big on GPU / small on CPU")

    p.add_argument("--latent-dim", type=_dim, default=None, metavar="{N,auto}",
                   help="NeuVec latent (pooled) dimension; default: from --net-size; auto: grows with m")
    p.add_argument("--middle-dim", type=_dim, default=None, metavar="{N,auto}",
                   help="NeuVec hidden width; default: from --net-size; auto: 128")

    t = p.add_argument_group("training (defaults depend on device and scenario, see config.py)")
    for name, typ in TRAIN_FLAGS.items():
        t.add_argument("--" + name.replace("_", "-"), type=typ, default=None)

    o = p.add_argument_group("output")
    o.add_argument("--output-dir", type=Path, default=RUNS_DIR)
    o.add_argument("--tag", default="", help="Suffix appended to the run name")
    o.add_argument("--overwrite", action="store_true", help="Replace an existing result file")
    o.add_argument("--no-save", action="store_true", help="Only print the result")
    return p


def make_config(args: argparse.Namespace) -> RunConfig:
    scenario = "simulation" if args.kernel else "data"
    if scenario == "simulation" and args.d is None:
        raise SystemExit("--d is required with --kernel")
    if scenario == "simulation" and args.n_replicates is not None:
        raise SystemExit("--n-replicates only applies to --dataset")

    device = select_device(args.device)
    train_cfg = default_train_config(scenario, device.type)
    overrides = {k: getattr(args, k) for k in TRAIN_FLAGS if getattr(args, k) is not None}
    train_cfg = dataclasses.replace(train_cfg, **overrides)

    cfg = RunConfig(
        method=args.method, scenario=scenario, m=args.m, d=args.d,
        kernel=args.kernel, dataset=args.dataset, seed=args.seed,
        test_seed=args.test_seed if args.test_seed is not None else args.seed,
        device=device.type, train=train_cfg,
        latent_dim=args.latent_dim, middle_dim=args.middle_dim,
    )
    if scenario == "data":
        cfg.preset = dataset_preset(args.dataset)
        found = count_replicates(args.dataset)
        if args.n_replicates is not None and args.n_replicates > max(found, 1):
            raise SystemExit(f"--n-replicates {args.n_replicates} > {found} replicates found")
        cfg.n_replicates = args.n_replicates or max(found, 1)
    cfg.net_size = args.net_size or cfg.preset.net_size or ("big" if device.type == "cuda" else "small")
    return cfg


def run_name(cfg: RunConfig, tag: str = "") -> str:
    if cfg.scenario == "simulation":
        name = f"sim_{cfg.kernel}_{cfg.method}_d{cfg.d}_m{cfg.m}_seed{cfg.seed}"
    else:
        name = f"data_{cfg.dataset}_{cfg.method}_m{cfg.m}_seed{cfg.seed}"
    return f"{name}_{tag}" if tag else name


def make_loader(cfg: RunConfig, device):
    if cfg.scenario == "simulation":
        kernel = sim_kernel_config(cfg.d)[cfg.kernel]
        return SimulationLoader(kernel["class"], kernel["init"], cfg.d, "y", device=device)
    pre = cfg.preset
    seeds = range(cfg.n_replicates) if count_replicates(cfg.dataset) > 0 else None
    return DatasetLoader(
        cfg.dataset, seeds, pre.cross_group_nn, pre.group_ind_col,
        pre.max_nobs_per_group, pre.nn_lengthscale,
    )


def run(cfg: RunConfig) -> io.Record:
    """Train and evaluate according to ``cfg``; return the result record."""
    import torch

    device = torch.device(cfg.device)
    set_seed(cfg.seed)
    loader = make_loader(cfg, device)
    if cfg.scenario == "data":
        if cfg.d is not None and cfg.d != loader.d:
            raise SystemExit(f"--d {cfg.d} does not match the data dimension {loader.d}")
        cfg.d = loader.d

    model, model_specs = build_model(cfg.method, ModelOptions(
        d=cfg.d, m=cfg.m, net_size=cfg.net_size,
        nn_mean=cfg.preset.nn_mean, dropout=cfg.train.dropout,
        latent_dim=cfg.latent_dim, middle_dim=cfg.middle_dim,
    ))
    result = train(model, loader, cfg.m, cfg.train, device, cfg.scenario)
    scores = evaluate(model, loader, cfg.m, device, cfg.scenario, n_test=cfg.train.n_test,
                      test_seed=cfg.test_seed)

    if cfg.scenario == "simulation":
        record = {"data_type": "simulation", "kernel_sim": cfg.kernel}
    else:
        record = {"data_type": "data", "data_name": cfg.dataset,
                  "n_replicates": loader.n_replicates}
    record.update({
        "model": cfg.method, "d": cfg.d, "m": cfg.m, "seed": cfg.seed,
        **scores,
        "model_specs": model_specs,
        "time_total": result.time_total,
    })
    record["run"] = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "command": " ".join(["python -m neuvec_exp.run", *sys.argv[1:]]),
        "test_seed": cfg.test_seed if cfg.scenario == "simulation" else None,
        "n_iter_completed": result.n_iter_completed,
        "stopped_early": result.stopped_early,
        "config": cfg.to_dict(),
        "train_log": result.log,
    }
    return record


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    cfg = make_config(args)
    name = run_name(cfg, args.tag)
    out_path = args.output_dir / f"{name}.json"
    if not args.no_save and out_path.exists() and not args.overwrite:
        raise SystemExit(f"{out_path} exists; pass --overwrite or --tag to keep both")

    record = run(cfg)
    record["run"]["name"] = name
    print(io.format_block(record), flush=True)
    if not args.no_save:
        print(f"Saved {io.save_record(record, out_path)}")


if __name__ == "__main__":
    main()
