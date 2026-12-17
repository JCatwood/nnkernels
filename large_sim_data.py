#!/usr/bin/env python3
"""Generate large simulated GP datasets for the nnkernels data pipeline.

For each of the four covariance kernels used in the current simulation study,
this script generates 10 independent zero-mean GP realizations. Each
realization has 5,000 locations drawn by Latin hypercube sampling over [0, 1]^d,
with 4,000 training observations and 1,000 test observations.

Output layout
-------------
data/SimLarge_<KernelName>/
    seed_0/
        train/x.csv
        train/y.csv
        test/x.csv
        test/y.csv
        metadata.json
    ...
    seed_9/
        ...

The saved datasets can be used with Vecc_Dataloader_Dataset in exactly the same
way as Argo, except that nearest neighbors are unrestricted by groups.

The covariance parameters follow kernel_config.py, with lengthscale parameters
reduced by a factor of three.

Example
-------
python3 large_sim_data.py

Generate only one kernel for a smoke test:
python3 large_sim_data.py --kernels MyMaternKernel --n-replicates 1 --n-total 500

Dependencies
------------
pip install scipy pandas
pip install -e pkg
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import qmc

import DeepKernelNNGP
from kernel_config import sim_kernel_config


KERNEL_NAMES = (
    "MyMaternKernel",
    "MyNSKernel_Lengthscale",
    "PeriodicKernel",
    "TransformedMaternKernel",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate large Latin-hypercube GP realizations."
    )
    parser.add_argument("--d", type=int, default=3)
    parser.add_argument("--n-replicates", type=int, default=10)
    parser.add_argument("--n-total", type=int, default=5000)
    parser.add_argument("--n-train", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--kernels",
        nargs="+",
        choices=KERNEL_NAMES,
        default=list(KERNEL_NAMES),
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "float64"),
        default="float64",
        help="Use float64 by default for stable 5000x5000 Cholesky factors.",
    )
    parser.add_argument(
        "--jitter",
        type=float,
        default=1e-8,
        help="Initial diagonal jitter added before Cholesky factorization.",
    )
    parser.add_argument(
        "--max-cholesky-attempts",
        type=int,
        default=6,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing replicate directories.",
    )
    args = parser.parse_args()

    if args.d < 1:
        parser.error("--d must be positive.")
    if args.n_replicates < 1:
        parser.error("--n-replicates must be positive.")
    if args.n_total < 2:
        parser.error("--n-total must be at least 2.")
    if not 0 < args.n_train < args.n_total:
        parser.error("--n-train must lie between 1 and n-total - 1.")
    if args.jitter <= 0:
        parser.error("--jitter must be positive.")

    return args


def downscaled_kernel_config(d: int) -> dict[str, dict[str, Any]]:
    """Return current simulation kernels with lengthscales divided by three.

    The mapping follows the argument conventions in kernel_config.py:

    * MyMaternKernel:
        ARD lengthscales 0.3 -> 0.1.
    * MyNSKernel_Lengthscale:
        the kernel's spatial lengthscale function is multiplied by 1/3 by
        shifting its log-lengthscale intercepts by -log(3). This assumes the
        first and third parameters are log-scale intercepts and the second and
        fourth are spatial slopes, consistent with the existing parameterization.
    * PeriodicKernel:
        the lengthscale parameter 0.5 -> 0.5/3; the period is unchanged.
    * TransformedMaternKernel:
        the Matérn lengthscale 0.1*sqrt(d) -> (0.1*sqrt(d))/3.
    """
    base = sim_kernel_config(d)
    log_three = math.log(3.0)

    return {
        "MyMaternKernel": {
            "class": base["MyMaternKernel"]["class"],
            "init": [1.0, [0.1 for _ in range(d)], 1.5, 0.01],
        },
        "MyNSKernel_Lengthscale": {
            "class": base["MyNSKernel_Lengthscale"]["class"],
            "init": [
                -2.0 - log_three,
                1.0,
                -1.0,
                1.0,
                0.01,
            ],
        },
        "PeriodicKernel": {
            "class": base["PeriodicKernel"]["class"],
            "init": [1.0, 0.5 / 3.0, d, 0.01],
        },
        "TransformedMaternKernel": {
            "class": base["TransformedMaternKernel"]["class"],
            "init": [d, 1.0, 0.1 * math.sqrt(d) / 3.0, 1.5, 0.01],
        },
    }


def latin_hypercube_locations(
    n: int,
    d: int,
    seed: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    sampler = qmc.LatinHypercube(d=d, seed=seed)
    locations = sampler.random(n=n)
    return torch.as_tensor(locations, dtype=dtype)


def stable_cholesky(
    covariance: torch.Tensor,
    initial_jitter: float,
    max_attempts: int,
) -> tuple[torch.Tensor, float]:
    eye = torch.eye(
        covariance.shape[-1],
        dtype=covariance.dtype,
        device=covariance.device,
    )
    jitter = initial_jitter

    for _ in range(max_attempts):
        factor, info = torch.linalg.cholesky_ex(covariance + jitter * eye)
        if int(info.max().item()) == 0:
            return factor, jitter
        jitter *= 10.0

    raise RuntimeError(
        "Cholesky factorization failed after "
        f"{max_attempts} attempts; final attempted jitter={jitter / 10.0:g}."
    )


def evaluate_covariance(
    kernel: torch.nn.Module,
    locations: torch.Tensor,
) -> torch.Tensor:
    """Evaluate a full covariance matrix while accepting common kernel APIs."""
    try:
        covariance = kernel(locations)
    except (TypeError, RuntimeError):
        covariance = kernel(locations.unsqueeze(0)).squeeze(0)

    if covariance.shape != (locations.shape[0], locations.shape[0]):
        raise ValueError(
            "Kernel returned covariance with shape "
            f"{tuple(covariance.shape)}, expected "
            f"({locations.shape[0]}, {locations.shape[0]})."
        )

    return 0.5 * (covariance + covariance.transpose(-1, -2))


def save_split(
    output_dir: Path,
    locations: np.ndarray,
    response: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
) -> None:
    train_dir = output_dir / "train"
    test_dir = output_dir / "test"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(locations[train_indices]).to_csv(
        train_dir / "x.csv", index=False, header=False
    )
    pd.DataFrame(response[train_indices]).to_csv(
        train_dir / "y.csv", index=False, header=False
    )
    pd.DataFrame(locations[test_indices]).to_csv(
        test_dir / "x.csv", index=False, header=False
    )
    pd.DataFrame(response[test_indices]).to_csv(
        test_dir / "y.csv", index=False, header=False
    )


def generate_replicate(
    kernel_name: str,
    kernel_class: type[torch.nn.Module],
    kernel_init: list[Any],
    replicate: int,
    args: argparse.Namespace,
    dtype: torch.dtype,
) -> None:
    dataset_name = f"SimLarge_{kernel_name}"
    output_dir = args.output_root / dataset_name / f"seed_{replicate}"

    if output_dir.exists() and not args.overwrite:
        print(f"Skipping existing {output_dir}")
        return

    replicate_seed = args.seed + replicate
    locations = latin_hypercube_locations(
        n=args.n_total,
        d=args.d,
        seed=replicate_seed,
        dtype=dtype,
    )

    kernel = kernel_class(*kernel_init).to(dtype=dtype)
    kernel.eval()

    with torch.no_grad():
        covariance = evaluate_covariance(kernel, locations)
        chol, used_jitter = stable_cholesky(
            covariance,
            initial_jitter=args.jitter,
            max_attempts=args.max_cholesky_attempts,
        )

        generator = torch.Generator(device="cpu")
        generator.manual_seed(replicate_seed + 100_000)
        noise = torch.randn(
            args.n_total,
            1,
            dtype=dtype,
            generator=generator,
        )
        response = chol @ noise

    split_rng = np.random.default_rng(replicate_seed + 200_000)
    permutation = split_rng.permutation(args.n_total)
    train_indices = permutation[: args.n_train]
    test_indices = permutation[args.n_train :]

    output_dir.mkdir(parents=True, exist_ok=True)
    save_split(
        output_dir=output_dir,
        locations=locations.cpu().numpy(),
        response=response.cpu().numpy(),
        train_indices=train_indices,
        test_indices=test_indices,
    )

    metadata = {
        "dataset_name": dataset_name,
        "kernel_name": kernel_name,
        "kernel_init_downscaled": kernel_init,
        "dimension": args.d,
        "n_total": args.n_total,
        "n_train": args.n_train,
        "n_test": args.n_total - args.n_train,
        "replicate": replicate,
        "location_design": "LatinHypercube",
        "location_seed": replicate_seed,
        "gp_seed": replicate_seed + 100_000,
        "split_seed": replicate_seed + 200_000,
        "mean": 0.0,
        "dtype": args.dtype,
        "cholesky_jitter": used_jitter,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(
        f"Generated {dataset_name}/seed_{replicate}: "
        f"{args.n_train} train, {args.n_total - args.n_train} test, "
        f"jitter={used_jitter:g}"
    )


def main() -> None:
    args = parse_args()
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    configs = downscaled_kernel_config(args.d)

    for kernel_name in args.kernels:
        config = configs[kernel_name]
        for replicate in range(args.n_replicates):
            generate_replicate(
                kernel_name=kernel_name,
                kernel_class=config["class"],
                kernel_init=config["init"],
                replicate=replicate,
                args=args,
                dtype=dtype,
            )


if __name__ == "__main__":
    main()
