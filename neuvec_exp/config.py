"""Experiment settings: simulation kernels, dataset presets and training defaults.

Everything that used to be hard-coded in ``main.py`` / ``parse_args.py``
(device-dependent iteration counts, Argo neighbour-search options, ...) lives
here so that a run is fully described by a :class:`RunConfig`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional, Union

import NeuVec

# --------------------------------------------------------------------------
# Simulation kernels
# --------------------------------------------------------------------------

SIM_KERNEL_NAMES = (
    "MyMaternKernel",
    "MyNSKernel_Lengthscale",
    "PeriodicKernel",
    "TransformedMaternKernel",
)


def sim_kernel_config(d: int) -> dict:
    """Kernel class and constructor arguments of each data-generating kernel."""
    return {
        "MyMaternKernel": {
            "class": NeuVec.MyMaternKernel,
            "init": [1.0, [0.3 for _ in range(d)], 1.5, 0.01],
        },
        "MyNSKernel_Lengthscale": {
            "class": NeuVec.MyNSKernel_Lengthscale,
            "init": [-2.0, 1.0, -1.0, 1.0, 0.01],
        },
        "PeriodicKernel": {
            "class": NeuVec.PeriodicKernel,
            "init": [1.0, 0.5, d, 0.01],
        },
        "TransformedMaternKernel": {
            "class": NeuVec.TransformedMaternKernel,
            "init": [d, 1.0, 0.1 * (d ** 0.5), 1.5, 0.01],
        },
    }


# --------------------------------------------------------------------------
# Real / stored datasets
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DatasetPreset:
    """Dataset-specific options for runs on data stored under ``data/<name>``.

    Attributes
    ----------
    net_size:
        Network-size key in :data:`neuvec_exp.models.NET_SIZES`; ``None``
        picks ``"big"`` on GPU and ``"small"`` on CPU.
    nn_mean:
        Use a neural-network mean (``NNMean``) instead of a constant mean.
    cross_group_nn:
        Restrict conditioning sets to points from *other* groups (e.g. other
        Argo floats). The group id is column ``group_ind_col`` of ``x.csv``.
    max_nobs_per_group:
        Upper bound of points per group; sets the extra neighbour search.
    nn_lengthscale:
        Per-coordinate scaling applied before the nearest-neighbour search.
    """

    net_size: Optional[str] = None
    nn_mean: bool = False
    cross_group_nn: bool = False
    group_ind_col: Optional[int] = None
    max_nobs_per_group: Optional[int] = None
    nn_lengthscale: Optional[tuple] = None


DATASET_PRESETS: dict[str, DatasetPreset] = {
    "Argo": DatasetPreset(
        net_size="Argo",
        nn_mean=True,
        cross_group_nn=True,
        group_ind_col=-1,
        max_nobs_per_group=200,
        nn_lengthscale=(0.1372, 0.1310, 0.0244, 0.2053),
    ),
    "GHRSST": DatasetPreset(net_size="GHRSST", nn_mean=True),
}


def dataset_preset(name: str) -> DatasetPreset:
    """Preset for ``name``; datasets without one (e.g. SimLarge_*) use defaults."""
    return DATASET_PRESETS.get(name, DatasetPreset())


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


@dataclass
class TrainConfig:
    n_iter: int
    batch_size: int
    n_test: int  # number of test points drawn in simulation mode
    lr: float = 1e-3
    lr_min: float = 1e-5  # eta_min of the cosine schedule
    weight_decay: float = 1e-4
    dropout: float = 0.0
    max_hours: float = 8.0
    warmup_iters: int = 0  # anchored NeuVec: iterations with the networks frozen (base kernel only)
    log_every: int = 1000


def default_train_config(scenario: str, device_type: str) -> TrainConfig:
    """Defaults used in the paper (they depend on the device and the scenario)."""
    gpu = device_type == "cuda"
    batch_size = 2048 if gpu else 1024
    data = scenario == "data"
    return TrainConfig(
        n_iter=60001 if gpu else 3001,
        batch_size=batch_size,
        n_test=batch_size * 10,
        lr_min=1e-4 if data else 1e-5,
        dropout=0.3 if data else 0.0,
    )


@dataclass
class RunConfig:
    """Everything that defines one experiment run."""

    method: str
    scenario: str  # "simulation" or "data"
    m: int
    d: Optional[int] = None
    kernel: Optional[str] = None  # simulation scenario
    dataset: Optional[str] = None  # data scenario
    n_replicates: Optional[int] = None
    seed: int = 123
    test_seed: Optional[int] = None  # simulation test points; None -> use ``seed``
    device: str = "cpu"
    net_size: Optional[str] = None
    latent_dim: Optional[Union[int, str]] = None  # None: net_size preset; "auto"; or an int
    middle_dim: Optional[Union[int, str]] = None
    train: Optional[TrainConfig] = None
    preset: DatasetPreset = field(default_factory=DatasetPreset)

    def to_dict(self) -> dict:
        return asdict(self)
