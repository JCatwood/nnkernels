"""Predictive scores for Gaussian predictions ``N(y_pred, y_sd^2)``.

Pointwise scores return a tensor with the shape of the inputs; the
``summarize_*`` helpers reduce them to ``(mean, standard error)`` pairs.
"""

from __future__ import annotations

import math

import torch

EPS = 1e-6
METRICS = ("NLL", "CRPS", "MSE", "Coverage95")


# ---------------------------------------------------------------- pointwise


def nll(y_pred, y_true, y_sd, eps: float = EPS):
    y_sd = y_sd.clamp_min(eps)
    return (
        0.5 * ((y_true - y_pred) / y_sd) ** 2
        + 0.5 * math.log(2.0 * math.pi)
        + torch.log(y_sd)
    )


def crps(y_pred, y_true, y_sd, eps: float = EPS):
    y_sd = y_sd.clamp_min(eps)
    z = (y_true - y_pred) / y_sd
    pdf = torch.exp(-0.5 * z ** 2) / math.sqrt(2.0 * math.pi)
    cdf = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
    return y_sd * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / math.sqrt(math.pi))


def squared_error(y_pred, y_true):
    return (y_pred - y_true) ** 2


def covered_95(y_pred, y_true, y_sd, eps: float = EPS):
    y_sd = y_sd.clamp_min(eps)
    lower = y_pred - 1.96 * y_sd
    upper = y_pred + 1.96 * y_sd
    return ((y_true >= lower) & (y_true <= upper)).to(y_pred.dtype)


def nll_loss(y_pred, y_true, y_sd):
    """Training objective: mean Vecchia negative log-likelihood."""
    return nll(y_pred, y_true, y_sd).mean()


# ---------------------------------------------------------------- summaries


def mean_se(scores):
    """Sample mean and its standard error ``sd / sqrt(n)`` (NaN when n <= 1)."""
    scores = scores.reshape(-1)
    n = scores.numel()
    mean = scores.mean()
    if n <= 1:
        se = torch.full_like(mean, float("nan"))
    else:
        se = scores.std(unbiased=True) / math.sqrt(n)
    return mean, se


def proportion_se(indicators):
    """Proportion and its binomial standard error ``sqrt(p(1-p)/n)``."""
    p = indicators.mean()
    n = indicators.numel()
    if n <= 1:
        se = torch.full_like(p, float("nan"))
    else:
        se = torch.sqrt(p * (1.0 - p) / n)
    return p, se


def summarize_points(y_pred, y_true, y_sd) -> dict:
    """``{metric: (mean, se)}`` over the test points of one batch."""
    return {
        "NLL": mean_se(nll(y_pred, y_true, y_sd)),
        "CRPS": mean_se(crps(y_pred, y_true, y_sd)),
        "MSE": mean_se(squared_error(y_pred, y_true)),
        "Coverage95": proportion_se(covered_95(y_pred, y_true, y_sd)),
    }


def summarize_replicates(per_rep: list[dict], sizes: list[int]) -> dict:
    """Pool per-replicate summaries.

    The mean is weighted by the replicate test-set size (i.e. the mean over
    all test points); the standard error is computed across replicate means.
    """
    pooled = {}
    n_total = sum(sizes)
    for name in METRICS:
        values = [rep[name][0] for rep in per_rep]
        total = torch.zeros_like(values[0])
        for value, n in zip(values, sizes):
            total += value * n
        _, se = mean_se(torch.stack(values))
        pooled[name] = (total / n_total, se)
    return pooled


def to_record_fields(summary: dict) -> dict:
    """Flatten ``{metric: (mean, se)}`` into the result-record keys.

    Coverage is reported in percent, as in the paper.
    """
    out = {}
    for name in METRICS:
        mean, se = summary[name]
        scale = 100.0 if name == "Coverage95" else 1.0
        out[name] = scale * float(mean)
        out[f"{name}_SE"] = scale * float(se)
    return out
