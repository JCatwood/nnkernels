"""Training with the Vecchia likelihood, and held-out evaluation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from . import metrics
from .config import TrainConfig
from .utils import fixed_torch_seed


@dataclass
class TrainResult:
    time_total: float
    n_iter_completed: int
    stopped_early: bool
    # One entry per log step: iteration, loss, learning rate, and the
    # seconds elapsed since the previous log step.
    log: list = field(default_factory=list)


def train(model, loader, m: int, cfg: TrainConfig, device, scenario: str) -> TrainResult:
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.n_iter, eta_min=cfg.lr_min
    )
    model.to(device)
    model.train()

    batch_size = cfg.batch_size
    if scenario == "data":
        batch_size = min(batch_size, loader.offset_train[-1])

    # Warm-up (anchored NeuVec): train only the base kernel and mean first.
    warmup = cfg.warmup_iters if getattr(model, "base_kernel", None) is not None else 0
    if warmup > 0:
        model.set_networks_trainable(False)

    log = []
    stopped_early = False
    n_done = 0
    t_begin = t_last = time.perf_counter()
    for it in range(cfg.n_iter):
        if warmup > 0 and it == warmup:
            model.set_networks_trainable(True)
        X, y, target = loader.get_minibatch(size=batch_size, m=m)
        X, y, target = X.to(device), y.to(device), target.to(device)

        optimizer.zero_grad()
        y_pred, y_sd = model(X, y)
        loss = metrics.nll_loss(y_pred, target, y_sd)
        loss.backward()
        optimizer.step()
        scheduler.step()
        n_done = it + 1

        if it % cfg.log_every == 0:
            now = time.perf_counter()
            elapsed, t_last = now - t_last, now
            lr = optimizer.param_groups[0]["lr"]
            loss_value = loss.detach().item()
            print(f"Elapsed time: {elapsed} seconds", flush=True)
            print(f"Current LR: {lr}", flush=True)
            print(f"Loss after {it} iterations is {loss_value}", flush=True)
            log.append({"iter": it, "loss": loss_value, "lr": lr, "elapsed": elapsed})
        if time.perf_counter() - t_begin > 3600 * cfg.max_hours:
            print(f"Stopping early after {it + 1} iterations due to time limit.", flush=True)
            stopped_early = True
            break

    return TrainResult(time.perf_counter() - t_begin, n_done, stopped_early, log)


@torch.no_grad()
def evaluate(model, loader, m: int, device, scenario: str, n_test: int = 10240,
             test_seed: int | None = None) -> dict:
    """Held-out scores as record fields (``NLL``, ``NLL_SE``, ...).

    Simulation: one batch of ``n_test`` fresh test points (drawn with
    ``test_seed`` if given, so that all methods are scored on the same points);
    SEs over points.
    Data: all test points of every replicate; means pooled over points and
    SEs computed across replicates.
    """
    model.eval()
    if scenario == "simulation":
        if test_seed is None:
            X, y, target = loader.get_test_batch(size=n_test, m=m)
        else:
            with fixed_torch_seed(test_seed):
                X, y, target = loader.get_test_batch(size=n_test, m=m)
        y_pred, y_sd = model(X.to(device), y.to(device))
        summary = metrics.summarize_points(y_pred, target.to(device), y_sd)
    else:
        per_rep, sizes = [], []
        for k in range(loader.n_replicates):
            X, y, target = loader.get_test_batch(rep_ind=[k], m=m)
            y_pred, y_sd = model(X.to(device), y.to(device))
            per_rep.append(metrics.summarize_points(y_pred, target.to(device), y_sd))
            sizes.append(y_pred.numel())
        summary = metrics.summarize_replicates(per_rep, sizes)
    return metrics.to_record_fields(summary)
