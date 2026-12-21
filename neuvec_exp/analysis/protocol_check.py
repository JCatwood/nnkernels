"""Check the evaluation protocol of a set of runs.

    python -m neuvec_exp.analysis.protocol_check results/runs

Reports (i) runs that did not finish their training budget (stopped by the time limit),
with the number of completed iterations and the training time, and (ii) whether the runs of each
simulation scenario (kernel, d, m, seed) were scored on the same test points, i.e. share
``run.test_seed`` (the true-kernel reference included). Exits with status 1 if a problem is found.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

from .. import io


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m neuvec_exp.analysis.protocol_check",
                                description=__doc__.split("\n\n")[0])
    p.add_argument("input", type=Path, help="Runs folder (results/runs)")
    args = p.parse_args(argv)

    records = [r for r in io.read_records(args.input) if isinstance(r.get("run"), dict)]
    if not records:
        print("No run records with provenance found.")
        return 1
    problems = 0

    unfinished = []
    for r in records:
        run = r["run"]
        if run.get("stopped_early"):
            cfg = run.get("config", {})
            n_target = (cfg.get("train") or {}).get("n_iter")
            unfinished.append((r.get("kernel_sim") or r.get("data_name"), r["model"], r["m"],
                               r.get("seed"), run.get("n_iter_completed"), n_target,
                               r.get("time_total", 0) / 3600))
    print(f"Runs checked: {len(records)}")
    if unfinished:
        problems += 1
        print(f"\nStopped by the time limit ({len(unfinished)}):")
        print(f"{'scenario':26s} {'method':22s} {'m':>4s} {'seed':>5s} {'iters':>14s} {'hours':>6s}")
        for scen, model, m, seed, done, target, hours in sorted(unfinished, key=str):
            print(f"{scen:26s} {model:22s} {m:4d} {seed!s:>5s} {f'{done}/{target}':>14s} {hours:6.1f}")
    else:
        print("All runs completed their training budget.")

    groups = defaultdict(lambda: defaultdict(set))
    for r in records:
        if r.get("data_type") != "simulation":
            continue
        key = (r["kernel_sim"], r["d"], r["m"], r["seed"])
        groups[key][r["run"].get("test_seed")].add(r["model"])
    unpaired = {k: v for k, v in groups.items() if len(v) > 1 or None in v}
    if unpaired:
        problems += 1
        print(f"\nSimulation scenarios whose runs do not share one test seed ({len(unpaired)}):")
        for key, seeds in sorted(unpaired.items(), key=str):
            print(f"  kernel={key[0]} d={key[1]} m={key[2]} seed={key[3]}: "
                  + "; ".join(f"test_seed={s}: {sorted(ms)}" for s, ms in seeds.items()))
        print("  (runs from before the --test-seed option have no test seed: rerun them with"
              " FORCE=1 to score them on the common test points)")
    elif groups:
        print(f"\nPaired test points: OK ({len(groups)} simulation scenarios, one test seed each).")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
