"""Gather result records into one JSON-Lines file (the format of results.txt).

    python -m neuvec_exp.collect                                  # results/runs -> stdout
    python -m neuvec_exp.collect results/runs -o results/results.txt
    python -m neuvec_exp.collect logs/*.out -o results/results.txt --append

Inputs may be run folders, single ``.json`` records, JSON-Lines files, or raw
logs containing ``>>>``/``<<<`` blocks. Only the summary fields are written
(the ``run`` provenance section stays in the per-run files).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from . import io
from .paths import RUNS_DIR


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m neuvec_exp.collect", description=__doc__.split("\n\n")[0])
    p.add_argument("inputs", nargs="*", type=Path, default=[RUNS_DIR])
    p.add_argument("-o", "--output", type=Path, help="Output file (default: stdout)")
    p.add_argument("--append", action="store_true", help="Append instead of overwriting")
    args = p.parse_args(argv)

    records = io.read_records(*args.inputs)
    keys = Counter(
        (r.get("data_type"), io.scenario_key(r), r.get("model"), r.get("d"), r.get("m"), r.get("seed"))
        for r in records
    )
    for key, count in keys.items():
        if count > 1:
            print(f"warning: {count} records for {key}", file=sys.stderr)

    n = io.write_jsonl(records, args.output, append=args.append)
    if args.output:
        print(f"Wrote {n} records to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
