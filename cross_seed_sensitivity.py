#!/usr/bin/env python3
"""Aggregate seed-sensitivity JSON records into Markdown tables.

Each nonempty line of the input file should be a JSON object containing
``kernel_sim``, ``model``, and one or more supported performance statistics.
The dispersion is computed across runs for each kernel/model combination.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


KERNEL_LABELS = {
    "MyMaternKernel": "MT15",
    "MyNSKernel_Lengthscale": "RangeNS",
    "PeriodicKernel": "Periodic",
    "TransformedMaternKernel": "DTMT15",
}
KERNEL_ORDER = list(KERNEL_LABELS)

MODEL_LABELS = {
    "VGP": "MT15",
    "VGP_SM": "SM",
    "DeepKernelNNGP": "NeuVec",
    "DeepKernelNNGP_BL_Coef": "NeuVec-AB",
    "SPGP": "SPGP",
}
MODEL_ORDER = list(MODEL_LABELS)
EXCLUDED_MODELS = {"VGP_Wilson2015Deep"}

METRIC_LABELS = {
    "MSE": "MSE",
    "CRPS": "CRPS",
    "NLL": "NLL",
    "Coverage95": "95 percent predictive interval coverage",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute across-run means and standard errors/deviations for each "
            "simulation kernel and model, and write Markdown tables."
        )
    )
    parser.add_argument("input", type=Path, help="JSON-lines results file")
    parser.add_argument(
        "-o", "--output", type=Path, help="output Markdown file (default: stdout)"
    )
    parser.add_argument(
        "--dispersion",
        choices=("se", "sd"),
        default="se",
        help="report standard error (se, default) or standard deviation (sd)",
    )
    parser.add_argument(
        "--digits", type=int, default=3, help="decimal places (default: 3)"
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=tuple(METRIC_LABELS),
        default=list(METRIC_LABELS),
        help="statistics to include (default: all four)",
    )
    parser.add_argument(
        "--show-n",
        action="store_true",
        help="append the number of runs n to every nonempty cell",
    )
    return parser.parse_args()


def read_records(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                value = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on nonempty line {line_number}: {exc.msg}"
                ) from exc
            if not isinstance(value, dict):
                raise ValueError(f"Line {line_number} is not a JSON object")
            records.append(value)
    if not records:
        raise ValueError("No JSON records were found")
    return records


def summarize(
    records: list[dict], metrics: list[str]
) -> dict[tuple[str, str, str], list[float]]:
    values: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for index, record in enumerate(records, start=1):
        kernel = record.get("kernel_sim")
        model = record.get("model")

        if model in EXCLUDED_MODELS:
            continue
        if kernel not in KERNEL_LABELS or model not in MODEL_LABELS:
            # Ignore unrelated scenarios/models while keeping the requested table fixed.
            continue

        for metric in metrics:
            if metric not in record:
                raise ValueError(f"Record {index} is missing {metric!r}")
            try:
                value = float(record[metric])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Record {index} has a nonnumeric value for {metric!r}"
                ) from exc
            if not math.isfinite(value):
                raise ValueError(f"Record {index} has a nonfinite {metric!r}")
            values[(metric, kernel, model)].append(value)
    return values


def format_cell(
    values: list[float], dispersion: str, digits: int, show_n: bool
) -> str:
    if not values:
        return "--"

    mean = statistics.fmean(values)
    if len(values) < 2:
        spread_text = "NA"
    else:
        sd = statistics.stdev(values)
        spread = sd / math.sqrt(len(values)) if dispersion == "se" else sd
        spread_text = f"{spread:.{digits}f}"

    n_text = f", *n* = {len(values)}" if show_n else ""
    return f"{mean:.{digits}f}<br>*({spread_text})*{n_text}"


def make_markdown(
    summaries: dict[tuple[str, str, str], list[float]],
    metrics: list[str],
    dispersion: str,
    digits: int,
    show_n: bool,
) -> str:
    spread_label = "standard error" if dispersion == "se" else "standard deviation"
    abbreviation = "SE" if dispersion == "se" else "SD"
    sections: list[str] = []

    for metric in metrics:
        lines = [
            f"### {METRIC_LABELS[metric]}",
            "",
            f"Mean with across-run {spread_label} in parentheses.",
            "",
            "| Simulation scenario | "
            + " | ".join(MODEL_LABELS[m] for m in MODEL_ORDER)
            + " |",
            "| :-- | " + " | ".join(":--:" for _ in MODEL_ORDER) + " |",
        ]
        for kernel in KERNEL_ORDER:
            cells = [
                format_cell(
                    summaries.get((metric, kernel, model), []),
                    dispersion,
                    digits,
                    show_n,
                )
                for model in MODEL_ORDER
            ]
            lines.append(
                f"| {KERNEL_LABELS[kernel]} | " + " | ".join(cells) + " |"
            )
        sections.append("\n".join(lines))

    note = (
        f"*Each cell reports the across-run mean, with {abbreviation} on the "
        "second line. `VGP_Wilson2015Deep` is excluded.*"
    )
    return "\n\n".join(sections + [note]) + "\n"


def main() -> int:
    args = parse_args()
    if args.digits < 0:
        raise ValueError("--digits must be nonnegative")

    records = read_records(args.input)
    summaries = summarize(records, args.metrics)
    markdown = make_markdown(
        summaries,
        args.metrics,
        args.dispersion,
        args.digits,
        args.show_n,
    )

    if args.output:
        args.output.write_text(markdown, encoding="utf-8")
    else:
        sys.stdout.write(markdown)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)