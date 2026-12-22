"""Create the MT15 training-time table (by method and m).

    python -m neuvec_exp.analysis.timing results/timing.txt       # legacy logs
    python -m neuvec_exp.analysis.timing results/runs             # run records

The input is either a training log in which each run is introduced by a
``Running: method=..., kernel=..., m=...`` line (as printed by the sweep
scripts), or a folder / file of run records with a ``run.train_log``.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from .. import io
from ..labels import METHOD_LABELS


METHOD_ORDER = ("VGP", "VGP_SM", "NeuVec", "NeuVec_Anchor", "NeuVec_BL_Coef", "SPGP", "VGP_Wilson2015Deep")
METHOD_NAMES = {m: METHOD_LABELS[m] for m in METHOD_ORDER}
DEFAULT_M_VALUES = (10, 30, 50, 70, 90)
MT15_KERNEL = "MyMaternKernel"

RUN_RE = re.compile(
    r"Running:\s*method=(?P<method>[^,\s]+),\s*"
    r"kernel=(?P<kernel>[^,\s]+),\s*m=(?P<m>\d+)"
)
ELAPSED_RE = re.compile(
    r"Elapsed time:\s*(?P<seconds>"
    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    r")\s*seconds"
)
LOSS_RE = re.compile(r"Loss after\s*(?P<iteration>\d+)\s*iterations")


def parse_timings(
    path: Path,
    kernel: str,
    iteration: int,
) -> dict[tuple[str, int], float]:
    """Return elapsed seconds keyed by (raw method name, m).

    Each recorded value is the most recent ``Elapsed time`` preceding the
    requested ``Loss after ... iterations`` line in the same run block.
    """
    timings: dict[tuple[str, int], float] = {}
    current_run: tuple[str, str, int] | None = None
    latest_elapsed: float | None = None

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            run_match = RUN_RE.search(line)
            if run_match:
                current_run = (
                    io.canonical_method(run_match.group("method")),
                    run_match.group("kernel"),
                    int(run_match.group("m")),
                )
                latest_elapsed = None
                continue

            if current_run is None:
                continue

            elapsed_match = ELAPSED_RE.search(line)
            if elapsed_match:
                latest_elapsed = float(elapsed_match.group("seconds"))
                continue

            loss_match = LOSS_RE.search(line)
            if not loss_match or int(loss_match.group("iteration")) != iteration:
                continue

            method, run_kernel, m_value = current_run
            if run_kernel != kernel:
                continue
            if latest_elapsed is None:
                raise ValueError(
                    f"Line {line_number}: found the {iteration}-iteration loss "
                    "without a preceding elapsed time in the same run."
                )

            key = (method, m_value)
            if key in timings:
                raise ValueError(
                    f"Duplicate timing for method={method}, kernel={kernel}, "
                    f"m={m_value}."
                )
            timings[key] = latest_elapsed

    return timings


def timings_from_records(
    path: Path,
    kernel: str,
    iteration: int,
) -> dict[tuple[str, int], float]:
    """Same as :func:`parse_timings`, from run records' ``run.train_log``."""
    timings: dict[tuple[str, int], float] = {}
    for record in io.read_records(path):
        if record.get("data_type") != "simulation" or record.get("kernel_sim") != kernel:
            continue
        log = record.get("run", {}).get("train_log", [])
        elapsed = [entry["elapsed"] for entry in log if entry["iter"] == iteration]
        if not elapsed:
            continue
        key = (record["model"], int(record["m"]))
        if key in timings:
            raise ValueError(f"Duplicate timing for method={key[0]}, kernel={kernel}, m={key[1]}.")
        timings[key] = elapsed[0]
    return timings


def latex_escape(text: str) -> str:
    """Escape text that may appear in a LaTeX table cell."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(character, character) for character in text)


def format_value(
    timings: dict[tuple[str, int], float],
    method: str,
    m_value: int,
    digits: int,
) -> str:
    value = timings.get((method, m_value))
    return "--" if value is None else f"{value:.{digits}f}"


def render_latex(
    timings: dict[tuple[str, int], float],
    m_values: tuple[int, ...],
    digits: int,
    iteration: int,
) -> str:
    column_spec = "l" + "c" * len(m_values)
    header = "Method & " + " & ".join(f"$m={m}$" for m in m_values) + r" \\"
    rows = []
    for method in METHOD_ORDER:
        values = [
            format_value(timings, method, m_value, digits)
            for m_value in m_values
        ]
        rows.append(
            latex_escape(METHOD_NAMES[method])
            + " & "
            + " & ".join(values)
            + r" \\"
        )

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (
            rf"\caption{{Training time for {iteration} iterations in the "
            r"MT15 scenario (seconds).}"
        ),
        r"\label{tab:timing-mt15}",
        rf"\begin{{tabular}}{{{column_spec}}}",
        r"\hline",
        header,
        r"\hline",
        *rows,
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def render_markdown(
    timings: dict[tuple[str, int], float],
    m_values: tuple[int, ...],
    digits: int,
) -> str:
    header = "| Method | " + " | ".join(f"m = {m}" for m in m_values) + " |"
    divider = "| :--- | " + " | ".join("---:" for _ in m_values) + " |"
    rows = [header, divider]

    for method in METHOD_ORDER:
        values = [
            format_value(timings, method, m_value, digits)
            for m_value in m_values
        ]
        rows.append(
            f"| {METHOD_NAMES[method]} | " + " | ".join(values) + " |"
        )

    return "\n".join(rows) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read a training timing log and create the MT15 computation-time "
            "table in LaTeX or Markdown."
        )
    )
    parser.add_argument("input", type=Path, help="timing log (e.g. results/timing.txt) or run folder")
    parser.add_argument(
        "--format",
        choices=("latex", "markdown"),
        default="latex",
        help="Output table format (default: latex)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output path; omit to print the table to standard output",
    )
    parser.add_argument(
        "--digits",
        type=int,
        default=2,
        help="Number of digits after the decimal point (default: 2)",
    )
    parser.add_argument(
        "--iteration",
        type=int,
        default=1000,
        help="Training iteration whose elapsed time is extracted (default: 1000)",
    )
    parser.add_argument(
        "--m-values",
        type=int,
        nargs="+",
        default=DEFAULT_M_VALUES,
        metavar="M",
        help="Values of m to include (default: 10 30 50 70 90)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.digits < 0:
        raise ValueError("--digits must be nonnegative.")
    if args.iteration < 0:
        raise ValueError("--iteration must be nonnegative.")

    m_values = tuple(args.m_values)
    if args.input.is_dir() or args.input.suffix == ".json":
        timings = timings_from_records(args.input, MT15_KERNEL, args.iteration)
    else:
        timings = parse_timings(args.input, MT15_KERNEL, args.iteration)
    if not timings:
        raise ValueError(
            f"No {MT15_KERNEL} timings at iteration {args.iteration} "
            f"were found in {args.input}."
        )

    if args.format == "latex":
        output = render_latex(timings, m_values, args.digits, args.iteration)
    else:
        output = render_markdown(timings, m_values, args.digits)

    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        sys.stdout.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
