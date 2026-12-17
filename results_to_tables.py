#!/usr/bin/env python3
"""Convert delimited JSON experiment results into performance tables.

Each JSON object in the input file must be enclosed by lines/markers
``>>>`` and ``<<<``.  The script creates one table with four vertically
stacked metric sections.  Within each section, rows are scenarios and columns
are methods.  Cells are formatted as ``mean ± standard error``, and the best
mean in every scenario is bolded.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable


METRICS = ("MSE", "CRPS", "NLL", "Coverage95")
METRIC_TITLES = {
    "MSE": "MSE",
    "CRPS": "CRPS",
    "NLL": "NLL",
    "Coverage95": "95 percent predictive interval coverage ratio",
}

METHOD_LABELS = {
    "VGP": "MT15",
    "VGP_SM": "SM",
    "DeepKernelNNGP": "NeuVec",
    "DeepKernelNNGP_BL_Coef": "NeuVec-AB",
    "VGP_Wilson2015Deep": "DTSM",
}

METHOD_ORDER = ("MT15", "SM", "NeuVec", "NeuVec-AB", "SPGP", "DTSM")

SCENARIO_LABELS = {
    "MyMaternKernel": "MT15",
    "MyNSKernel_Lengthscale": "RangeNS",
    "PeriodicKernel": "Periodic",
    "TransformedMaternKernel": "DTMT15",
    "Argo": "Argo",
}

SCENARIO_ORDER = ("MT15", "RangeNS", "Periodic", "DTMT15", "Argo")


def parse_blocks(path: Path) -> list[dict[str, Any]]:
    """Read all JSON objects enclosed by >>> and <<<."""
    text = path.read_text(encoding="utf-8")
    blocks = re.findall(r">>>\s*(.*?)\s*<<<", text, flags=re.DOTALL)
    if not blocks:
        raise ValueError(f"No >>> ... <<< blocks were found in {path}.")

    records: list[dict[str, Any]] = []
    for block_number, block in enumerate(blocks, start=1):
        try:
            record = json.loads(block)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in delimited block {block_number}: {exc}"
            ) from exc
        if not isinstance(record, dict):
            raise ValueError(
                f"Delimited block {block_number} is not a JSON object."
            )
        records.append(record)
    return records


def scenario_name(record: dict[str, Any]) -> str:
    """Construct a readable scenario label from a result record."""
    if record.get("data_type") == "simulation":
        if "kernel_sim" not in record:
            raise KeyError("A simulation record is missing 'kernel_sim'.")
        raw_name = str(record["kernel_sim"])
    elif "data_name" in record:
        raw_name = str(record["data_name"])
    elif "kernel_sim" in record:
        raw_name = str(record["kernel_sim"])
    else:
        raise KeyError(
            "Cannot identify scenario: expected 'data_name' or 'kernel_sim'."
        )
    return SCENARIO_LABELS.get(raw_name, raw_name)


def method_name(record: dict[str, Any]) -> str:
    """Return the requested display label for a method."""
    raw_name = str(record["model"])
    return METHOD_LABELS.get(raw_name, raw_name)


def unique_in_order(values: Iterable[str]) -> list[str]:
    """Return unique strings while preserving their first-occurrence order."""
    return list(dict.fromkeys(values))


def validate_and_index(
    records: list[dict[str, Any]], m: int
) -> tuple[list[str], list[str], dict[tuple[str, str], dict[str, Any]]]:
    """Filter at m, validate required fields, and index by scenario/method."""
    selected = [record for record in records if record.get("m") == m]
    if not selected:
        raise ValueError(f"No records were found for m = {m}.")

    for record in selected:
        if "model" not in record:
            raise KeyError("A selected record is missing 'model'.")
        for metric in METRICS:
            if metric not in record or f"{metric}_SE" not in record:
                raise KeyError(
                    f"Record for model {record['model']!r} is missing "
                    f"{metric!r} or {metric + '_SE'!r}."
                )

    encountered_scenarios = unique_in_order(
        scenario_name(record) for record in selected
    )
    scenarios = [
        scenario
        for scenario in SCENARIO_ORDER
        if scenario in encountered_scenarios
    ]
    scenarios.extend(
        scenario
        for scenario in encountered_scenarios
        if scenario not in SCENARIO_ORDER
    )
    encountered_methods = unique_in_order(
        method_name(record) for record in selected
    )
    methods = [
        method for method in METHOD_ORDER if method in encountered_methods
    ]
    methods.extend(
        method
        for method in encountered_methods
        if method not in METHOD_ORDER
    )
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for record in selected:
        key = (scenario_name(record), method_name(record))
        if key in indexed:
            raise ValueError(
                f"Duplicate result for scenario {key[0]!r}, method {key[1]!r}, "
                f"and m = {m}."
            )
        indexed[key] = record
    return scenarios, methods, indexed


def format_number(value: Any, digits: int) -> str:
    """Format a finite numeric value with a fixed number of decimal places."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Encountered a non-finite statistic: {value!r}.")
    return f"{number:.{digits}f}"


def format_cell(
    record: dict[str, Any] | None,
    metric: str,
    digits: int,
    output_format: str,
    bold: bool = False,
) -> str:
    """Format one mean/SE table cell."""
    if record is None:
        return "--"
    mean = format_number(record[metric], digits)
    se = format_number(record[f"{metric}_SE"], digits)
    if output_format == "latex":
        contents = rf"{mean} \mathbin{{\pm}} {se}"
        return rf"$\mathbf{{{contents}}}$" if bold else rf"${contents}$"
    contents = f"{mean} ± {se}"
    return f"**{contents}**" if bold else contents


def best_methods(
    metric: str,
    scenario: str,
    methods: list[str],
    indexed: dict[tuple[str, str], dict[str, Any]],
) -> set[str]:
    """Return all methods tied for the best mean in one scenario."""
    values = {
        method: float(indexed[(scenario, method)][metric])
        for method in methods
        if (scenario, method) in indexed
    }
    if not values:
        return set()
    objective = (
        (lambda value: abs(value - 95.0))
        if metric == "Coverage95"
        else (lambda value: value)
    )
    best_value = min(objective(value) for value in values.values())
    return {
        method
        for method, value in values.items()
        if math.isclose(objective(value), best_value, rel_tol=1e-12, abs_tol=1e-12)
    }


def escape_latex(text: str) -> str:
    """Escape text for use in a LaTeX table."""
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


def latex_table(
    m: int,
    scenarios: list[str],
    methods: list[str],
    indexed: dict[tuple[str, str], dict[str, Any]],
    digits: int,
) -> str:
    """Create one LaTeX table with four vertically stacked metric sections."""
    alignment = "l" + "c" * len(methods)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{Performance statistics at $m={m}$ (average $\mathbin{{\pm}}$ standard error).}}",
        rf"\label{{tab:performance-m{m}}}",
        rf"\begin{{tabular}}{{{alignment}}}",
        r"\hline",
        "Scenario & "
        + " & ".join(escape_latex(method) for method in methods)
        + r" \\",
        r"\hline",
    ]
    for metric_index, metric in enumerate(METRICS):
        if metric_index:
            lines.append(r"\hline")
        lines.append(
            rf"\multicolumn{{{len(methods) + 1}}}{{l}}{{\textbf{{{escape_latex(METRIC_TITLES[metric])}}}}} \\"
        )
        for scenario in scenarios:
            winners = best_methods(metric, scenario, methods, indexed)
            cells = [
                format_cell(
                    indexed.get((scenario, method)),
                    metric,
                    digits,
                    "latex",
                    bold=method in winners,
                )
                for method in methods
            ]
            lines.append(
                escape_latex(scenario) + " & " + " & ".join(cells) + r" \\"
            )
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def escape_markdown(text: str) -> str:
    """Escape text for use in a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", r"\|")


def markdown_table(
    m: int,
    scenarios: list[str],
    methods: list[str],
    indexed: dict[tuple[str, str], dict[str, Any]],
    digits: int,
) -> str:
    """Create one Markdown table with four vertically stacked metric sections."""
    lines = [
        f"## Performance statistics at m = {m}",
        "",
        "Average ± standard error.",
        "",
        "| Statistic | Scenario | "
        + " | ".join(escape_markdown(method) for method in methods)
        + " |",
        "| :-- | :-- | " + " | ".join(":--:" for _ in methods) + " |",
    ]
    for metric in METRICS:
        for scenario_index, scenario in enumerate(scenarios):
            winners = best_methods(metric, scenario, methods, indexed)
            cells = [
                format_cell(
                    indexed.get((scenario, method)),
                    metric,
                    digits,
                    "markdown",
                    bold=method in winners,
                )
                for method in methods
            ]
            metric_label = (
                escape_markdown(METRIC_TITLES[metric])
                if scenario_index == 0
                else ""
            )
            lines.append(
                "| "
                + metric_label
                + " | "
                + escape_markdown(scenario)
                + " | "
                + " | ".join(cells)
                + " |"
            )
    return "\n".join(lines)


def build_tables(
    records: list[dict[str, Any]],
    m: int,
    output_format: str,
    digits: int,
) -> str:
    """Build one table containing all four requested statistics."""
    scenarios, methods, indexed = validate_and_index(records, m)
    renderer = latex_table if output_format == "latex" else markdown_table
    return renderer(m, scenarios, methods, indexed, digits) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create MSE, CRPS, NLL, and 95 percent coverage tables from "
            ">>> JSON <<< result blocks."
        )
    )
    parser.add_argument("input", type=Path, help="Path to results.txt.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output path. If omitted, the tables are printed to stdout.",
    )
    parser.add_argument(
        "--format",
        choices=("latex", "markdown"),
        default="latex",
        help="Table format (default: latex).",
    )
    parser.add_argument(
        "--m",
        type=int,
        default=30,
        help="Conditioning-set size to retain (default: 30).",
    )
    parser.add_argument(
        "--digits",
        type=int,
        default=3,
        help="Digits after the decimal point (default: 3).",
    )
    args = parser.parse_args()
    if args.digits < 0:
        parser.error("--digits must be nonnegative.")
    return args


def main() -> None:
    args = parse_args()
    records = parse_blocks(args.input)
    output = build_tables(records, args.m, args.format, args.digits)
    if args.output is None:
        print(output, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
