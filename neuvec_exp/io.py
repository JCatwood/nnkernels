"""Reading and writing result records.

A *record* is a flat JSON object describing one run, e.g.::

    {"data_type": "simulation", "kernel_sim": "MyMaternKernel", "model": "VGP",
     "d": 3, "m": 30, "seed": 123, "NLL": ..., "NLL_SE": ..., ...,
     "model_specs": {...}, "time_total": ...,
     "run": {"name": ..., "config": {...}, "train_log": [...], ...}}

The top-level keys are those the analysis scripts (and the R script) use;
provenance (full config, training log, git commit, ...) is kept under
``"run"`` and dropped by :func:`summary_view`.

Supported on-disk formats, all understood by :func:`read_records`:

* a directory of ``*.json`` files, one record each (``results/runs/``);
* JSON Lines, one record per line (``results/results.txt``);
* text with records between ``>>>`` and ``<<<`` lines (raw ``.out`` logs).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

Record = dict[str, Any]

# Method names used before the package was renamed to NeuVec.
LEGACY_METHOD_NAMES = {
    "DeepKernelNNGP": "NeuVec",
    "DeepKernelNNGP_BL_Coef": "NeuVec_BL_Coef",
}


def canonical_method(name: str) -> str:
    return LEGACY_METHOD_NAMES.get(name, name)


BLOCK_RE = re.compile(r"^>>>\s*$(.*?)^<<<\s*$", flags=re.DOTALL | re.MULTILINE)


# ------------------------------------------------------------------ writing


def summary_view(record: Record) -> Record:
    """The record without the bulky ``run`` provenance section."""
    return {k: v for k, v in record.items() if k != "run"}


def format_block(record: Record) -> str:
    """Record between ``>>>``/``<<<`` markers, as printed to stdout."""
    return ">>>\n" + json.dumps(summary_view(record)) + "\n<<<"


def save_record(record: Record, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def write_jsonl(records: Iterable[Record], path: Path | None, append: bool = False) -> int:
    """Write summary views as JSON Lines to ``path`` (stdout if ``None``)."""
    lines = [json.dumps(summary_view(r)) for r in records]
    text = "".join(line + "\n" for line in lines)
    if path is None:
        sys.stdout.write(text)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a" if append else "w", encoding="utf-8") as handle:
            handle.write(text)
    return len(lines)


# ------------------------------------------------------------------ reading


def _parse_object(text: str, where: str) -> Record:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {where}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{where} is not a JSON object.")
    return value


def _read_file(path: Path) -> list[Record]:
    text = path.read_text(encoding="utf-8")
    blocks = BLOCK_RE.findall(text)
    if blocks:
        return [_parse_object(b.strip(), f"{path} block {i}") for i, b in enumerate(blocks, 1)]
    if path.suffix == ".json":
        return [_parse_object(text, str(path))]
    return [
        _parse_object(line, f"{path} line {i}")
        for i, line in enumerate(text.splitlines(), 1)
        if line.strip()
    ]


def read_records(*paths: Path | str) -> list[Record]:
    """Read records from files and/or directories (see module docstring).

    Legacy method names (``DeepKernelNNGP*``) are mapped to the current ones.
    """
    records: list[Record] = []
    for path in map(Path, paths):
        if path.is_dir():
            for file in sorted(path.glob("*.json")):
                records.extend(_read_file(file))
        elif path.exists():
            records.extend(_read_file(path))
        else:
            raise FileNotFoundError(path)
    for record in records:
        if "model" in record:
            record["model"] = canonical_method(record["model"])
    return records


def scenario_key(record: Record) -> str:
    """Kernel name for simulation records, dataset name otherwise."""
    if record.get("data_type") == "simulation" or "data_name" not in record:
        return str(record.get("kernel_sim"))
    return str(record["data_name"])
