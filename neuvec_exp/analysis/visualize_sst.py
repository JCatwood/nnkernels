"""Plot SST heatmaps for four randomly selected December days.

The script expects the NetCDF files downloaded by `neuvec_exp.prepare.ghrsst`, for example:

    data/GHRSST_raw/oisst_dec01_2006.nc
    ...
    data/GHRSST_raw/oisst_dec01_2025.nc

It randomly selects four dates across all available files and saves a
four-panel heatmap.

Example
-------
python -m neuvec_exp.analysis.visualize_sst

Specify a reproducible random seed:
python -m neuvec_exp.analysis.visualize_sst --seed 123

Plot four days from one specific year:
python -m neuvec_exp.analysis.visualize_sst --year 2025

Dependencies
------------
pip install numpy xarray matplotlib netCDF4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from ..paths import DATA_DIR, RESULTS_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot four randomly selected NOAA OISST heatmaps."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DATA_DIR / "GHRSST_raw",
        help="Directory containing downloaded December NetCDF files.",
    )
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help="Restrict random dates to one year.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Random seed used to choose dates.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR / "plots" / "ghrsst_sst_heatmaps.pdf",
        help="Output figure path.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Resolution used for raster output formats.",
    )
    return parser.parse_args()


def find_netcdf_files(raw_dir: Path, year: int | None) -> list[Path]:
    if year is None:
        pattern = "oisst_dec*_*.nc"
    else:
        pattern = f"oisst_dec*_{year}.nc"

    files = sorted(raw_dir.glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"No files matching {pattern!r} were found in {raw_dir}."
        )

    return files


def load_sst(files: list[Path]) -> xr.DataArray:
    """Load and concatenate SST arrays from multiple yearly files."""

    datasets: list[xr.Dataset] = []

    try:
        for path in files:
            dataset = xr.open_dataset(path)

            if "sst" not in dataset:
                dataset.close()
                raise KeyError(f"{path} does not contain an 'sst' variable.")

            datasets.append(dataset[["sst"]])

        combined = xr.concat(datasets, dim="time").sortby("time")
        sst = combined["sst"].load()

    finally:
        for dataset in datasets:
            dataset.close()

    # NOAA data may include a single depth coordinate.
    if "zlev" in sst.dims:
        sst = sst.isel(zlev=0, drop=True)

    # Convert longitudes from [0, 360) to [-180, 180), if necessary.
    if float(sst.longitude.max()) > 180.0:
        converted_longitude = (
            (sst.longitude + 180.0) % 360.0
        ) - 180.0
        sst = sst.assign_coords(
            longitude=converted_longitude
        ).sortby("longitude")

    return sst


def choose_random_dates(
    sst: xr.DataArray,
    n_dates: int,
    seed: int,
) -> np.ndarray:
    available_dates = np.asarray(sst.time.values)

    if available_dates.size < n_dates:
        raise ValueError(
            f"Only {available_dates.size} dates are available, "
            f"but {n_dates} were requested."
        )

    rng = np.random.default_rng(seed)
    selected_indices = rng.choice(
        available_dates.size,
        size=n_dates,
        replace=False,
    )

    return np.sort(available_dates[selected_indices])


def plot_heatmaps(
    sst: xr.DataArray,
    selected_dates: np.ndarray,
    output: Path,
    dpi: int,
) -> None:
    """Create four SST heatmaps with a common color scale."""

    selected = sst.sel(time=selected_dates)

    # Using one common scale makes differences across days interpretable.
    vmin = float(selected.quantile(0.01, skipna=True))
    vmax = float(selected.quantile(0.99, skipna=True))

    figure, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(11, 7.5),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    image = None

    for axis, date in zip(axes.flat, selected_dates):
        daily_sst = sst.sel(time=date)

        image = axis.pcolormesh(
            daily_sst.longitude,
            daily_sst.latitude,
            daily_sst,
            shading="auto",
            cmap="turbo",
            vmin=vmin,
            vmax=vmax,
            rasterized=True,
        )

        date_string = np.datetime_as_string(date, unit="D")

        axis.set_title(date_string, fontsize=13)
        axis.set_xlabel("Longitude", fontsize=11)
        axis.set_ylabel("Latitude", fontsize=11)
        axis.tick_params(labelsize=10)
        axis.set_aspect("equal")

    if image is None:
        raise RuntimeError("No heatmap was created.")

    colorbar = figure.colorbar(
        image,
        ax=axes,
        location="right",
        shrink=0.92,
        pad=0.03,
    )
    colorbar.set_label(
        "Sea surface temperature (°C)",
        fontsize=12,
    )
    colorbar.ax.tick_params(labelsize=10)

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output,
        dpi=dpi,
        bbox_inches="tight",
    )
    plt.close(figure)

    print(f"Selected dates: {[str(date)[:10] for date in selected_dates]}")
    print(f"Saved figure to {output}")


def main() -> None:
    args = parse_args()

    files = find_netcdf_files(
        raw_dir=args.raw_dir,
        year=args.year,
    )

    print(f"Reading {len(files)} NetCDF file(s).")

    sst = load_sst(files)

    selected_dates = choose_random_dates(
        sst=sst,
        n_dates=4,
        seed=args.seed,
    )

    plot_heatmaps(
        sst=sst,
        selected_dates=selected_dates,
        output=args.output,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()