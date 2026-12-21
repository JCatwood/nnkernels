"""Download and preprocess Argo temperature profiles (Gulf Stream, February).

    python -m neuvec_exp.prepare.argo                 # download + process
    python -m neuvec_exp.prepare.argo --skip-download # process existing raw CSVs

Raw files:  data/Argo_raw/argo_february_<year>.csv (one per year)
Processed:  data/Argo/seed_<k>/{train,test}/{x,y}.csv, one replicate per year.

x.csv columns: longitude, latitude, pressure, day of year and the float id
(group indicator, used to keep conditioning sets on other floats); y.csv:
temperature (not standardized).

The first four x columns are min-max scaled with bounds computed from the
training splits only (pooled over all years), so the test points do not
affect the scaling; test values may therefore fall slightly outside [0, 1].
The bounds are saved to data/Argo/normalization.json.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import DATA_DIR

# [lon_min, lon_max, lat_min, lat_max, pres_min, pres_max]
GULF_STREAM_REGION = [-75, -45, 30, 45, 0, 500]
RAW_COLUMNS = ["longitude", "latitude", "pressure", "dayofyear", "year",
               "platform_number", "cycle_number", "temperature"]
X_COLUMNS = [0, 1, 2, 3, 5]  # lon, lat, pressure, day of year, float id
NORMALIZED_COLUMNS = ["longitude", "latitude", "pressure", "dayofyear"]


def raw_path(raw_dir: Path, year: int) -> Path:
    return raw_dir / f"argo_february_{year}.csv"


def download(years, raw_dir: Path) -> None:
    """Fetch February profiles of each year via argopy (skips existing files)."""
    from argopy import DataFetcher, set_options

    set_options(src="argovis")
    loader = DataFetcher()
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"Starting batch download for February ({years[0]}-{years[-1]})...")
    for year in years:
        output_file = raw_path(raw_dir, year)
        if output_file.exists():
            print(f"Skipping {year}, file already exists.")
            continue
        try:
            print(f"Fetching: {year}-02...")
            ds = loader.region(GULF_STREAM_REGION + [f"{year}-02-01", f"{year}-03-01"]).to_xarray()
            table = np.stack((
                ds["LONGITUDE"].data,
                ds["LATITUDE"].data,
                ds["PRES"].data,
                ds["TIME"].data.dayofyear,
                ds["TIME"].data.year,
                ds["PLATFORM_NUMBER"].data,
                ds["CYCLE_NUMBER"].data,
                ds["TEMP"].data,
            ), axis=-1)
            if table.shape[0] > 0:
                pd.DataFrame(table, columns=RAW_COLUMNS).to_csv(output_file, index=False)
                print(f"Success: Saved {year}-02")
            else:
                print(f"No data found for {year}-02")
        except Exception as e:  # keep going; rerun to resume
            print(f"Error in {year}: {e}")


def subsample_per_float(dataset: pd.DataFrame, n_obs_per_float: int) -> pd.DataFrame:
    """Keep at most ``n_obs_per_float`` random rows per float (numpy global RNG)."""
    def sample(group):
        return group if len(group) <= n_obs_per_float else group.sample(n=n_obs_per_float)

    index = dataset.groupby("platform_number", group_keys=False).apply(
        sample, include_groups=False).index.tolist()
    return dataset.loc[index]


def load_year(raw_dir: Path, year: int) -> pd.DataFrame:
    data = pd.read_csv(raw_path(raw_dir, year), sep=",", header=0)
    data.dropna(inplace=True)
    for col in ("platform_number", "cycle_number", "dayofyear", "year"):
        data[col] = data[col].astype(int)
    return data


def normalize(df: pd.DataFrame, g_min: pd.Series, g_range: pd.Series, cols) -> pd.DataFrame:
    df = df.copy()
    df[cols] = (df[cols] - g_min.loc[cols]) / g_range.loc[cols]
    return df


def process(years, raw_dir: Path, out_dir: Path, max_obs_per_float: int,
            train_fraction: float, seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    subsets = [subsample_per_float(load_year(raw_dir, y), max_obs_per_float) for y in years]

    # Split each year first, then take the scaling bounds from training rows only.
    splits = []
    for subset in subsets:
        train = subset.sample(frac=train_fraction, random_state=seed)
        splits.append((train, subset.drop(train.index)))
    train_all = pd.concat([train for train, _ in splits], axis=0)[NORMALIZED_COLUMNS]
    g_min, g_max = train_all.min(), train_all.max()
    g_range = g_max - g_min

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "normalization.json").write_text(json.dumps({
        "method": "min-max, bounds from the training splits of all years",
        "min": g_min.to_dict(), "max": g_max.to_dict(),
    }, indent=2) + "\n", encoding="utf-8")

    for k, (train, test) in enumerate(splits):
        rep_dir = out_dir / f"seed_{k}"
        for split, frame in (("train", train), ("test", test)):
            frame = normalize(frame, g_min, g_range, NORMALIZED_COLUMNS)
            (rep_dir / split).mkdir(parents=True, exist_ok=True)
            frame.iloc[:, X_COLUMNS].to_csv(rep_dir / split / "x.csv", index=False, header=False)
            frame.iloc[:, -1:].to_csv(rep_dir / split / "y.csv", index=False, header=False)
        print(f"seed_{k} <- February {years[k]}: {len(train)} train / {len(test)} test")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m neuvec_exp.prepare.argo",
                                description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--start-year", type=int, default=2010)
    p.add_argument("--end-year", type=int, default=2026)
    p.add_argument("--max-obs-per-float", type=int, default=200)
    p.add_argument("--train-fraction", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--raw-dir", type=Path, default=DATA_DIR / "Argo_raw")
    p.add_argument("--output-dir", type=Path, default=DATA_DIR / "Argo")
    p.add_argument("--skip-download", action="store_true")
    args = p.parse_args(argv)

    years = list(range(args.start_year, args.end_year + 1))
    if not args.skip_download:
        download(years, args.raw_dir)
    process(years, args.raw_dir, args.output_dir, args.max_obs_per_float,
            args.train_fraction, args.seed)


if __name__ == "__main__":
    main()
