"""Restore the fev-text series that are not redistributed.

The released parquets do not include bike-share trip counts and Open-Meteo weather. This script rebuilds them
from the original public sources, verifies each series against the checksum in `recipes.json`, and writes a complete
copy of the benchmark data:

    python benchmarks/fev_text/scripts/restore.py --out /path/to/fev-text-data/

Bike-share trip files are downloaded from the operators (about 7.5 GB) and weather is queried from the Open-Meteo API,
subject to the terms of each source. Downloads are cached, so an interrupted run can be resumed.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger("fev_text.restore")

HF_REPO = "autogluon/fev_text_datasets"
PARQUET_NAME = "train-00000-of-00001.parquet"
TIMEZONES = {
    "citibike_nyc": "America/New_York",
    "citibike_jc": "America/New_York",
    "cabi": "America/New_York",
    "divvy": "America/Chicago",
}
OPENMETEO_URLS = {
    "archive": "https://{prefix}archive-api.open-meteo.com/v1/archive",
    "previous_runs": "https://{prefix}previous-runs-api.open-meteo.com/v1/forecast",
}


# Bike-share trips


def download(url: str, path: Path, sha256: str) -> Path:
    if not path.exists():
        logger.info("Downloading %s", url)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        with requests.get(url, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                f.writelines(r.iter_content(1 << 20))
        tmp.rename(path)
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != sha256:
        logger.warning("%s differs from the file the benchmark was built from", path.name)
    return path


def read_trips(path: Path, columns: set[str], dtype: dict | None = None) -> pd.DataFrame:
    kwargs = {"usecols": lambda c: c in columns, "dtype": dtype, "low_memory": False}
    if path.suffix == ".csv":
        return pd.read_csv(path, **kwargs)
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX")]
        return pd.concat([pd.read_csv(io.BytesIO(z.read(n)), **kwargs) for n in names])


def count_departures_utc(system: str, files: list[Path], stations: set[str]) -> dict[str, pd.Series]:
    """Trips per start station and UTC hour; the ambiguous hour at the end of daylight saving time is dropped."""
    counts = []
    for path in files:
        df = read_trips(path, {"started_at", "start_station_id"}, dtype={"start_station_id": str})
        df = df.dropna(subset=["started_at", "start_station_id"])
        df = df[df.start_station_id.isin(stations)]
        hour = pd.to_datetime(df.started_at, format="mixed").dt.floor("h")
        hour = hour.dt.tz_localize(TIMEZONES[system], ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert(None)
        trips = pd.DataFrame({"station": df.start_station_id.values, "hour": hour.values}).dropna()
        counts.append(trips.groupby(["station", "hour"]).size())
    total = pd.concat(counts).groupby(level=[0, 1]).sum()
    return {s: total.loc[s] for s in total.index.unique(level=0)}


def count_trips_local(files: list[Path], stations: set[str]) -> dict[tuple[str, str], pd.Series]:
    """Trips per station name, direction (departures or arrivals) and local hour."""
    counts = []
    for path in files:
        df = read_trips(path, {"start_station_name", "end_station_name", "started_at", "ended_at"})
        for kind, side in (("departures", "start"), ("arrivals", "end")):
            trips = df[[f"{side}_station_name", f"{side}ed_at"]].dropna(subset=[f"{side}_station_name"])
            trips.columns = ["station", "hour"]
            trips = trips[trips.station.isin(stations)]
            trips = trips.assign(hour=pd.to_datetime(trips.hour, format="mixed").dt.floor("h"), kind=kind)
            counts.append(trips.groupby(["station", "kind", "hour"]).size())
    total = pd.concat(counts).groupby(level=[0, 1, 2]).sum()
    return {key: total.loc[key] for key in total.index.droplevel(2).unique()}


def months_spanned(start: pd.Timestamp, length: int) -> set[str]:
    """Months of the window plus one on each side (a trip can be filed under a neighbouring month)."""
    end = start + pd.Timedelta(hours=length - 1)
    months = pd.period_range(start - pd.DateOffset(months=1), end + pd.DateOffset(months=1), freq="M")
    return {m.strftime("%Y%m") for m in months}


def rebuild_bikeshare(recipes: dict, series: dict[tuple, dict], cache: Path) -> dict[tuple, np.ndarray]:
    needed = defaultdict(lambda: {"months": set(), "stations": set()})
    for spec in series.values():
        src = spec["source"]
        n = needed[(src["type"], src["system"])]
        n["months"] |= months_spanned(pd.Timestamp(src["start"]), int(src["length"]))
        n["stations"] |= (
            {src["station_id"]} if src["type"] == "station_utc" else {m["station"] for m in src["members"]}
        )

    counts = {}
    for (kind, system), n in sorted(needed.items()):
        entries = [e for e in recipes["bikeshare_files"][kind][system] if e["month"] in n["months"]]
        files = [download(e["url"], cache / system / e["file"], e["sha256"]) for e in entries]
        logger.info("Counting %s trips in %d files", system, len(files))
        if kind == "station_utc":
            counts[kind, system] = count_departures_utc(system, files, n["stations"])
        else:
            counts[kind, system] = count_trips_local(files, n["stations"])

    out = {}
    for key, spec in series.items():
        src = spec["source"]
        hours = pd.date_range(src["start"], periods=int(src["length"]), freq="h")
        by_station = counts[src["type"], src["system"]]
        if src["type"] == "station_utc":
            parts = [by_station.get(src["station_id"])]
        else:
            parts = [by_station.get((m["station"], m["kind"])) for m in src["members"]]
        values = np.zeros(len(hours))
        for p in parts:
            if p is not None:
                values += p.reindex(hours, fill_value=0).to_numpy(float)
        out[key] = values
    return out


# Open-Meteo weather


def query_openmeteo(url: str, params: dict, path: Path, pause: float, max_attempts: int = 30) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    for attempt in range(1, max_attempts + 1):
        try:
            r = requests.get(url, params=params, timeout=600)
            r.raise_for_status()
            response = r.json()
            if "hourly" not in response:
                raise ValueError(f"unexpected response: {r.text[:200]}")
        except (requests.RequestException, ValueError) as e:
            rate_limited = (
                isinstance(e, requests.HTTPError) and e.response is not None and e.response.status_code == 429
            )
            wait = 60 if rate_limited else min(10 * attempt, 120)
            logger.warning("Open-Meteo request failed (%s), retrying in %d s", e, wait)
            time.sleep(wait)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(r.text)
        time.sleep(pause)
        return response
    raise RuntimeError(f"Open-Meteo request failed {max_attempts} times: {url}")


def rebuild_weather(
    recipes: dict, series: dict[tuple, dict], cache: Path, apikey: str | None, pause: float
) -> dict[tuple, np.ndarray]:
    # one request per point, covering every field and hour that the series need
    needed = defaultdict(lambda: {"fields": set(), "start": None, "end": None})
    for spec in series.values():
        for seg in spec["source"]["segments"]:
            start = pd.Timestamp(seg["start"])
            end = start + pd.Timedelta(hours=seg["n"] * seg.get("hours", 1) - 1)
            for key in seg["requests"]:
                n = needed[key]
                n["fields"].add(seg["field"])
                n["start"] = start if n["start"] is None else min(n["start"], start)
                n["end"] = end if n["end"] is None else max(n["end"], end)

    logger.info("Querying Open-Meteo (%d requests)", len(needed))
    data = {}
    for key, n in sorted(needed.items()):
        req = recipes["openmeteo_requests"][key]
        params = {
            "latitude": req["latitude"],
            "longitude": req["longitude"],
            "start_date": str(n["start"].date()),
            "end_date": str(n["end"].date()),
            "hourly": ",".join(sorted(n["fields"])),
            "timezone": "GMT",
        }
        cache_name = hashlib.sha1(json.dumps([req["endpoint"], params], sort_keys=True).encode()).hexdigest()
        url = OPENMETEO_URLS[req["endpoint"]].format(prefix="customer-" if apikey else "")
        response = query_openmeteo(
            url, {**params, "apikey": apikey} if apikey else params, cache / "openmeteo" / f"{cache_name}.json", pause
        )
        hours = pd.DatetimeIndex(response["hourly"]["time"])
        data[key] = {f: pd.Series(response["hourly"][f], index=hours, dtype=float) for f in n["fields"]}

    out = {}
    for key, spec in series.items():
        parts = []
        for seg in spec["source"]["segments"]:
            per_value = seg.get("hours", 1)
            hours = pd.date_range(seg["start"], periods=seg["n"] * per_value, freq="h")
            values = np.mean([data[k][seg["field"]].reindex(hours).to_numpy() for k in seg["requests"]], axis=0)
            if per_value > 1:
                values = getattr(np, "nan" + seg["agg"])(values.reshape(seg["n"], per_value), axis=1)
            parts.append(values)
        out[key] = np.concatenate(parts)
    return out


# Assembly


def apply_diff(values: np.ndarray, diff: dict | None) -> np.ndarray:
    out = values.copy()
    if diff:
        d = np.array([np.nan if v is None else v for v in diff["values"]], dtype=float)
        out[diff["start"] : diff["start"] + len(d)] += d
    return out


def checksum(values: np.ndarray) -> str:
    v = np.round(np.asarray(values, dtype=float), 6) + 0.0  # + 0.0 turns -0.0 into 0.0
    return hashlib.sha256(v.astype("<f8").tobytes()).hexdigest()


def released_data(source: str) -> Path:
    if Path(source).is_dir():
        return Path(source)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=source, repo_type="dataset"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="directory for the complete benchmark data")
    parser.add_argument("--source", default=HF_REPO, help="released dataset: Hugging Face repo id or local directory")
    parser.add_argument("--cache", type=Path, default=Path("fev_text_cache"), help="download cache directory")
    parser.add_argument("--openmeteo-apikey", default=None, help="API key for a commercial Open-Meteo plan")
    parser.add_argument("--openmeteo-pause", type=float, default=1.0, help="seconds between Open-Meteo requests")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    source = released_data(args.source)
    recipes = json.loads((source / "recipes.json").read_text())
    series = {(it["config"], it["id"], col): spec for it in recipes["items"] for col, spec in it["columns"].items()}
    weather = {k: s for k, s in series.items() if s["source"]["type"] == "openmeteo"}
    bikeshare = {k: s for k, s in series.items() if k not in weather}

    raw = rebuild_bikeshare(recipes, bikeshare, args.cache / "bikeshare")
    raw |= rebuild_weather(recipes, weather, args.cache, args.openmeteo_apikey, args.openmeteo_pause)

    rebuilt = defaultdict(dict)
    mismatches = []
    for (config, item_id, col), spec in series.items():
        values = apply_diff(raw[config, item_id, col], spec["diff"])
        if checksum(values) != spec["sha256"]:
            mismatches.append(f"{config}/{item_id}/{col}")
        rebuilt[config][item_id, col] = values
    if mismatches:
        raise SystemExit(
            f"{len(mismatches)} of {len(series)} series do not match their checksums (has the source data changed?); "
            f"nothing was written. First mismatches: {', '.join(mismatches[:10])}"
        )

    configs = sorted(p.parent.name for p in source.glob(f"*/{PARQUET_NAME}"))
    for config in configs:
        df = pd.read_parquet(source / config / PARQUET_NAME)
        for col in {col for _, col in rebuilt.get(config, {})}:
            df[col] = [rebuilt[config][i, col] for i in df["id"]]
        if config in recipes["column_order"]:
            df = df[recipes["column_order"][config]]
        (args.out / config).mkdir(parents=True, exist_ok=True)
        df.to_parquet(args.out / config / PARQUET_NAME, index=False)
    logger.info("Restored %d series; wrote %d configs to %s", len(series), len(configs), args.out)


if __name__ == "__main__":
    main()
