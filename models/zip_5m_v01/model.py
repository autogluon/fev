"""fev wrapper for Zip-5M-v0.1, a compact 5.2M-parameter pure-synthetic zero-shot forecasting model.

Zip-5M-v0.1 is served through a hosted HTTPS inference API; no weights are distributed in this
wrapper. Set `ZIPTIME_API_KEY` (evaluation keys are issued on request; see
https://github.com/ZipengWu365/ZipTime). The wrapper sends each evaluation window with its target
columns and numeric past/known-future covariates (up to 4,096 context steps per series), batched
within request size limits, and never mixes evaluation windows in one call.
"""

from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request

import datasets
import fev
import numpy as np
import pandas as pd
from fev.model import ForecastingModel

API_URL = os.environ.get("ZIPTIME_API_URL", "https://zipeng365-ziptime-api.hf.space/v1/forecast")
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
QKEYS = [str(q) for q in QUANTILES]
MAX_CONTEXT = 4096
MAX_REQUEST_POINTS = 120_000
MAX_REQUEST_BYTES = 8_000_000


def _jsonable(v):
    """Convert numeric values to JSON floats (NaN -> null); return None for non-numeric entries."""
    if v is None:
        return None
    if isinstance(v, (bytes, str)):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(f) or math.isinf(f)) else f


def _freq(timestamps) -> str:
    idx = pd.DatetimeIndex(timestamps[:50])
    f = pd.infer_freq(idx) if len(idx) >= 3 else None
    if f is None and len(idx) >= 2:
        f = pd.tseries.frequencies.to_offset(idx[1] - idx[0]).freqstr
    return f or "h"


def _item_size(item: dict) -> tuple[int, int]:
    cols = [item["values"]] if "values" in item else list(item["targets"].values())
    cols += list(item.get("past_covariates", {}).values()) + list(item.get("known_covariates", {}).values())
    return sum(len(c) for c in cols), len(json.dumps(item))


def _batches(items: list[dict], batch_size: int):
    batch, points, nbytes = [], 0, 0
    for item in items:
        p, b = _item_size(item)
        if batch and (len(batch) >= batch_size or points + p > MAX_REQUEST_POINTS or nbytes + b > MAX_REQUEST_BYTES):
            yield batch
            batch, points, nbytes = [], 0, 0
        batch.append(item)
        points += p
        nbytes += b
    if batch:
        yield batch


class Zip5Mv01Model(ForecastingModel):
    model_name = "zip_5m_v01"
    trained_on_datasets: list[str] = []

    def __init__(self, model: str = "zip-5m-v0.1", batch_size: int = 64, api_key: str | None = None):
        super().__init__()
        self.model = model
        self.batch_size = batch_size
        self.api_key = api_key or os.environ["ZIPTIME_API_KEY"]

    def _call(self, items: list[dict], horizon: int, freq: str) -> list[dict]:
        body = {"model": self.model, "horizon": horizon, "freq": freq, "series": items}
        req = urllib.request.Request(
            API_URL,
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "ziptime-fev-wrapper/0.1 (+https://github.com/ZipengWu365/ZipTime)",
            },
        )
        for attempt in range(8):
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    return json.load(r)["forecasts"]
            except urllib.error.HTTPError as e:
                if e.code in (429, 502, 503, 504) and attempt < 7:
                    time.sleep(min(180, 15 * 2**attempt))
                    continue
                raise RuntimeError(f"API error {e.code}: {e.read()[:300]!r}") from None
        raise RuntimeError("ZipTime API remained unavailable after retries")

    def _fit_predict(self, task: fev.Task) -> list[datasets.DatasetDict]:
        cols = list(task.target_columns)
        known = list(task.known_dynamic_columns)
        past_cols = list(task.past_dynamic_columns)
        predictions = []
        for window in task.iter_windows():
            past, future = window.get_input_data()
            rows = list(past)
            fut = {str(r[task.id_column]): r for r in future} if future is not None else {}
            freq = _freq(rows[0][task.timestamp_column])
            items = []
            for r in rows:
                rid = str(r[task.id_column])
                ts = list(r[task.timestamp_column])[-MAX_CONTEXT:]
                item: dict = {"id": rid, "start": str(pd.Timestamp(ts[0]))}
                if len(cols) == 1:
                    item["values"] = [_jsonable(v) for v in list(r[cols[0]])[-MAX_CONTEXT:]]
                else:
                    item["targets"] = {c: [_jsonable(v) for v in list(r[c])[-MAX_CONTEXT:]] for c in cols}
                if past_cols:
                    p_cov = {}
                    for c in past_cols:
                        vals = [_jsonable(v) for v in list(r[c])[-MAX_CONTEXT:]]
                        if any(x is not None for x in vals):
                            p_cov[c] = vals
                    if p_cov:
                        item["past_covariates"] = p_cov
                if known and rid in fut:
                    k_cov = {}
                    for c in known:
                        vals = [_jsonable(v) for v in list(r[c])[-MAX_CONTEXT:]] + [_jsonable(v) for v in fut[rid][c]]
                        if any(x is not None for x in vals):
                            k_cov[c] = vals
                    if k_cov:
                        item["known_covariates"] = k_cov
                items.append(item)
            out = {}
            with self._record_inference_time():
                for batch in _batches(items, self.batch_size):
                    for f in self._call(batch, window.horizon, freq):
                        out[f["id"]] = f
            gt_ids = [str(r[task.id_column]) for r in window.get_ground_truth()]
            per_col = {}
            for c in cols:
                arrs = [
                    np.asarray(out[g]["quantiles"] if len(cols) == 1 else out[g]["targets"][c], dtype=np.float32)
                    for g in gt_ids
                ]
                per_col[c] = datasets.Dataset.from_dict(
                    {
                        "predictions": [a[:, 4].tolist() for a in arrs],
                        **{k: [a[:, j].tolist() for a in arrs] for j, k in enumerate(QKEYS)},
                    }
                )
            predictions.append(datasets.DatasetDict(per_col) if len(cols) > 1 else per_col[cols[0]])
        return predictions
