"""fev wrapper for axon-retail-pro and axon-retail-lite, hosted forecasting systems from zerOm.

Both are served through an API; no weights are distributed. `tier="retail-pro"` is zero-shot. `tier="retail-lite"` is
fitted per task: for each window the API adapts its model on that window's own history before the forecast, and reports
the seconds this took, which the wrapper records as training time. Set AXON_API_KEY (evaluation keys are issued on
request, see the README beside this file). The wrapper uploads each evaluation window as fev's own pandas tables
(`fev.convert_input_data`): every item with its targets, past covariates and known covariates. A window is uploaded
whole and windows are never mixed. The API serves the same system and settings to every caller.

Both systems support daily, weekly and monthly series with one target. For any other window the API answers
"out_of_scope" and the system's forecast is seasonal naive, which this wrapper computes locally (for the fitted tier its
time is recorded as training time, since the forecast is estimated from the task's own history).

Chronos-3 is used under the hood for the evaluated variants: `retail-pro` uses amazon/chronos-3-base (revision
82143e8cca0640097599f53020829e66423e1f20), frozen and without text; `retail-lite` uses amazon/chronos-3-small (revision
807c03969daac1d7048aa2af2b7dadcee11d4747), adapted per window. Neither model lists a fev-bench dataset in its training
data, so `trained_on_datasets` is empty.

The API runs on a machine that sleeps when idle: the first call may take a few minutes while it wakes.
"""
from __future__ import annotations

import io
import json
import os
import time
import urllib.error
import urllib.request
from statistics import NormalDist

import datasets
import fev
import numpy as np
import pandas as pd
from fev.model import ForecastingModel

API_URL = os.environ.get("AXON_API_URL", "https://api-fev.zerom.ai")
WAKE_URL = os.environ.get("AXON_WAKE_URL", "https://kb57c3nbgjcd7ins3fjis3tav40qvjif.lambda-url.us-east-1.on.aws/")
MAX_PART_ROWS = 2_000_000  # rows per uploaded part; a part holds whole series only


def seasonal_naive(window: fev.EvaluationWindow, task: fev.Task) -> datasets.DatasetDict:
    """The last season repeated; quantiles from a normal with the spread of the seasonal differences."""
    past, _ = window.get_input_data()
    h, m = window.horizon, max(1, int(task.seasonality))
    steps = np.arange(h)
    widen = np.sqrt(steps // m + 1.0)
    z = np.array([NormalDist().inv_cdf(float(q)) for q in task.quantile_levels])
    out = {}
    for col in window.target_columns:
        rows = {"predictions": [], **{str(q): [] for q in task.quantile_levels}}
        for series in past[col]:
            y = pd.Series(np.asarray(series, dtype=float)).ffill().bfill().to_numpy()
            if len(y) == 0 or not np.isfinite(y).any():
                y = np.zeros(1)
            season = y[-m:] if len(y) >= m else np.resize(y, m)
            point = season[steps % len(season)]
            diffs = y[m:] - y[:-m] if len(y) > m else np.diff(y)
            sigma = float(np.std(diffs)) if len(diffs) > 1 else 0.0
            rows["predictions"].append(point.tolist())
            for q, zq in zip(task.quantile_levels, z):
                rows[str(q)].append((point + zq * sigma * widen).tolist())
        out[col] = datasets.Dataset.from_dict(rows)
    return datasets.DatasetDict(out)


class AxonAPIModel(ForecastingModel):
    model_name = "axon_api"
    trained_on_datasets: list[str] = []

    def __init__(self, tier: str = "retail-pro", api_key: str | None = None, poll_seconds: float = 5.0):
        super().__init__()
        self.tier = tier
        self.api_key = api_key or os.environ["AXON_API_KEY"]
        self.poll_seconds = poll_seconds

    def _call(self, method: str, path: str, body: bytes | None = None, raw: bool = False):
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/octet-stream" if raw else "application/json"}
        for attempt in range(40):
            req = urllib.request.Request(API_URL + path, data=body, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    data = r.read()
                    return data if r.headers.get("Content-Type", "").startswith("application/octet-stream") else json.loads(data)
            except urllib.error.HTTPError as e:
                if e.code not in (502, 503, 504):
                    raise RuntimeError(f"API error {e.code}: {e.read()[:300]!r}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                pass
            if WAKE_URL:  # the machine is asleep or starting: ask for it to be started, then wait
                try:
                    wake = urllib.request.Request(WAKE_URL, headers={"Authorization": f"Bearer {self.api_key}"})
                    urllib.request.urlopen(wake, timeout=30).read()
                except Exception:
                    pass
            time.sleep(min(60, 10 * (attempt + 1)))
        raise RuntimeError("the API did not answer")

    def _upload(self, wid: str, kind: str, df: pd.DataFrame, id_column: str):
        sizes = df.groupby(id_column, sort=False).size().to_numpy()
        start, part, rows, first = 0, 0, 0, 0
        for n in sizes:
            if rows and rows + n > MAX_PART_ROWS:
                self._put(wid, kind, part, df.iloc[first:start])
                part, first, rows = part + 1, start, 0
            rows += n
            start += n
        self._put(wid, kind, part, df.iloc[first:start])

    def _put(self, wid: str, kind: str, part: int, df: pd.DataFrame):
        buf = io.BytesIO()
        df.to_parquet(buf, index=False)
        self._call("PUT", f"/v1/windows/{wid}/{kind}/{part}", buf.getvalue(), raw=True)

    def _forecast_window(self, window: fev.EvaluationWindow, task: fev.Task) -> datasets.DatasetDict:
        meta = {
            "tier": self.tier,
            "freq": task.freq,
            "horizon": window.horizon,
            "quantile_levels": list(task.quantile_levels),
            "id_column": window.id_column,
            "timestamp_column": window.timestamp_column,
            "target_columns": list(window.target_columns),
            "known_dynamic": bool(window.known_dynamic_columns),
        }
        opened = self._call("POST", "/v1/windows", json.dumps(meta).encode())
        if opened["mode"] == "out_of_scope":
            start = time.monotonic()
            forecast = seasonal_naive(window, task)
            if opened.get("fitted"):
                self.training_time += time.monotonic() - start
            return forecast
        wid = opened["window"]
        past_df, future_df, _ = fev.convert_input_data(window, adapter="pandas", as_univariate=False)
        self._upload(wid, "past", past_df, window.id_column)
        self._upload(wid, "future", future_df, window.id_column)
        self._call("POST", f"/v1/windows/{wid}/forecast", b"{}")
        while True:
            status = self._call("GET", f"/v1/windows/{wid}/status")
            if status["state"] == "done":
                break
            if status["state"] == "error":
                raise RuntimeError(f"the API could not forecast this window: {status.get('error')}")
            time.sleep(self.poll_seconds)
        parts = [pd.read_parquet(io.BytesIO(self._call("GET", f"/v1/windows/{wid}/result/{i}"))) for i in range(status["parts"])]
        self._call("DELETE", f"/v1/windows/{wid}")
        self.training_time += float(status.get("fit_seconds", 0.0))
        return fev.utils.convert_forecast_df_to_predictions(
            pd.concat(parts, ignore_index=True),
            horizon=window.horizon,
            quantile_levels=task.quantile_levels,
            target_columns=window.target_columns,
        )

    def _fit_predict(self, task: fev.Task) -> list[datasets.DatasetDict]:
        predictions = []
        for window in task.iter_windows():
            start, trained = time.monotonic(), self.training_time
            predictions.append(self._forecast_window(window, task))
            self.inference_time += (time.monotonic() - start) - (self.training_time - trained)
        return predictions
