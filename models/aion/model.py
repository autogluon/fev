"""Official autogluon/fev ForecastingModel wrapper for the AION suite (Pure Apache-2.0 / MIT)."""

from __future__ import annotations

from typing import ClassVar

import datasets
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

import fev


def _extract_series(table: pa.Table, column: str) -> list[np.ndarray]:
    """Extract a list of 1D float64 arrays from a list-valued Arrow column."""
    arr = table.column(column).combine_chunks()
    lengths = pc.list_value_length(arr).to_numpy(zero_copy_only=False).astype(np.int64)
    values = pc.list_flatten(arr).to_numpy(zero_copy_only=False).astype(np.float64)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    return [values[offsets[i] : offsets[i + 1]] for i in range(len(lengths))]


def _infer_task_freq(table: pa.Table, timestamp_column: str) -> str | None:
    """Infer a pandas frequency string from the first series with >= 2 timestamps."""
    arr = table.column(timestamp_column).combine_chunks()
    lengths = pc.list_value_length(arr).to_numpy(zero_copy_only=False).astype(np.int64)
    values = pc.list_flatten(arr).to_numpy(zero_copy_only=False)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    for i in range(len(lengths)):
        if lengths[i] < 2:
            continue
        ts = pd.to_datetime(values[offsets[i] : offsets[i + 1]]).sort_values()
        if len(ts) >= 3:
            inferred = pd.infer_freq(ts)
            if inferred:
                return str(inferred)
        diffs = pd.Series(ts).diff().dropna()
        med = diffs.median()
        if pd.notna(med) and med > pd.Timedelta(0):
            return pd.tseries.frequencies.to_offset(med).freqstr
    return None


class AionModel(fev.ForecastingModel):
    """Thin adapter for ``aion-forecast`` (https://pypi.org/project/aion-forecast/).

    Loads a size-matched Chronos-3 anchor plus the gated open-weights expert pool via
    ``AionPipeline.from_pretrained(...)`` and records per-task wall-clock inference time.
    """

    model_name = "aion"
    trained_on_datasets: ClassVar[list[str]] = []

    def __init__(
        self,
        model_path: str = "tablinum/aion-large",
        experts: str = "full",
        device: str = "auto",
        revision: str | None = None,
    ):
        super().__init__()
        self.model_path = model_path
        self.experts = experts
        self.device = device
        self.revision = revision
        self._pipeline = None

    def _get_pipeline(self):
        if self._pipeline is None:
            from aion import AionPipeline

            self._pipeline = AionPipeline.from_pretrained(
                self.model_path,
                device_map=self.device,
                experts=self.experts,
                revision=self.revision,
            )
        return self._pipeline

    def _fit_predict(self, task: fev.Task) -> list[datasets.DatasetDict]:
        pipeline = self._get_pipeline()
        levels = [float(q) for q in task.quantile_levels]
        horizon = int(task.horizon)
        predictions_per_window: list[datasets.DatasetDict] = []

        with self._record_inference_time():
            for window in task.iter_windows():
                past_data, _ = window.get_input_data()
                past_table = past_data.data.table
                freq = _infer_task_freq(past_table, task.timestamp_column)
                per_target: dict[str, datasets.Dataset] = {}

                for target_col in task.target_columns:
                    series_list = _extract_series(past_table, target_col)
                    quantiles, median = pipeline.predict_quantiles(
                        series_list,
                        prediction_length=horizon,
                        quantile_levels=levels,
                        freq=freq,
                    )
                    columns: dict[str, np.ndarray] = {"predictions": np.asarray(median, dtype=np.float64)}
                    for k, lv in enumerate(levels):
                        columns[str(lv)] = np.asarray(quantiles[:, :, k], dtype=np.float64)
                    per_target[target_col] = datasets.Dataset(
                        pa.table(
                            {
                                name: pa.FixedSizeListArray.from_arrays(
                                    pa.array(arr.reshape(-1), pa.float64()), horizon
                                )
                                for name, arr in columns.items()
                            }
                        )
                    )
                predictions_per_window.append(datasets.DatasetDict(per_target))

        return predictions_per_window
