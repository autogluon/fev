"""Tafsut-FEV with covariate refinement on tasks that supply dynamic inputs."""

import hashlib

import datasets
import numpy as np
import torch

from tafsut import TafsutAdapter, TafsutModel, forecast

from fev.model import ForecastingModel

DECILES = tuple(i / 10 for i in range(1, 10))
BACKBONE_REVISION = "176b961ecd09407e723a5ed4f5c4a29cc45f2c74"
ADAPTER_REVISION = "587d4fb8b49e58889f4a69d8d2a40f064c84739e"
CONTEXT = 32768
ADAPTER_CONTEXT = 8192
MAX_CHANNELS = 16


def encode_covariates(past, future, columns, known):
    historical, available = {}, {}
    for name in columns:
        history = past[name][-ADAPTER_CONTEXT:]
        upcoming = future[name] if name in known else None
        try:
            numeric_history = np.asarray(history, dtype=np.float32)
            numeric_future = np.asarray(upcoming, dtype=np.float32) if upcoming is not None else None
        except (ValueError, TypeError):
            for values, destination in ((history, historical), (upcoming, available)):
                if values is None:
                    continue
                labels = np.asarray(values).astype(str)
                valid = ~np.isin(labels, ("nan", "None", ""))
                bins = {
                    value: int.from_bytes(hashlib.sha256(f"{name}\0{value}".encode()).digest()[:8], "little") % 8
                    for value in np.unique(labels[valid])
                }
                encoded = np.array([bins.get(label, -1) for label in labels])
                for index in range(8):
                    destination[f"{name}#hash{index}"] = np.where(valid, encoded == index, np.nan).astype(np.float32)
        else:
            historical[name] = numeric_history
            if numeric_future is not None:
                available[name] = numeric_future
    return historical, available


class TafsutFEV(ForecastingModel):
    model_name = "tafsut-fev"
    # The released backbone and adapter exclude FEV-Bench datasets at their evaluation frequencies.
    trained_on_datasets = []

    def __init__(
        self,
        device="cuda",
        batch_size=24,
        backbone_path="Tafsut-FM/tafsut-fev",
        adapter_path="Tafsut-FM/tafsut-adapter",
    ):
        super().__init__()
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.device = torch.device(device)
        self.batch_size = batch_size
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.backbone = TafsutModel.from_pretrained(backbone_path, device=self.device, revision=BACKBONE_REVISION)
        self.adapter = TafsutAdapter.from_pretrained(adapter_path, device=self.device, revision=ADAPTER_REVISION)

    def _forecast_batch(self, cases, horizon, use_adapter):
        history = np.full((len(cases), CONTEXT), np.nan, dtype=np.float32)
        if use_adapter:
            past = np.full((len(cases), MAX_CHANNELS, ADAPTER_CONTEXT), np.nan, dtype=np.float32)
            future = np.full((len(cases), MAX_CHANNELS, horizon), np.nan, dtype=np.float32)
        for index, (values, historical, available) in enumerate(cases):
            values = np.asarray(values[-CONTEXT:], dtype=np.float32)
            if np.isfinite(values).any():
                history[index, -len(values):] = values
            else:
                history[index, -1] = 0.0
            if use_adapter:
                for channel, (name, covariate) in enumerate(list(historical.items())[:MAX_CHANNELS]):
                    past[index, channel, ADAPTER_CONTEXT - len(covariate):] = covariate
                    if name in available:
                        future[index, channel] = available[name]

        if not use_adapter:
            return forecast(self.backbone, history, horizon=horizon).numpy()
        # The published API expects the past-covariate time axis to match its target input.
        # The adapter only consumes the final 8,192 steps of that axis.
        aligned = np.pad(
            past,
            ((0, 0), (0, 0), (CONTEXT - ADAPTER_CONTEXT, 0)),
            constant_values=np.nan,
        )
        return forecast(
            self.backbone,
            history,
            horizon=horizon,
            adapter=self.adapter,
            past_covariates=aligned,
            future_covariates=future,
        ).numpy()

    def _fit_predict(self, task):
        if not 1 <= task.horizon <= 1024:
            raise ValueError(f"Tafsut-FEV uses a single forecast of up to 1024 steps, got {task.horizon}")
        quantile_indices = {str(q): DECILES.index(q) for q in task.quantile_levels}
        known = set(task.known_dynamic_columns)
        columns = [*task.past_dynamic_columns, *task.known_dynamic_columns]
        results = []
        for window in task.iter_windows(num_proc=1):
            history, known_future = window.get_input_data()
            with self._record_inference_time():
                if len(history) != len(known_future):
                    raise ValueError("FEV input datasets have different row counts")
                target_columns = task.target_columns
                predictions = {name: [] for name in target_columns}
                cases = []
                targets = []

                def flush():
                    forecasts = self._forecast_batch(cases, task.horizon, bool(columns))
                    if not np.isfinite(forecasts).all():
                        raise ValueError("Tafsut-FEV produced a non-finite forecast")
                    for name, values in zip(targets, forecasts, strict=True):
                        output = {"predictions": values[:, 4].tolist()}
                        output.update({key: values[:, j].tolist() for key, j in quantile_indices.items()})
                        predictions[name].append(output)
                    cases.clear()
                    targets.clear()

                for index in range(len(history)):
                    past, future = history[index], known_future[index]
                    if past[task.id_column] != future[task.id_column]:
                        raise ValueError("FEV history and future series IDs are not aligned")
                    historical, available = encode_covariates(past, future, columns, known)
                    for target in target_columns:
                        cases.append((past[target], historical, available))
                        targets.append(target)
                        if len(cases) == self.batch_size:
                            flush()
                if cases:
                    flush()
                results.append(datasets.DatasetDict({
                    name: datasets.Dataset.from_list(rows, features=task.predictions_schema)
                    for name, rows in predictions.items()
                }))
        return results
