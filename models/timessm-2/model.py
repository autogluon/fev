"""fev wrapper for TimeSSM-2 (https://huggingface.co/IUseAMouse/TimeSSM-2), a 9.62M-parameter forecaster
run locally with the `timessm` package (https://github.com/IUseAMouse/TimeSSM, branch `timessm-2`).

Each series of an evaluation window is read whole as one item: all of its target columns, its known covariates over
the context and the horizon, and its past covariates over the context, up to the last 32,768 steps. Non-numeric
covariate values are coded by the mean of the target where they occur. Static columns are not used. The model gives
nine quantiles per step in one pass; `timessm.forecast` averages the fan with that of the negated targets and keeps
it within what the history shows (no negative values for a series that never was, whole values for counts).
"""

from __future__ import annotations

import datasets
import numpy as np

import fev


class TimeSSM2Model(fev.ForecastingModel):
    model_name = "timessm-2"
    trained_on_datasets: list[str] = []

    def __init__(self, model: str = "IUseAMouse/TimeSSM-2", revision: str = "f7fdc2e6c3dc45becc3e327eb5dc661e4db77782",
                 device: str | None = None, batch_rows: int = 32):
        super().__init__()
        self.model_id, self.revision, self.device, self.batch_rows = model, revision, device, batch_rows
        self._model = None

    def _load(self):
        if self._model is None:  # loaded once, reused across tasks
            import torch
            import timessm

            device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._model = timessm.from_pretrained(self.model_id, device=device, revision=self.revision)
        return self._model

    def _fit_predict(self, task: fev.Task) -> list[datasets.DatasetDict | datasets.Dataset]:
        import timessm

        model = self._load()
        targets = list(task.target_columns)
        levels = sorted(set(task.quantile_levels) | {0.5})
        predictions = []
        for window in task.iter_windows():
            past, future = window.get_input_data()
            items, pasts, futures = [], [], []
            for row, nxt in zip(past.with_format("numpy"), future.with_format("numpy")):
                items.append(np.stack([np.asarray(row[c], dtype=np.float32).ravel() for c in targets]))
                futures.append([np.concatenate([np.asarray(row[c]).ravel(), np.asarray(nxt[c]).ravel()])
                                for c in window.known_dynamic_columns])
                pasts.append([np.asarray(row[c]).ravel() for c in window.past_dynamic_columns])
            with self._record_inference_time():
                fans = timessm.forecast(model, items, window.horizon, freq=task.freq, season=task.seasonality,
                                        past_covariates=pasts, future_covariates=futures, quantile_levels=levels,
                                        batch_rows=self.batch_rows)
            per_col = {}
            for k, c in enumerate(targets):
                per_col[c] = datasets.Dataset.from_dict(
                    {"predictions": [f[k, :, levels.index(0.5)].tolist() for f in fans],
                     **{str(q): [f[k, :, levels.index(q)].tolist() for f in fans] for q in task.quantile_levels}})
            predictions.append(datasets.DatasetDict(per_col) if len(targets) > 1 else per_col[targets[0]])
        return predictions
