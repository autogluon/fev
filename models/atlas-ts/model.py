"""Atlas-TS (ParadoxAI Lab): the Atlas world-model core, trained from scratch on each task.

One model ensemble per task, fitted once on the history before the task's first cutoff (window 0's past data) and
applied to every window with that window's own context. No pretraining, no external data, covariates not used.
The package (`atlas-ts`, pinned in requirements.txt) holds the model and the training protocol used for GIFT-Eval:
two context lengths tried with seed 1 on a holdout (the last H steps of each training series), seeds 1-3 at the chosen
length, nine quantiles averaged.
"""

import datasets
import numpy as np
import pandas as pd

import fev


class AtlasTSModel(fev.ForecastingModel):
    model_name = "atlas-ts"
    trained_on_datasets = []

    def __init__(self, steps: int | None = None, device: str | None = None, batch_size: int = 1024):
        super().__init__()
        self.steps = steps
        self.device = device
        self.batch_size = batch_size

    def _device(self) -> str:
        if self.device is not None:
            return self.device
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def _entries(window: fev.EvaluationWindow) -> tuple[list[dict], list[str]]:
        """One entry per univariate series, in the order of `convert_input_data(..., as_univariate=True)`."""
        past_df, _, _ = fev.convert_input_data(window, adapter="nixtla", as_univariate=True)
        entries, ids = [], []
        for uid, g in past_df.groupby("unique_id", sort=False):
            y = pd.to_numeric(g["y"], errors="coerce").to_numpy(dtype=np.float32)
            try:
                start = pd.Timestamp(g["ds"].iloc[0])
            except (TypeError, ValueError, OverflowError, pd.errors.OutOfBoundsDatetime):
                start = pd.Timestamp("2000-01-01")
            entries.append({"target": y, "start": start})
            ids.append(uid)
        return entries, ids

    def _steps(self, horizon: int) -> int:
        if self.steps is not None:
            return self.steps
        return 3000 if horizon <= 48 else (4000 if horizon <= 200 else 5000)

    def _fit_predict(self, task: fev.Task) -> list[datasets.DatasetDict]:
        import atlas_ts

        task.load_full_dataset()
        freq, H = task.freq, task.horizon
        device = self._device()
        train_entries, _ = self._entries(task.get_window(0))
        train_entries = [e for e in train_entries if np.isfinite(e["target"]).any()] or train_entries
        with self._record_training_time():
            ensemble, _ = atlas_ts.fit(train_entries, H, freq, task.seasonality, steps=self._steps(H), device=device,
                                       log=lambda *a: None)

        q_levels = [float(q) for q in task.quantile_levels]
        out = []
        for window in task.iter_windows():
            entries, _ = self._entries(window)
            with self._record_inference_time():
                Q = np.concatenate([ensemble.quantiles(entries[s:s + self.batch_size])
                                    for s in range(0, len(entries), self.batch_size)], 0)        # [n, 9, H]
            for i, e in enumerate(entries):                                                 # non-finite -> series mean
                bad = ~np.isfinite(Q[i])
                if bad.any():
                    v = e["target"][np.isfinite(e["target"])]
                    Q[i][bad] = float(v.mean()) if len(v) else 0.0
            if np.allclose(q_levels, atlas_ts.QL):
                Qt = Q
            else:                                                                           # other quantile levels
                Qt = np.stack([np.apply_along_axis(lambda c: np.interp(q_levels, atlas_ts.QL, c), 1, Q[i])
                               for i in range(len(Q))])
            mid = list(atlas_ts.QL).index(0.5)
            df = {"predictions": Q[:, mid, :].reshape(-1)}
            for j, q in enumerate(task.quantile_levels):
                df[str(q)] = Qt[:, j, :].reshape(-1)
            out.append(fev.utils.convert_forecast_df_to_predictions(
                pd.DataFrame(df), horizon=window.horizon, quantile_levels=task.quantile_levels,
                target_columns=window.target_columns))
        return out
