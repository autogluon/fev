import datasets
import numpy as np

import fev

LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


class SeqFM25M(fev.ForecastingModel):
    """SeqFM-25M (INIT Grupa) from https://github.com/INIT-hr/SeqFM (weights: https://huggingface.co/init-grupa/SeqFM-25M).

    Each target series is forecast with its full history, capped at 32,768 steps, its frequency and its forecast
    start (the model reads calendar features), averaged with the mirrored forecast of the negated series and
    floored at zero where the history has no negative value.  On a task with known dynamic columns, every target
    is read in a group with its item's known covariates (numeric and boolean columns as they are, a categorical
    column as indicators of its most common categories after the first, constant rows left out); past-only and
    static columns are not used.  The point forecast is the median.
    """

    model_name = "seqfm-25m"
    trained_on_datasets = []
    REVISION = "97450d85443ea1fc162b645dacd134ce412fb9eb"    # the weights on the Hub, pinned (benchmarked 2026-12-28)

    def __init__(self, model_path: str = "init-grupa/SeqFM-25M", revision: str | None = REVISION,
                 device: str = "auto", chunk: int = 4096):
        super().__init__()
        self.model_path, self.revision, self.device, self.chunk = model_path, revision, device, chunk
        self._pipe = None

    def _pipeline(self):
        if self._pipe is None:          # load once and reuse across tasks
            import torch
            from seqfm import SeqFMPipeline
            device = ("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device
            self._pipe = SeqFMPipeline.from_pretrained(self.model_path, device=device, revision=self.revision,
                                                       chunk=self.chunk)
        return self._pipe

    def _fit_predict(self, task: fev.Task) -> list[datasets.DatasetDict]:
        pipe = self._pipeline()
        task.load_full_dataset()                      # (task.freq)
        with_known = bool(task.known_dynamic_columns)
        out = []
        for window in task.iter_windows():
            with self._record_inference_time():
                q = self._window_quantiles(task, window, pipe, with_known)
            predictions = {"predictions": q[:, LEVELS.index(0.5)]}
            for lv in task.quantile_levels:
                ix = np.flatnonzero(np.isclose(LEVELS, float(lv)))
                if len(ix) != 1:
                    raise ValueError(f"unsupported quantile level {lv}")
                predictions[str(lv)] = q[:, int(ix[0])]
            ds = datasets.Dataset.from_dict(predictions)
            out.append(fev.combine_univariate_predictions_to_multivariate(ds, target_columns=window.target_columns))
        return out

    def _window_quantiles(self, task, window, pipe, with_known: bool) -> np.ndarray:
        """[rows, 9, horizon] in fev's univariate order (items in order, their target columns in order)."""
        from seqfm._core.calendar import after
        col = getattr(window, "timestamp_column", "timestamp")
        if with_known:
            past, future = window.get_input_data()
            groups = item_groups(window, past, future, task.freq)
            parts, k = [], 0
            while k < len(groups):
                part, m = [], 0
                while k < len(groups) and (not part or m + len(groups[k]["targets"]) <= self.chunk):
                    part.append(groups[k])
                    m += len(groups[k]["targets"])
                    k += 1
                parts.append(pipe.predict_groups_arrays(part, window.horizon, task.freq)[0])
            return np.concatenate(parts)
        past, _ = fev.convert_input_data(window, adapter="datasets", as_univariate=True)
        values = past.with_format("numpy")
        parts = []
        for start in range(0, len(past), self.chunk):
            rows = values[start:min(start + self.chunk, len(past))]
            contexts = [np.asarray(a, dtype=np.float32)[-pipe.context:] for a in rows["target"]]
            starts = (after([np.asarray(t)[-1] if len(t) else None for t in rows[col]], task.freq)
                      if col in rows else None)
            parts.append(pipe.predict_arrays(contexts, window.horizon, task.freq, starts)[0])
        return np.concatenate(parts)


def item_groups(window, past, future, freq):
    """The items of a window: per item its target columns (in order) and its known-future covariates with their
    values over the horizon (seqfm.encode_covariate), and its forecast start (the step after its last timestamp)."""
    from seqfm import encode_covariate
    from seqfm._core.calendar import after
    tc, kc = list(window.target_columns), list(window.known_dynamic_columns)
    P, F = past.with_format("numpy"), future.with_format("numpy")
    cols = {c: P[c] for c in tc + kc}
    fut = {c: F[c] for c in kc}
    col = getattr(window, "timestamp_column", "timestamp")
    starts = None
    if freq and col in getattr(past, "column_names", []):
        starts = after([np.asarray(t)[-1] if len(t) else None for t in P[col]], freq)
    groups = []
    for i in range(len(past)):
        g = dict(targets=[np.asarray(cols[c][i], dtype=np.float32) for c in tc], past=[], known=[])
        if starts is not None:
            g["start"] = starts[i]
        for c in kc:
            g["known"] += encode_covariate(cols[c][i], fut[c][i])
        groups.append(g)
    return groups
