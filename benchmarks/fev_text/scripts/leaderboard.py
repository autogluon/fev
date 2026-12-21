"""fev-text leaderboard, computed from per-item scores (`models/evaluate.py --per-item`).

Each item's error is divided by the baseline's (seasonal naive), clipped, and averaged in log space over the targets.
Items are weighted so that every unit (a base window with its counterfactual variants) counts equally within its
scenario family, and every family counts equally; units and families are read from the `_meta` column of the data.
Confidence intervals resample units within each family.
"""

import os
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

HF_REPO = "autogluon/fev_text_datasets"


@cache
def load_item_metadata(source: str = HF_REPO) -> pd.DataFrame:
    """Unit and family of every item, from the `_meta` column of the data (a local directory or a Hugging Face repo)."""
    if Path(source).is_dir():
        root = Path(source)
    else:
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(repo_id=source, repo_type="dataset", allow_patterns="*/*.parquet"))
    frames = [pd.read_parquet(p, columns=["id", "_meta"]) for p in sorted(root.glob("*/*.parquet"))]
    meta = pd.concat(frames, ignore_index=True)
    return pd.DataFrame(meta["_meta"].tolist(), index=meta["id"].rename("item_id"))[["unit", "family"]]


def _log_ratios(results, metric_column, baseline_model, min_relative_error, max_relative_error) -> pd.DataFrame:
    """Clipped log error ratio vs the baseline, per item (rows) and model (columns), averaged over targets."""
    errors = results.pivot_table(index=["task_name", "item_id", "target"], columns="model_name", values=metric_column)
    if baseline_model not in errors:
        raise ValueError(f"results do not include the baseline model {baseline_model!r}")
    incomplete = errors.columns[errors.isna().any()].tolist()
    if incomplete:
        raise ValueError(f"models with missing per-item scores: {incomplete}")
    ratios = errors.div(errors[baseline_model], axis=0).clip(min_relative_error, max_relative_error)
    return np.log(ratios).groupby(level=["task_name", "item_id"]).mean().droplevel("task_name")


def _rows_and_weights(units: list[str], unit_rows: dict, unit_family: dict) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the given units and their weights: units count equally within a family, families count equally."""
    n_units = pd.Series([unit_family[u] for u in units]).value_counts()
    rows, weights = [], []
    for u in units:
        r = unit_rows[u]
        rows.append(r)
        weights.append(np.full(len(r), 1.0 / (len(n_units) * n_units[unit_family[u]] * len(r))))
    return np.concatenate(rows), np.concatenate(weights)


def _scores(log_ratios: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted win rate and skill score per model."""
    skill = 1 - np.exp(weights @ log_ratios)
    n_models = log_ratios.shape[1]
    beats = (log_ratios[:, :, None] < log_ratios[:, None, :]) + 0.5 * (
        log_ratios[:, :, None] == log_ratios[:, None, :]
    )
    beats[:, np.arange(n_models), np.arange(n_models)] = 0
    win_rate = weights @ (beats.sum(axis=2) / max(n_models - 1, 1))
    return win_rate, skill


def compute_leaderboard(
    results: pd.DataFrame,
    metric_column: str = "MQL",
    baseline_model: str = "seasonal_naive",
    min_relative_error: float = 1 / 30,
    max_relative_error: float = 30.0,
    n_resamples: int | None = None,
    seed: int = 123,
    data: str | None = None,
    summaries: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Leaderboard from per-item scores, with the columns of `fev.analysis.leaderboard`.

    Parameters
    ----------
    results : pd.DataFrame
        Per-item scores (`<model>_items.csv`) of one or more models, including the baseline model.
    metric_column : str
        Metric to rank by, e.g. `MQL` or `MAE`.
    baseline_model : str
        Model that relative errors are computed against.
    min_relative_error, max_relative_error : float
        Bounds that each item's relative error is clipped to.
    n_resamples : int, optional
        Number of bootstrap resamples for 95% confidence intervals.
    seed : int
        Random seed of the bootstrap.
    data : str, optional
        fev-text data to read the item metadata from: Hugging Face repo id or local directory. Defaults to
        `FEV_DATASETS_PREFIX` if set, otherwise the Hugging Face repo.
    summaries : pd.DataFrame, optional
        Task summaries (`<model>.csv`) of the same models. If given, adds `mean_e2e_time_s_per100`: the total training
        and inference time over all tasks, per 100 items.
    """
    log_ratios = _log_ratios(results, metric_column, baseline_model, min_relative_error, max_relative_error)
    meta = load_item_metadata(data or os.environ.get("FEV_DATASETS_PREFIX") or HF_REPO)
    item_units = meta.loc[log_ratios.index, "unit"].to_numpy()
    unit_rows = {u: np.flatnonzero(item_units == u) for u in dict.fromkeys(item_units)}
    unit_family = dict(zip(meta["unit"], meta["family"]))
    values = log_ratios.to_numpy()

    rows, weights = _rows_and_weights(list(unit_rows), unit_rows, unit_family)
    win_rate, skill = _scores(values[rows], weights)
    out = pd.DataFrame({"win_rate": win_rate, "skill_score": skill}, index=log_ratios.columns)

    if n_resamples:
        rng = np.random.default_rng(seed)
        by_family = pd.Series(unit_family).groupby(lambda u: unit_family[u]).groups
        samples = []
        for _ in range(n_resamples):
            units = [u for members in by_family.values() for u in rng.choice(list(members), size=len(members))]
            rows, weights = _rows_and_weights(units, unit_rows, unit_family)
            samples.append(_scores(values[rows], weights))
        for k, col in enumerate(["win_rate", "skill_score"]):
            lower, upper = np.quantile([s[k] for s in samples], [0.025, 0.975], axis=0)
            out[f"{col}_lower"], out[f"{col}_upper"] = lower, upper
        out = out[
            ["win_rate", "win_rate_lower", "win_rate_upper", "skill_score", "skill_score_lower", "skill_score_upper"]
        ]

    if summaries is not None:
        e2e_time = summaries.groupby("model_name")[["training_time_s", "inference_time_s"]].sum().sum(axis=1)
        num_items = (
            results.drop_duplicates(["model_name", "task_name", "item_id", "window"]).groupby("model_name").size()
        )
        out["mean_e2e_time_s_per100"] = 100 * e2e_time.reindex(out.index) / num_items.reindex(out.index)

    return out.sort_values("win_rate", ascending=False).rename_axis("model_name")
