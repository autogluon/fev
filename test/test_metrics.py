import datasets
import numpy as np
import pandas as pd
import pytest
from autogluon.timeseries import TimeSeriesPredictor

import fev
from fev.metrics import AVAILABLE_METRICS, _seasonal_error_per_item


# Include datasets with NaN values (nn5) and all-zero history values (covid deaths)
@pytest.fixture(scope="module", params=["nn5", "monash_covid_deaths"])
def model_setup(tmp_path_factory, request):
    def _to_pandas(ds: datasets.Dataset) -> pd.DataFrame:
        return ds.to_pandas().explode(["timestamp", "target"]).infer_objects()

    task = fev.Task(
        dataset_path="autogluon/chronos_datasets",
        dataset_config=request.param,
        horizon=59,
        seasonality=3,
        quantile_levels=[0.1, 0.5, 0.9],
    )
    window = task.get_window(0)
    train, future = window.get_input_data()
    test = window.get_ground_truth()

    train_df = _to_pandas(train).rename(columns={"id": "item_id"})
    test_df = _to_pandas(test).rename(columns={"id": "item_id"})

    predictor = TimeSeriesPredictor(
        prediction_length=task.horizon,
        eval_metric_seasonal_period=task.seasonality,
        quantile_levels=task.quantile_levels,
        path=tmp_path_factory.mktemp("predictor"),
    ).fit(train_df, hyperparameters={"SeasonalNaive": {}}, verbosity=0)

    return task, train_df, test_df, predictor


def _fev_predictions(predictor, train_df):
    """Build fev-formatted predictions (one dict per item) from an AutoGluon predictor."""
    ag_predictions = predictor.predict(train_df).rename(columns={"mean": "predictions"})
    return [pred.to_dict("list") for _, pred in ag_predictions.groupby("item_id", as_index=False)]


# NZQL and ACE have no AutoGluon counterpart; they are checked against hand-computed references.
@pytest.mark.parametrize("eval_metric", [m for m in AVAILABLE_METRICS if m not in ("NZQL", "ACE")])
def test_when_metrics_computed_then_score_matches_autogluon(model_setup, eval_metric):
    task, train_df, test_df, predictor = model_setup
    task.eval_metric = eval_metric

    full_df = pd.concat([train_df, test_df])
    if task.eval_metric == "MQL":
        # MQL metric not implemented in AG
        ag_score = predictor.evaluate(full_df, metrics=["WQL"])["WQL"] * -1
        ag_score *= test_df["target"].abs().mean()
    else:
        ag_score = predictor.evaluate(full_df, metrics=[task.eval_metric])[task.eval_metric] * -1

    fev_score = task.evaluation_summary([_fev_predictions(predictor, train_df)], model_name="")[eval_metric]

    assert np.isclose(ag_score, fev_score)


def _reference_seasonal_error_per_item(arrays, seasonality, aggregate_fn):
    """Simple for-loop reference implementation for testing."""
    result = []
    for arr in arrays:
        if len(arr) <= seasonality:
            result.append(float("nan"))
        else:
            diffs = arr[seasonality:] - arr[:-seasonality]
            errors = aggregate_fn(diffs)
            mean_error = np.nanmean(errors)
            result.append(mean_error)
    return np.array(result, dtype="float64")


def _arrays_to_flat(arrays):
    """Helper to convert list of 1D arrays to flat [total_T, 1] + lengths [N]."""
    lengths = np.array([len(a) for a in arrays], dtype=np.int64)
    flat = np.concatenate(arrays).astype(np.float64).reshape(-1, 1) if arrays else np.empty((0, 1), dtype=np.float64)
    return flat, lengths


@pytest.mark.parametrize("aggregate_fn", [np.abs, np.square])
def test_seasonal_error_per_item(aggregate_fn):
    """Test vectorized impl against reference with mixed edge cases."""
    arrays = [
        np.array([1.0]),  # too short
        np.array([1.0, 2.0, np.nan, 4.0, 5.0]),  # has NaN
        np.array([np.nan, np.nan, np.nan, np.nan]),  # all NaN
        np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),  # normal
        np.array([1.0, 2.0]),  # too short
        np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0]),  # longer series
    ]
    seasonality = 2

    flat, lengths = _arrays_to_flat(arrays)
    result = _seasonal_error_per_item(
        y_past=flat, y_past_lengths=lengths, seasonality=seasonality, aggregate_fn=aggregate_fn
    )[:, 0]
    expected = _reference_seasonal_error_per_item(arrays, seasonality, aggregate_fn)

    np.testing.assert_allclose(result, expected)


def test_seasonal_error_per_item_empty():
    """Test with empty input."""
    flat, lengths = _arrays_to_flat([])
    result = _seasonal_error_per_item(y_past=flat, y_past_lengths=lengths, seasonality=2, aggregate_fn=np.abs)
    assert result.size == 0
    assert result.dtype == np.float64


@pytest.mark.parametrize("metric_type", [fev.metrics.MASE, fev.metrics.SQL])
def test_zero_seasonal_error_with_epsilon(metric_type):
    # The three histories have seasonal errors of zero, one, and NaN (too short).
    y_past, lengths = _arrays_to_flat([[3, 3], [0, 1], [9]])
    y_true = np.array([2.0, 1.0, 5.0]).reshape(-1, 1, 1)
    y_pred = np.zeros_like(y_true)
    inputs = {
        "y_true": y_true,
        "y_pred": y_pred,
        "q_pred": y_pred[..., None],
        "quantile_levels": [0.5],
        "y_past": y_past,
        "y_past_lengths": lengths,
        "seasonality": 1,
    }
    with np.errstate(divide="ignore"):
        np.testing.assert_allclose(metric_type().compute(**inputs), [1.0])
    np.testing.assert_allclose(metric_type(epsilon=0.5).compute(**inputs), [(4.0 + 1.0) / 2])


def _nzql(y_true, q_pred, y_past, y_past_lengths, quantile_levels):
    """Convenience wrapper: compute NZQL from explicit arrays (seasonality is unused by NZQL)."""
    per_dim = fev.metrics.NZQL().compute(
        y_true=y_true,
        y_pred=q_pred[..., 0],
        y_past=y_past,
        y_past_lengths=y_past_lengths,
        q_pred=q_pred,
        seasonality=1,
        quantile_levels=quantile_levels,
    )
    return float(np.mean(per_dim))


def test_nzql_matches_reference():
    """Median-only NZQL against a hand-computed reference, including a zero-history exclusion."""
    # Two items, horizon 2. Item 0 mean non-zero abs history = (1+3)/2 = 2; item 1 = (2+4)/2 = 3.
    y_past = np.array([[0.0], [1.0], [3.0], [2.0], [0.0], [4.0]])  # concatenated, [total_T, D]
    y_past_lengths = np.array([3, 3])
    y_true = np.array([[[2.0], [0.0]], [[0.0], [6.0]]])  # [N, H, D]
    q_pred = np.array([[[[1.0]], [[0.0]]], [[[0.0]], [[3.0]]]])  # [N, H, D, Q=1] at q=0.5

    got = _nzql(y_true, q_pred, y_past, y_past_lengths, [0.5])
    # Pinball loss at q=0.5 is |y - q|; normalize by each item's non-zero historical magnitude.
    expected = float(np.mean([1 / 2.0, 0.0, 0.0, 3 / 3.0]))
    assert np.isclose(got, expected)


def test_nzql_excludes_zero_history_item():
    """An item whose entire history is zero has an undefined denominator and is dropped."""
    y_past = np.array([[0.0], [0.0], [5.0], [5.0]])  # item0 all-zero history, item1 mean non-zero abs = 5
    y_past_lengths = np.array([2, 2])
    y_true = np.array([[[1.0]], [[1.0]]])  # [N, H=1, D]
    q_pred = np.array([[[[0.0]]], [[[0.0]]]])  # only item1 counts: |1-0|/5 = 0.2

    got = _nzql(y_true, q_pred, y_past, y_past_lengths, [0.5])
    assert np.isclose(got, 0.2)


def test_nzql_history_scale():
    """The historical scale is computed independently for ragged multi-dimensional histories."""
    y_past = np.array(
        [
            [0.0, np.nan],
            [1.0, -2.0],
            [3.0, 4.0],
            [0.0, 0.0],
            [np.nan, 5.0],
            [-1.0, 7.0],
        ]
    )
    y_past_lengths = np.array([3, 0, 3])

    nzql_scale = fev.metrics.NZQL._mean_nonzero_abs_history_per_item(y_past, y_past_lengths)

    np.testing.assert_allclose(nzql_scale, [[2.0, 3.0], [np.nan, np.nan], [1.0, 6.0]])


def _ace(y_true, q_pred, quantile_levels, reduce_axes=(0, 1)):
    """Convenience wrapper: compute all ACE scores from explicit arrays (the history is unused by ACE)."""
    return fev.metrics.ACE().compute_scores(
        y_true=y_true,
        y_pred=q_pred[..., 0],
        y_past=np.empty((0, y_true.shape[2])),
        y_past_lengths=np.zeros(len(y_true), dtype=np.int64),
        q_pred=q_pred,
        seasonality=1,
        quantile_levels=quantile_levels,
        reduce_axes=reduce_axes,
        per_quantile_scores=True,
    )


def test_ace_matches_hand_computed_reference():
    """The "80%" interval between the 0.1 and 0.9 quantiles holds only half of the 20 observed values."""
    # Observed values are 1..20, so a constant forecast of k covers exactly k of them (ties count as covered).
    y_true = np.arange(1.0, 21.0).reshape(2, 10, 1)  # [N, H, D]
    q_pred = np.broadcast_to([7.0, 11.0, 17.0], (2, 10, 1, 3))  # coverage 0.35, 0.55, 0.85
    expected = {"ACE": 0.35 / 3, "ACE[0.1]": 0.25, "ACE[0.5]": 0.05, "ACE[0.9]": 0.05}

    scores = _ace(y_true, q_pred, [0.1, 0.5, 0.9])
    assert scores.keys() == expected.keys()
    for name, value in expected.items():
        np.testing.assert_allclose(scores[name], [value])

    # The order of quantile levels does not matter
    reordered = _ace(y_true, q_pred[..., ::-1], [0.9, 0.5, 0.1])
    for name, value in expected.items():
        np.testing.assert_allclose(reordered[name], [value])

    # Per item: item 0 holds 1..10 (coverage 0.7, 1, 1), item 1 holds 11..20 (coverage 0, 0.1, 0.7)
    per_item = _ace(y_true, q_pred, [0.1, 0.5, 0.9], reduce_axes=(1,))
    np.testing.assert_allclose(per_item["ACE"], [[(0.6 + 0.5 + 0.1) / 3], [(0.1 + 0.4 + 0.2) / 3]])


def test_ace_ignores_missing_values():
    """Two of the four observed values are covered; counting the missing ones as misses would give 2 / 6."""
    y_true = np.array([1.0, 2.0, np.nan, 3.0, 4.0, np.nan]).reshape(1, 6, 1)
    scores = _ace(y_true, np.full((1, 6, 1, 1), 2.0), [0.5])
    np.testing.assert_allclose(scores["ACE"], [0.0], atol=1e-12)


def test_ace_keeps_targets_separate():
    """Opposite errors in two targets must not cancel out: pooled coverage would be a perfect 0.5."""
    y_true = np.tile(np.arange(1.0, 11.0).reshape(1, 10, 1), (1, 1, 2))
    q_pred = np.broadcast_to(np.array([[2.0], [8.0]]), (1, 10, 2, 1))  # coverage 0.2 and 0.8
    np.testing.assert_allclose(_ace(y_true, q_pred, [0.5])["ACE"], [0.3, 0.3])


def test_ace_matches_reference_on_real_data(model_setup):
    """The score reported by the task equals a separate per-quantile calculation (nn5 has missing values)."""
    task, train_df, test_df, predictor = model_setup
    task.eval_metric = "ACE"
    predictions = _fev_predictions(predictor, train_df)

    actual = test_df["target"].to_numpy(dtype="float64")
    gaps = []
    for q in task.quantile_levels:
        forecast = np.concatenate([pred[str(q)] for pred in predictions])
        hits = [y <= f for y, f in zip(actual, forecast) if not np.isnan(y)]
        gaps.append(abs(sum(hits) / len(hits) - q))

    assert np.isclose(task.evaluation_summary([predictions], model_name="")["ACE"], sum(gaps) / len(gaps))


@pytest.mark.parametrize("metric_name", ["MQL", "WQL", "SQL", "NZQL", "ACE"])
def test_when_per_quantile_scores_then_overall_equals_mean_of_per_level(model_setup, metric_name):
    task, train_df, _, predictor = model_setup
    task.eval_metric = metric_name

    summary = task.evaluation_summary([_fev_predictions(predictor, train_df)], model_name="", per_quantile_scores=True)

    per_level = [summary[f"{metric_name}[{q}]"] for q in task.quantile_levels]
    assert np.isclose(summary[metric_name], np.mean(per_level))


@pytest.mark.parametrize("metric_name", ["MQL", "WQL", "SQL", "NZQL", "ACE"])
def test_when_per_quantile_scores_disabled_then_no_per_level_keys(model_setup, metric_name):
    task, train_df, _, predictor = model_setup
    task.eval_metric = metric_name

    summary = task.evaluation_summary([_fev_predictions(predictor, train_df)], model_name="")

    assert metric_name in summary
    assert not any(key.startswith(f"{metric_name}[") for key in summary)


def test_when_per_quantile_scores_then_non_quantile_metrics_have_no_breakdown(model_setup):
    task, train_df, _, predictor = model_setup
    task.eval_metric = "MASE"
    task.extra_metrics = ["MAE", "SQL"]

    summary = task.evaluation_summary([_fev_predictions(predictor, train_df)], model_name="", per_quantile_scores=True)

    # Quantile metric is broken down per level
    assert all(f"SQL[{q}]" in summary for q in task.quantile_levels)
    # Non-quantile metrics emit only their overall score
    assert not any(key.startswith("MAE[") or key.startswith("MASE[") for key in summary)
