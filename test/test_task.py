import datasets
import numpy as np
import pandas as pd
import pydantic
import pytest

import fev
import fev.task


def test_when_get_input_data_called_then_datasets_are_returned(task_def: fev.Task):
    for window in task_def.iter_windows():
        past_data, future_data = window.get_input_data()
        assert isinstance(past_data, datasets.Dataset)
        assert isinstance(future_data, datasets.Dataset)


def test_when_get_input_data_called_then_datasets_contain_correct_columns(task_def):
    for window in task_def.iter_windows():
        past_data, future_data = window.get_input_data()
        expected_train_columns = (
            [task_def.id_column, task_def.timestamp_column, task_def.target]
            + task_def.static_columns
            + task_def.dynamic_columns
        )
        assert set(expected_train_columns) == set(past_data.column_names)

        expected_future_columns = [task_def.id_column, task_def.timestamp_column] + [
            c for c in task_def.dynamic_columns if c not in task_def.past_dynamic_columns
        ]
        assert set(expected_future_columns) == set(future_data.column_names)


def test_when_list_of_config_provided_then_benchmark_can_be_loaded():
    task_configs = [
        {
            "dataset_path": "autogluon/chronos_datasets",
            "dataset_config": "monash_m1_yearly",
            "horizon": 8,
        },
        {
            "dataset_path": "autogluon/chronos_datasets",
            "dataset_config": "monash_m1_yearly",
            "horizon": 48,
            "seasonality": 24,
        },
    ]
    benchmark = fev.Benchmark.from_list(task_configs)
    assert len(benchmark.tasks) == 2
    assert all(isinstance(task, fev.Task) for task in benchmark.tasks)


@pytest.mark.parametrize(
    "generate_univariate_targets_from",
    [["OT"], ["OT", "LULL", "HULL"]],
)
def test_when_generate_univariate_targets_from_used_then_one_instance_created_per_column(
    generate_univariate_targets_from,
):
    task = fev.Task(
        dataset_path="autogluon/fev_datasets",
        dataset_config="ETT_1H",
        generate_univariate_targets_from=generate_univariate_targets_from,
    )
    original_ds = datasets.load_dataset(task.dataset_path, task.dataset_config, split="train")
    expanded_ds = task.load_full_dataset()
    assert len(expanded_ds) == len(generate_univariate_targets_from) * len(original_ds)
    assert len(expanded_ds.features) == len(original_ds.features) - len(generate_univariate_targets_from) + 1
    assert len(np.unique(expanded_ds[task.id_column])) == len(expanded_ds)


def test_when_multiple_target_columns_set_to_all_used_then_all_columns_are_exploded():
    task = fev.Task(
        dataset_path="autogluon/fev_datasets",
        dataset_config="ETT_1H",
        generate_univariate_targets_from=fev.task.ALL_AVAILABLE_COLUMNS,
    )
    original_ds = datasets.load_dataset(task.dataset_path, task.dataset_config, split="train")
    num_sequence_columns = len(
        [
            col
            for col, feat in original_ds.features.items()
            if isinstance(feat, datasets.Sequence) and col != task.timestamp_column
        ]
    )
    expanded_ds = task.load_full_dataset()
    assert len(expanded_ds) == num_sequence_columns * len(original_ds)
    assert len(expanded_ds.features) == len(original_ds.features) - num_sequence_columns + 1
    assert len(np.unique(expanded_ds[task.id_column])) == len(expanded_ds)


@pytest.mark.parametrize(
    "config",
    [
        {"num_windows": -1},
        {"num_windows": 2, "initial_cutoff": -47},
        {"num_windows": 2, "initial_cutoff": -48, "window_step_size": "24h"},
        {"num_windows": 2, "initial_cutoff": "2021-01-01", "window_step_size": "-24h"},
        {"num_windows": 2, "window_step_size": "24h"},
        {"num_windows": 2, "window_step_size": 0},
    ],
)
def test_when_invalid_task_generator_config_provided_then_validation_error_is_raised(config):
    with pytest.raises(pydantic.ValidationError):
        fev.Task(dataset_path="my_dataset", horizon=24, **config)


@pytest.mark.parametrize(
    "config, expected_cutoffs",
    [
        ({"num_windows": 3}, [-36, -24, -12]),
        ({"num_windows": 3, "initial_cutoff": -48}, [-48, -36, -24]),
        ({"num_windows": 3, "initial_cutoff": -48, "window_step_size": 4}, [-48, -44, -40]),
        ({"num_windows": 2, "window_step_size": 4}, [-16, -12]),
        (
            {"num_windows": 2, "initial_cutoff": "2024-06-01", "window_step_size": "4h"},
            ["2024-06-01T00:00:00", "2024-06-01T04:00:00"],
        ),
        (
            {"num_windows": 2, "initial_cutoff": "2024-06-01", "window_step_size": "1ME"},
            ["2024-06-01T00:00:00", "2024-06-30T00:00:00"],
        ),
    ],
)
def test_when_using_rolling_evaluation_then_tasks_are_generated_with_correct_offsets(config, expected_cutoffs):
    task = fev.Task(dataset_path="my_dataset", horizon=12, **config)
    assert task.cutoffs == expected_cutoffs


@pytest.mark.parametrize("target", [["OT"], ["OT", "LULL", "HULL"]])
def test_when_multivariate_task_is_created_then_data_contains_correct_columns(target):
    task = fev.Task(
        dataset_path="autogluon/fev_datasets",
        dataset_config="ETT_1H",
        target=target,
    )
    past_data, future_data = task.get_window(0).get_input_data()
    assert set(past_data.column_names) == set([task.id_column, task.timestamp_column] + target)
    assert set(future_data.column_names) == set([task.id_column, task.timestamp_column])


@pytest.mark.parametrize("return_dict", [True, False])
def test_when_predictions_provided_as_dataset_dict_for_univariate_task_then_predictions_can_be_scored(return_dict):
    def naive_forecast_univariate(task: fev.Task) -> datasets.DatasetDict | list[dict]:
        predictions_per_window = []
        for window in task.iter_windows():
            past_data, future_data = window.get_input_data()
            predictions = []
            target = window.target_columns[0]
            for ts in past_data:
                predictions.append({"predictions": [ts[target][-1] for _ in range(task.horizon)]})
            if return_dict:
                predictions = datasets.DatasetDict({target: datasets.Dataset.from_list(predictions)})
            predictions_per_window.append(predictions)
        return predictions_per_window

    task = fev.Task(
        dataset_path="autogluon/chronos_datasets",
        dataset_config="monash_m1_yearly",
        eval_metric="MASE",
        extra_metrics=["WAPE"],
        horizon=4,
        num_windows=2,
    )
    predictions_per_window = naive_forecast_univariate(task)
    summary = task.evaluation_summary(predictions_per_window, model_name="naive")
    for metric in ["MASE", "WAPE"]:
        assert np.isfinite(summary[metric])


def naive_forecast_multivariate(task: fev.Task, return_dict: bool) -> list[datasets.DatasetDict | dict]:
    predictions_per_window = []
    for window in task.iter_windows():
        past_data, future_data = window.get_input_data()
        predictions = {}
        for col in task.target:
            predictions_for_column = []
            for ts in past_data:
                predictions_for_column.append({"predictions": [ts[col][-1] for _ in range(task.horizon)]})
            predictions[col] = predictions_for_column
        if not return_dict:
            predictions = datasets.DatasetDict({k: datasets.Dataset.from_list(v) for k, v in predictions.items()})
        predictions_per_window.append(predictions)
    return predictions_per_window


@pytest.mark.parametrize("target", [["OT"], ["OT", "LULL", "HULL"]])
@pytest.mark.parametrize("return_dict", [True, False])
def test_when_multivariate_task_is_used_then_predictions_can_be_scored(target, return_dict):
    task = fev.Task(
        dataset_path="autogluon/fev_datasets",
        dataset_config="ETT_1H",
        target=target,
        eval_metric="MASE",
        extra_metrics=["WAPE"],
        horizon=4,
    )

    predictions = naive_forecast_multivariate(task, return_dict=return_dict)
    summary = task.evaluation_summary(predictions, model_name="naive")
    for metric in ["MASE", "WAPE"]:
        assert np.isfinite(summary[metric])


def test_when_scores_per_item_called_then_returns_per_item_per_window_scores():
    task = fev.Task(
        dataset_path="autogluon/chronos_datasets",
        dataset_config="monash_m1_yearly",
        eval_metric="MASE",
        extra_metrics=["WAPE"],
        horizon=4,
        num_windows=2,
    )
    predictions_per_window = []
    for window in task.iter_windows():
        past_data, _ = window.get_input_data()
        target = window.target_columns[0]
        predictions_per_window.append([{"predictions": [ts[target][-1]] * task.horizon} for ts in past_data])

    df = task.scores_per_item(predictions_per_window)
    assert list(df.columns[:3]) == [task.id_column, "window", "target"]
    assert {"MASE", "WAPE"}.issubset(df.columns)
    n_items = len(task.get_window(0).get_ground_truth())
    assert len(df) == n_items * task.num_windows  # univariate -> one target per item
    assert set(df["window"]) == {0, 1}
    assert df["MASE"].notna().all()


def test_when_scores_per_item_for_multivariate_task_then_one_row_per_target():
    task = fev.Task(
        dataset_path="autogluon/fev_datasets",
        dataset_config="ETT_1H",
        target=["OT", "LULL", "HULL"],
        eval_metric="MASE",
        extra_metrics=["WAPE"],
        horizon=4,
    )
    predictions = naive_forecast_multivariate(task, return_dict=False)

    df = task.scores_per_item(predictions)
    assert set(df["target"]) == set(task.target)
    n_items = len(task.get_window(0).get_ground_truth())
    assert len(df) == n_items * len(task.target)


def test_when_per_item_scores_averaged_then_matches_evaluation_summary_for_decomposable_metrics():
    # For MAE, MASE and SQL the per-window aggregate is a plain mean over items, so averaging the
    # per-item scores (per window, then over windows) must reproduce the evaluation_summary values.
    # seasonality=1 keeps every item's seasonal error defined, avoiding NaN exclusions.
    quantile_levels = [0.1, 0.5, 0.9]
    task = fev.Task(
        dataset_path="autogluon/chronos_datasets",
        dataset_config="monash_m1_yearly",
        eval_metric="MASE",
        extra_metrics=["MAE", "SQL"],
        quantile_levels=quantile_levels,
        seasonality=1,
        horizon=4,
        num_windows=2,
    )
    predictions_per_window = []
    for window in task.iter_windows():
        past_data, _ = window.get_input_data()
        target = window.target_columns[0]
        preds = []
        for ts in past_data:
            forecast = [ts[target][-1]] * task.horizon
            preds.append({"predictions": forecast, **{str(q): forecast for q in quantile_levels}})
        predictions_per_window.append(preds)

    summary = task.evaluation_summary(predictions_per_window, model_name="naive")
    per_item = task.scores_per_item(predictions_per_window)

    for metric in ["MASE", "MAE", "SQL"]:
        # aggregate = mean over windows of the per-window mean over items
        aggregate = per_item.groupby("window")[metric].mean().mean()
        assert np.isclose(aggregate, summary[metric])


def test_when_scores_per_item_with_per_quantile_scores_then_breakdown_columns_added():
    quantile_levels = [0.1, 0.5, 0.9]
    task = fev.Task(
        dataset_path="autogluon/chronos_datasets",
        dataset_config="monash_m1_yearly",
        eval_metric="SQL",
        quantile_levels=quantile_levels,
        horizon=4,
    )
    predictions_per_window = []
    for window in task.iter_windows():
        past_data, _ = window.get_input_data()
        target = window.target_columns[0]
        preds = []
        for ts in past_data:
            forecast = [ts[target][-1]] * task.horizon
            preds.append({"predictions": forecast, **{str(q): forecast for q in quantile_levels}})
        predictions_per_window.append(preds)

    df = task.scores_per_item(predictions_per_window, per_quantile_scores=True)
    for q in quantile_levels:
        assert f"SQL[{q}]" in df.columns
    # overall SQL is the mean of the per-quantile-level scores
    per_level = df[[f"SQL[{q}]" for q in quantile_levels]].mean(axis=1)
    np.testing.assert_allclose(df["SQL"].to_numpy(), per_level.to_numpy())


def test_if_predictions_are_not_available_for_all_columns_then_error_is_raised():
    task = fev.Task(
        dataset_path="autogluon/fev_datasets",
        dataset_config="ETT_1H",
        target=["OT", "LULL"],
        horizon=4,
    )
    predictions = naive_forecast_multivariate(task, return_dict=False)
    predictions[0].pop("LULL")
    with pytest.raises(ValueError, match="Missing predictions for columns"):
        task.evaluation_summary(predictions, model_name="naive")


def test_when_multivariate_targets_have_different_precisions_then_univariate_conversion_preserves_values(tmp_path):
    ts = pd.date_range("2026-01-01", periods=5, freq="h").to_numpy()
    df = pd.DataFrame(
        {
            "id": ["A", "B"],
            "timestamp": [ts, ts],
            "x": [np.arange(5, dtype="float32"), np.arange(5, 10, dtype="float32")],
            "y": [np.arange(5) + 0.123456789, np.arange(5) + 0.25],
        }
    )
    df.to_parquet(tmp_path / "data.parquet")
    task = fev.Task(dataset_path=str(tmp_path / "data.parquet"), horizon=2, target=["x", "y"])

    past, future = fev.convert_input_data(task.get_window(0), adapter="datasets", as_univariate=True)

    assert list(past["id"]) == list(future["id"]) == ["0_A_x", "0_A_y", "1_B_x", "1_B_y"]
    assert list(past["target"]) == [values[:3].tolist() for row in df.itertuples() for values in (row.x, row.y)]


def test_when_converting_multivariate_task_to_univariate_then_sorting_ids_preserves_item_order(tmp_path):
    # "A" < "A_noop", but "A_noop_x" < "A_x", so naive "{id}_{col}" IDs don't sort in the item order
    item_ids = ["A", "A_noop", "B"]
    ts = pd.date_range("2026-01-01", periods=20, freq="h").to_numpy()
    df = pd.DataFrame({"id": item_ids, "timestamp": [ts] * 3, "x": [np.ones(20)] * 3, "y": [np.ones(20)] * 3})
    df.to_parquet(tmp_path / "data.parquet")
    task = fev.Task(dataset_path=str(tmp_path / "data.parquet"), horizon=4, target=["x", "y"])
    window = task.get_window(0)

    past, future = fev.convert_input_data(window, adapter="datasets", as_univariate=True)
    univariate_ids = list(past["id"])
    assert sorted(univariate_ids) == univariate_ids
    assert list(future["id"]) == univariate_ids
    assert [uid.split("_", 1)[1] for uid in univariate_ids] == ["A_x", "A_y", "A_noop_x", "A_noop_y", "B_x", "B_y"]


@pytest.mark.parametrize("target", [["OT"], ["OT", "LULL", "HULL"]])
@pytest.mark.parametrize("return_type", ["dict", "list", "DatasetDict", "Dataset"])
@pytest.mark.parametrize("univariate_target_column", ["target", "CUSTOM_TARGET"])
def test_when_using_univariate_model_on_multivariate_task_via_adapters_then_predictions_can_be_scores(
    target, return_type, univariate_target_column
):
    def naive_forecast_univariate(task: fev.Task):
        predictions_per_window = []
        for window in task.iter_windows():
            past_data, future_data = fev.convert_input_data(
                window, adapter="datasets", as_univariate=True, univariate_target_column=univariate_target_column
            )
            predictions = []
            for ts in past_data:
                predictions.append({"predictions": [ts[univariate_target_column][-1] for _ in range(task.horizon)]})
            match return_type:
                case "list":
                    pass
                case "dict":
                    predictions = {univariate_target_column: predictions}
                case "DatasetDict":
                    predictions = datasets.DatasetDict(
                        {univariate_target_column: datasets.Dataset.from_list(predictions)}
                    )
                case "Dataset":
                    predictions = datasets.Dataset.from_list(predictions)
            predictions_per_window.append(predictions)
        return predictions_per_window

    task = fev.Task(
        dataset_path="autogluon/fev_datasets",
        dataset_config="ETT_1H",
        target=target,
        eval_metric="MASE",
        extra_metrics=["WAPE"],
        horizon=4,
    )

    predictions_per_window = []
    for predictions in naive_forecast_univariate(task):
        predictions_per_window.append(
            fev.utils.combine_univariate_predictions_to_multivariate(predictions, target_columns=task.target_columns)
        )
    summary = task.evaluation_summary(predictions_per_window, model_name="naive")
    for metric in ["MASE", "WAPE"]:
        assert np.isfinite(summary[metric])


@pytest.mark.parametrize(
    "horizon, initial_cutoff, min_context_length, expected_num_items",
    [(8, None, 10, 419), (8, None, 1, 518), (30, None, 1, 31), (8, -20, 1, 406)],
)
def test_when_some_series_have_too_few_observations_then_they_get_filtered_out(
    horizon, initial_cutoff, min_context_length, expected_num_items
):
    task = fev.Task(
        dataset_path="autogluon/chronos_datasets",
        dataset_config="monash_tourism_yearly",
        horizon=horizon,
        initial_cutoff=initial_cutoff,
        min_context_length=min_context_length,
    )
    assert len(task.get_window(0).get_input_data()[0]) == expected_num_items


@pytest.mark.parametrize(
    "horizon, initial_cutoff, min_context_length",
    [(50, None, 1), (8, -50, 1), (8, None, 100), (8, "2020-01-01", 1), (8, "1903-05-01", 1)],
)
def test_when_all_series_have_too_few_observations_then_exception_is_raised(
    horizon, initial_cutoff, min_context_length
):
    task = fev.Task(
        dataset_path="autogluon/chronos_datasets",
        dataset_config="monash_tourism_yearly",
        horizon=horizon,
        initial_cutoff=initial_cutoff,
        min_context_length=min_context_length,
    )
    with pytest.raises(ValueError, match="All time series in the dataset are too short"):
        task.get_window(0).get_input_data()


@pytest.mark.parametrize(
    "target, known_cols, past_cols",
    [
        ("OT", [], []),
        ("OT", ["LULL"], ["HULL", "HUFL"]),
        (["OT", "LUFL"], ["LULL"], ["HULL", "HUFL"]),
    ],
)
def test_when_covariate_columns_are_provided_then_only_correct_columns_are_loaded(target, known_cols, past_cols):
    task = fev.Task(
        dataset_path="autogluon/fev_datasets",
        dataset_config="ETT_1H",
        target=target,
        past_dynamic_columns=past_cols,
        known_dynamic_columns=known_cols,
    )
    for window in task.iter_windows():
        past, future = window.get_input_data()
        assert set(past.column_names) == set(["id", "timestamp"] + task.target_columns + past_cols + known_cols)
        assert set(future.column_names) == set(["id", "timestamp"] + known_cols)


def test_when_dataset_is_long_format_parquet_then_task_loads_it(tmp_path):
    rows = []
    for i in range(3):
        for t in range(20):
            rows.append(
                {
                    "item_id": f"id_{i}",
                    "timestamp": pd.Timestamp("2020-01-01") + pd.Timedelta(days=t),
                    "target": float(i * 100 + t),
                    "category": ["A", "B", "C"][i],
                }
            )
    df = pd.DataFrame(rows)
    parquet_path = tmp_path / "long.parquet"
    df.to_parquet(parquet_path)

    task = fev.Task(
        dataset_path=str(parquet_path),
        id_column="item_id",
        horizon=4,
        static_columns=["category"],
    )
    ds = task.load_full_dataset()
    assert len(ds) == 3
    assert isinstance(ds.features["item_id"], datasets.Value)
    assert isinstance(ds.features["category"], datasets.Value)
    assert isinstance(ds.features["timestamp"], datasets.Sequence)
    assert isinstance(ds.features["target"], datasets.Sequence)

    past, future = task.get_window(0).get_input_data()
    assert len(past) == 3
    assert len(future) == 3
    assert len(past[0]["target"]) == 16
    assert len(future[0]["timestamp"]) == 4


def test_when_datasets_prefix_is_set_then_config_dataset_is_loaded_from_mirror(tmp_path, monkeypatch):
    dataset_config = "test_dataset"
    mirror_dir = tmp_path / "mirror" / dataset_config
    mirror_dir.mkdir(parents=True)
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "cache")
    mirror_dataset = datasets.Dataset.from_dict(
        {
            "id": ["series_0"],
            "timestamp": [[pd.Timestamp("2020-01-01") + pd.Timedelta(days=t) for t in range(4)]],
            "target": [[float(t) for t in range(4)]],
        }
    )
    mirror_dataset.to_parquet(mirror_dir / "data.parquet")
    monkeypatch.setenv("FEV_DATASETS_PREFIX", str(tmp_path / "mirror"))
    monkeypatch.setattr(fev.task.utils, "validate_time_series_dataset", lambda *args, **kwargs: None)

    task = fev.Task(
        dataset_path="autogluon/fev_datasets",
        dataset_config=dataset_config,
        horizon=2,
    )

    loaded_dataset = task.load_full_dataset(num_proc=1)

    assert len(loaded_dataset) == 1
    assert loaded_dataset[0]["id"] == "series_0"


def test_when_predictions_have_indices_then_evaluation_uses_selected_order(tmp_path):
    dataset_path = tmp_path / "data.parquet"
    timestamps = pd.date_range("2024-01-01", periods=10, freq="D")
    datasets.Dataset.from_list(
        [
            {"id": "A", "timestamp": timestamps, "target": [0.0] * 10},
            {"id": "B", "timestamp": timestamps, "target": [100.0] * 10},
        ]
    ).to_parquet(dataset_path)

    task = fev.Task(dataset_path=str(dataset_path), horizon=2, eval_metric="MAE")

    sorted_preds = datasets.Dataset.from_list(
        [
            {"id": "B", "predictions": [100.0, 100.0]},
            {"id": "A", "predictions": [0.0, 0.0]},
        ]
    ).sort("id")
    assert sorted_preds._indices is not None

    summary = task.evaluation_summary([sorted_preds], model_name="sorted")
    assert np.isclose(summary["MAE"], 0.0)

    window = task.get_window(0)
    direct_scores = window.compute_metrics(
        datasets.DatasetDict({"target": sorted_preds}),
        metrics=task.metrics,
        seasonality=task.seasonality,
        quantile_levels=task.quantile_levels,
    )
    assert np.isclose(direct_scores["MAE"], 0.0)

    subset_preds = datasets.Dataset.from_list(
        [
            {"predictions": [0.0, 0.0]},
            {"predictions": [float("nan"), float("nan")]},
            {"predictions": [100.0, 100.0]},
        ]
    ).select([0, 2])
    assert subset_preds._indices is not None

    subset_summary = task.evaluation_summary([subset_preds], model_name="subset")
    assert np.isclose(subset_summary["MAE"], 0.0)


@pytest.mark.parametrize(
    "start_offsets, length_offsets, initial_cutoff, expected",
    [
        ([0, 0, 0], [0, 0, 0], None, True),
        ([0, 2, 0], [2, 0, 2], None, True),  # different starts, same ends
        ([0, 0, 0], [0, 3, 0], None, False),  # different ends
        ([0, 0, 0], [0, 3, 0], 10, True),  # different ends, same starts
        ([0, 2, 0], [2, 0, 0], 10, False),  # different starts
        ([0, 2, 0], [0, 3, 0], "2020-01-12", True),
    ],
)
def test_when_series_have_different_start_or_end_then_has_aligned_cutoffs_is_correct(
    tmp_path, start_offsets, length_offsets, initial_cutoff, expected
):
    rows = []
    for i, (start_offset, length_offset) in enumerate(zip(start_offsets, length_offsets)):
        start = pd.Timestamp("2020-01-01") + pd.Timedelta(days=start_offset)
        for timestamp in pd.date_range(start, periods=20 + length_offset, freq="D"):
            rows.append({"id": f"id_{i}", "timestamp": timestamp, "target": 1.0})
    parquet_path = tmp_path / "data.parquet"
    pd.DataFrame(rows).to_parquet(parquet_path)

    task = fev.Task(dataset_path=str(parquet_path), horizon=4, initial_cutoff=initial_cutoff)
    assert task.has_aligned_cutoffs is expected


@pytest.mark.parametrize(
    "bad_predictions, match",
    [
        # Compensating quantile lengths across items: total flattened size equals N * H * Q (8),
        # which previously bypassed validation and silently scrambled values during reshape.
        (
            [
                {"predictions": [1.0, 2.0], "0.1": [0.1], "0.9": [10.0, 20.0, 30.0]},
                {"predictions": [3.0, 4.0], "0.1": [40.0, 50.0, 60.0], "0.9": [0.9]},
            ],
            "wrong length",
        ),
        # Null list entry in a quantile column
        (
            [
                {"predictions": [1.0, 2.0], "0.1": None, "0.9": [1.5, 2.5]},
                {"predictions": [3.0, 4.0], "0.1": [2.5, 3.5], "0.9": [3.5, 4.5]},
            ],
            "wrong length",
        ),
        # Arrow null (None) inside point predictions previously bypassed pc.all(pc.is_finite(...))
        (
            [
                {"predictions": [1.0, None], "0.1": [0.5, 0.5], "0.9": [1.5, 1.5]},
                {"predictions": [3.0, 4.0], "0.1": [2.5, 2.5], "0.9": [3.5, 3.5]},
            ],
            "NaN, Inf, or null",
        ),
        # Arrow null (None) inside quantile predictions
        (
            [
                {"predictions": [1.0, 2.0], "0.1": [0.5, None], "0.9": [1.5, 1.5]},
                {"predictions": [3.0, 4.0], "0.1": [2.5, 2.5], "0.9": [3.5, 3.5]},
            ],
            "NaN, Inf, or null",
        ),
        # All-null list<null> column previously raised ArrowNotImplementedError instead of ValueError
        (
            [
                {"predictions": [None, None], "0.1": [0.5, 0.5], "0.9": [1.5, 1.5]},
                {"predictions": [3.0, 4.0], "0.1": [2.5, 2.5], "0.9": [3.5, 3.5]},
            ],
            "NaN, Inf, or null",
        ),
        # Non-numeric values previously raised ArrowNotImplementedError instead of ValueError
        (
            [
                {"predictions": ["a", "b"], "0.1": [0.5, 0.5], "0.9": [1.5, 1.5]},
                {"predictions": ["c", "d"], "0.1": [2.5, 2.5], "0.9": [3.5, 3.5]},
            ],
            "must be numeric",
        ),
        # Standard NaN / Inf values continue to be rejected with ValueError
        (
            [
                {"predictions": [1.0, float("inf")], "0.1": [0.5, 0.5], "0.9": [1.5, 1.5]},
                {"predictions": [3.0, 4.0], "0.1": [2.5, 2.5], "0.9": [3.5, 3.5]},
            ],
            "NaN or Inf",
        ),
    ],
)
def test_when_predictions_have_invalid_lengths_nulls_or_non_finite_values_then_validation_raises(
    tmp_path, bad_predictions, match
):
    dataset_path = tmp_path / "data.parquet"
    timestamps = pd.date_range("2024-01-01", periods=6, freq="D")
    datasets.Dataset.from_list(
        [
            {"id": "A", "timestamp": timestamps, "target": [1.0] * 6},
            {"id": "B", "timestamp": timestamps, "target": [2.0] * 6},
        ]
    ).to_parquet(dataset_path)

    task = fev.Task(
        dataset_path=str(dataset_path),
        horizon=2,
        eval_metric="MQL",
        quantile_levels=[0.1, 0.9],
    )

    with pytest.raises(ValueError, match=match):
        task.evaluation_summary([bad_predictions], model_name="bad_model")


def test_when_predictions_have_valid_integer_values_then_validation_passes(tmp_path):
    dataset_path = tmp_path / "data.parquet"
    timestamps = pd.date_range("2024-01-01", periods=6, freq="D")
    datasets.Dataset.from_list(
        [
            {"id": "A", "timestamp": timestamps, "target": [1.0] * 6},
            {"id": "B", "timestamp": timestamps, "target": [2.0] * 6},
        ]
    ).to_parquet(dataset_path)

    task = fev.Task(
        dataset_path=str(dataset_path),
        horizon=2,
        eval_metric="MQL",
        quantile_levels=[0.1, 0.9],
    )
    valid_int_preds = [
        {"predictions": [1, 2], "0.1": [0, 1], "0.9": [2, 3]},
        {"predictions": [2, 3], "0.1": [1, 2], "0.9": [3, 4]},
    ]
    summary = task.evaluation_summary([valid_int_preds], model_name="int_model")
    assert np.isfinite(summary["MQL"])
