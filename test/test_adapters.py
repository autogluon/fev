import datasets
import numpy as np
import pandas as pd
import pytest

import fev
from fev.adapters import GluonTSAdapter


def _make_task_with_categorical_covariate(tmp_path, known_values_per_item, past_dynamic_values_per_item=None):
    records = []
    for idx, values in enumerate(known_values_per_item):
        total_len = len(values)
        ts = pd.date_range("2024-01-01", periods=total_len, freq="D")
        record = {
            "id": f"item_{idx}",
            "timestamp": ts,
            "target": [float(i) for i in range(total_len)],
            "known_cat": values,
        }
        if past_dynamic_values_per_item is not None:
            record["past_cat"] = past_dynamic_values_per_item[idx]
        records.append(record)
    parquet_path = tmp_path / "data.parquet"
    datasets.Dataset.from_list(records).to_parquet(parquet_path)
    known_cols = ["known_cat"]
    past_cols = ["past_cat"] if past_dynamic_values_per_item is not None else []
    return fev.Task(
        dataset_path=str(parquet_path),
        horizon=2,
        known_dynamic_columns=known_cols,
        past_dynamic_columns=past_cols,
    )


def test_when_gluonts_adapter_converts_categorical_covariates_then_past_and_future_codes_align(tmp_path):
    # Past contains ["A", "B", "C", "A"]; future contains ["B", "C"] for item_0 and ["B", "D"] for item_1.
    # Without shared category alignment, future_df would independently map "B" -> 0 (colliding with past "A").
    task = _make_task_with_categorical_covariate(
        tmp_path,
        known_values_per_item=[
            ["A", "B", "C", "A", "B", "C"],
            ["A", "B", "C", "A", "B", "D"],
        ],
        past_dynamic_values_per_item=[
            ["x", "y", "z", "x", "unused1", "unused2"],
            ["y", "x", "z", "y", "unused1", "unused2"],
        ],
    )
    past_dataset, prediction_dataset = fev.convert_input_data(task.get_window(0), adapter="gluonts")

    # Shared alphabetical category order: A=0, B=1, C=2, D=3
    expected_known_past = np.array([[0.0, 1.0, 2.0, 0.0], [0.0, 1.0, 2.0, 0.0]], dtype=np.float32)
    expected_known_full = np.array([[0.0, 1.0, 2.0, 0.0, 1.0, 2.0], [0.0, 1.0, 2.0, 0.0, 1.0, 3.0]], dtype=np.float32)
    # Shared alphabetical category order for past_cat: x=0, y=1, z=2
    expected_past_only = np.array([[0.0, 1.0, 2.0, 0.0], [1.0, 0.0, 2.0, 1.0]], dtype=np.float32)

    for i, (past_entry, pred_entry) in enumerate(zip(past_dataset, prediction_dataset)):
        np.testing.assert_allclose(past_entry["feat_dynamic_real"][0], expected_known_past[i])
        np.testing.assert_allclose(pred_entry["feat_dynamic_real"][0], expected_known_full[i])
        np.testing.assert_allclose(past_entry["past_feat_dynamic_real"][0], expected_past_only[i])


@pytest.mark.parametrize("string_dtype", ["string", "string[pyarrow]"])
def test_when_gluonts_adapter_receives_string_dtype_columns_then_converts_to_codes_and_categories(string_dtype):
    past_df = pd.DataFrame(
        {
            "id": pd.Series(["A", "A", "B", "B"], dtype=string_dtype),
            "timestamp": pd.date_range("2024-01-01", periods=4, freq="D"),
            "target": [1.0, 2.0, 3.0, 4.0],
            "known_cat": pd.Series(["C", "A", "B", None], dtype=string_dtype),
            "past_cat": pd.Series(["p", "q", "p", "q"], dtype=string_dtype),
        }
    )
    future_df = pd.DataFrame(
        {
            "id": pd.Series(["A", "A", "B", "B"], dtype=string_dtype),
            "timestamp": pd.date_range("2024-01-05", periods=4, freq="D"),
            "known_cat": pd.Series(["B", "D", None, "A"], dtype=string_dtype),
        }
    )
    static_df = pd.DataFrame(
        {
            "id": pd.Series(["A", "B"], dtype=string_dtype),
            "store_type": pd.Series(["online", "retail"], dtype=string_dtype),
            "store_size": [10, 20],
        }
    ).set_index("id")

    converted_past = GluonTSAdapter._convert_dtypes(past_df, id_column="id", category_as_ordinal=True)
    converted_future = GluonTSAdapter._convert_dtypes(future_df, id_column="id", category_as_ordinal=True)
    converted_static = GluonTSAdapter._convert_dtypes(static_df, id_column="id", category_as_ordinal=False)

    assert pd.api.types.is_numeric_dtype(converted_past["known_cat"])
    assert pd.api.types.is_numeric_dtype(converted_past["past_cat"])
    assert pd.api.types.is_numeric_dtype(converted_future["known_cat"])
    assert isinstance(converted_static["store_type"].dtype, pd.CategoricalDtype)
    assert converted_static["store_size"].dtype == np.float32


def test_when_gluonts_adapter_converts_missing_categorical_values_then_codes_are_negative_one(tmp_path):
    task = _make_task_with_categorical_covariate(
        tmp_path,
        known_values_per_item=[["A", "B", None, "A", "B", None]],
    )
    past_dataset, prediction_dataset = fev.convert_input_data(task.get_window(0), adapter="gluonts")

    past_entry = next(iter(past_dataset))
    pred_entry = next(iter(prediction_dataset))
    # A=0, B=1, missing=-1 consistently in both past and future
    np.testing.assert_allclose(past_entry["feat_dynamic_real"][0], np.array([0.0, 1.0, -1.0, 0.0]))
    np.testing.assert_allclose(pred_entry["feat_dynamic_real"][0], np.array([0.0, 1.0, -1.0, 0.0, 1.0, -1.0]))


def test_when_gluonts_adapter_aligns_string_dtype_shared_column_then_preserves_full_category_set():
    pytest.importorskip("gluonts")
    # past has ["A", "B"], future has ["B", "C"]: "B" must keep code 1 and "C" must get code 2.
    past_df = pd.DataFrame(
        {
            "id": pd.Series(["A", "A"], dtype="string"),
            "timestamp": pd.date_range("2024-01-01", periods=2, freq="D"),
            "target": [1.0, 2.0],
            "event": pd.Series(["A", "B"], dtype="string"),
        }
    )
    future_df = pd.DataFrame(
        {
            "id": pd.Series(["A", "A"], dtype="string"),
            "timestamp": pd.date_range("2024-01-03", periods=2, freq="D"),
            "event": pd.Series(["B", "C"], dtype="string"),
        }
    )
    aligned_past, aligned_future = GluonTSAdapter._align_categorical_columns(past_df, future_df, id_column="id")
    converted_past = GluonTSAdapter._convert_dtypes(aligned_past, id_column="id", category_as_ordinal=True)
    converted_future = GluonTSAdapter._convert_dtypes(aligned_future, id_column="id", category_as_ordinal=True)

    assert converted_past["event"].tolist() == [0, 1]
    assert converted_future["event"].tolist() == [1, 2]
