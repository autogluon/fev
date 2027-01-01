import math
import reprlib
import warnings

import datasets
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from .constants import DEFAULT_NUM_PROC

# Records per worker process when validating a dataset in parallel.
MIN_RECORDS_PER_PROC = 2000

__all__ = [
    "maybe_cache_from_s3",
    "convert_long_df_to_hf_dataset",
    "convert_long_table_to_hf_dataset",
    "infer_column_types",
    "validate_time_series_dataset",
    "generate_univariate_targets_from_multivariate",
    "combine_univariate_predictions_to_multivariate",
    "past_future_split",
]


def _flatten_indices(dataset: datasets.Dataset) -> datasets.Dataset:
    """Materialize lazy indices (from `.select`, `.sort`, `.filter`, ...) so that `dataset.data.table` matches row order."""
    if dataset._indices is not None:
        dataset = dataset.flatten_indices()
    return dataset


def validate_time_series_dataset(
    dataset: datasets.Dataset,
    id_column: str = "id",
    timestamp_column: str = "timestamp",
    num_proc: int = DEFAULT_NUM_PROC,
    required_columns: list[str] | None = None,
    num_records_to_validate: int | None = None,
) -> None:
    """Ensure that `datasets.Dataset` object is a valid time series dataset.

    This methods validates the following assumptions:

    - `id_column` is present and has type `Value('string')`
    - all values in the `id_column` are unique
    - `timestamp_column` is present and has type `Sequence(Value('timestamp'))`
    - at least 1 dynamic column is present

    Following checks are performed for the first `num_records_to_validate` records in the dataset (or for all records
    if `num_records_to_validate=None`)

    - timestamps have a regular frequency that can be inferred with pandas.infer_freq
    - values in all dynamic columns have same length as timestamp_column

    Parameters
    ----------
    dataset
        Dataset that must be validated.
    id_column
        Name of the column containing the unique ID of each time series.
    timestamp_column
        Name of the column containing the timestamp of time series observations.
    """
    dataset = dataset.with_format("numpy")
    if required_columns is None:
        required_columns = []
    required_columns += [id_column, timestamp_column]
    missing_columns = set(required_columns).difference(set(dataset.column_names))
    if len(missing_columns) > 0:
        raise AssertionError(
            f"Following {len(missing_columns)} columns are missing from the dataset: {reprlib.repr(missing_columns)}. "
            f"Available columns: {dataset.column_names}"
        )

    id_feature = dataset.features[id_column]
    if not isinstance(id_feature, datasets.Value):
        raise AssertionError(f"id_column {id_column} must have type Value")
    timestamp_feature = dataset.features[timestamp_column]
    if not (
        isinstance(timestamp_feature, datasets.Sequence) and timestamp_feature.feature.dtype.startswith("timestamp")
    ):
        raise AssertionError(f"timestamp_column {timestamp_column} must have type Sequence(Value('timestamp'))")

    if len(set(dataset[id_column])) != len(dataset[id_column]):
        raise AssertionError(f"ID column {id_column} must contain unique values for each record")

    dynamic_columns, static_columns = infer_column_types(dataset, id_column, timestamp_column)

    if len(dynamic_columns) == 0:
        raise AssertionError("Dataset must contain at least a single dynamic column of type Sequence")

    if num_records_to_validate is not None:
        dataset = dataset.select(range(num_records_to_validate))

    # Starting a worker pool costs ~0.5s, more than validating a few thousand records in one process.
    dataset.map(
        _validate_frequency,
        num_proc=max(1, min(num_proc, math.ceil(len(dataset) / MIN_RECORDS_PER_PROC))),
        desc="Validating dataset format",
        batched=True,
        input_columns=[timestamp_column],
    )

    # Ensure that for each row all entries in columns of type Sequence have the same length
    dataset = _flatten_indices(dataset)
    table = dataset.data.table
    expected_lengths = pc.list_value_length(table[timestamp_column])
    for col in dynamic_columns:
        if not pc.list_value_length(table[col]) == expected_lengths:
            raise AssertionError(
                f"Lengths of entries in {col} does not match the lengths in {timestamp_column} for all records"
            )


def _validate_frequency(batch_of_timestamps: list) -> None:
    """Assert that the frequency can be inferred for each record."""
    for timestamps in batch_of_timestamps:
        if pd.infer_freq(timestamps) is None:
            raise AssertionError("pd.infer_freq failed to infer timestamp frequency.")


def infer_column_types(
    dataset: datasets.Dataset,
    id_column: str,
    timestamp_column: str,
) -> tuple[list[str], list[str]]:
    """Infer the types of columns in a time series dataset.

    Columns that have type `datasets.Sequence` are interpreted as dynamic features, and all remaining columns except
    `id_column` and `timestamp_column` are interpreted as static features.

    Parameters
    ----------
    dataset
        Time series dataset.
    id_column : str
        Name of the column with the unique identifier of each time series.
    timestamp_column : str
        Name of the column with the timestamps of the observations.

    Returns
    -------
    dynamic_columns : List[str]
        Names of columns that contain dynamic (time-varying) features.
    static_columns : List[str]
        Names of columns that contain static (time-independent) features.
    """
    dynamic_columns = []
    static_columns = []
    for col_name, col_type in dataset.features.items():
        if col_name not in [id_column, timestamp_column]:
            if isinstance(col_type, datasets.Sequence):
                dynamic_columns.append(col_name)
            else:
                static_columns.append(col_name)
    return dynamic_columns, static_columns


def convert_long_df_to_hf_dataset(
    df: pd.DataFrame,
    id_column: str = "id",
    timestamp_column: str = "timestamp",
    static_columns: list[str] | None = None,
) -> datasets.Dataset:
    """Convert a long-format pandas DataFrame to a Hugging Face datasets.Dataset object.

    Each unique value in `id_column` becomes a single row in the resulting dataset. Columns listed in
    `static_columns` (plus `id_column`) become static features (`Value` type), and all remaining columns
    become dynamic features (`Sequence` type) with one entry per timestamp.

    Parameters
    ----------
    df:
        Long-format DataFrame containing the data.
    id_column
        Name of the column containing the unique ID of each time series.
    timestamp_column
        Name of the column containing the timestamp of time series observations.
    static_columns
        Names of columns that contain static (time-independent) features.
    """
    id_values = df[id_column].astype(str)
    if len(id_values) == 0 and pd.api.types.is_object_dtype(id_values):
        id_values = id_values.astype("string")
    df = df.assign(
        **{
            id_column: id_values,
            timestamp_column: pd.to_datetime(df[timestamp_column]),
        }
    )
    table = pa.Table.from_pandas(df, preserve_index=False)
    return convert_long_table_to_hf_dataset(
        table,
        id_column=id_column,
        timestamp_column=timestamp_column,
        static_columns=static_columns,
    )


def convert_long_table_to_hf_dataset(
    table: pa.Table,
    id_column: str = "id",
    timestamp_column: str = "timestamp",
    static_columns: list[str] | None = None,
) -> datasets.Dataset:
    """Convert a long-format pyarrow Table to an fev-compatible `datasets.Dataset`.

    Each unique value in `id_column` becomes a single row. Columns listed in `static_columns`
    (plus `id_column`) become static features (`Value` type), and all remaining columns become
    dynamic features (`Sequence` type) with one entry per timestamp.

    Sorts the table by `(id_column, timestamp_column)`, then directly constructs `pa.ListArray` for
    dynamic columns and indexes the first row of each group for static columns -- avoiding an
    expensive Python-level groupby.

    Parameters
    ----------
    table
        Long-format pyarrow Table containing the data.
    id_column
        Name of the column containing the unique ID of each time series.
    timestamp_column
        Name of the column containing the timestamp of time series observations.
    static_columns
        Names of columns that contain static (time-independent) features.
    """
    if static_columns is None:
        static_columns = []
    static_columns = list(static_columns)

    table = table.sort_by([(id_column, "ascending"), (timestamp_column, "ascending")])

    id_arr = table[id_column].combine_chunks().to_numpy(zero_copy_only=False)
    n = len(id_arr)
    if n == 0:
        offsets_np = np.array([0], dtype=np.int32)
    else:
        change_points = np.where(id_arr[:-1] != id_arr[1:])[0] + 1
        offsets_np = np.concatenate([[0], change_points, [n]]).astype(np.int32)
    first_row_per_group = pa.array(offsets_np[:-1].astype(np.int64))
    offsets_arr = pa.array(offsets_np)

    static_set = {id_column, *static_columns}
    new_columns: dict[str, pa.Array] = {}
    for col in [id_column] + static_columns:
        new_columns[col] = pc.take(table[col], first_row_per_group)
    for col in table.column_names:
        if col in static_set:
            continue
        values = table[col].combine_chunks()
        new_columns[col] = pa.ListArray.from_arrays(offsets_arr, values)

    return datasets.Dataset(pa.table(new_columns))


def generate_fingerprint(dataset: datasets.Dataset, num_rows_to_check: int = 3) -> str | None:
    """Generate a fingerprint for the PyArrow Table backing the Dataset.

    Unlike `datasets.fingerprint.generate_fingerprint`, this method only considers the underlying PyArrow Table, and
    not other dataset attributes such as DatasetInfo or the last modified timestamp.

    The fingerprint depends on the first and last `num_rows_to_check` of the dataset, and the metadata such as
    `schema`, `nbytes` and `num_rows`.

    Parameters
    ----------
    dataset : datasets.Dataset
        Dataset for which to generate the fingerprint.
    num_rows_to_check : int, default 3
        Number of rows at the start and the end of the dataset to check when generating the fingerprint.
    """
    if not isinstance(dataset, datasets.Dataset):
        raise ValueError(f"Expected a datasets.Dataset object (got type {type(dataset)})")
    try:
        hasher = datasets.fingerprint.Hasher()
        # Compute hash of the first and last `num_rows` rows of the data
        hasher.update(dataset.with_format("arrow")[:num_rows_to_check])
        hasher.update(dataset.with_format("arrow")[-num_rows_to_check:])
        table = dataset._data
        # Update hash based on the dataset schema and size
        for attr in [table.schema, table.nbytes, table.num_rows]:
            hasher.update(attr)
        return hasher.hexdigest()
    except Exception as e:
        # In case the private API `Dataset._data` breaks at some point
        warnings.warn(f"generate_fingerprint failed with exception '{str(e)}'")
        return None


def generate_univariate_targets_from_multivariate(
    dataset: datasets.Dataset,
    id_column: str,
    new_target_column: str,
    generate_univariate_targets_from: list[str],
    num_proc: int = DEFAULT_NUM_PROC,
):
    """Convert each multivariate time series in the dataset into multiple univariate series.

    Creates separate univariate time series from specified columns by expanding each
    record into multiple records with modified IDs (format: "{id}_{column_name}").

    Parameters
    ----------
    dataset
        Input multivariate time series dataset.
    id_column
        Column containing unique time series identifiers.
    new_target_column
        Output column name for target values.
    generate_univariate_targets_from
        Columns to convert into separate univariate series.
    num_proc
        Number of processes for parallel processing.
    """
    dataset = _flatten_indices(dataset)
    table = dataset.data.table
    N = table.num_rows
    D = len(generate_univariate_targets_from)

    # Each original row becomes D rows (one per target column)
    row_indices = np.arange(N).repeat(D)

    # Build new ID column: "{original_id}_{target_col_name}"
    ids = table.column(id_column).to_pylist()
    new_ids = [f"{ids[i]}_{col}" for i in range(N) for col in generate_univariate_targets_from]

    # Copy non-target columns (repeated D times per row)
    new_columns = {id_column: pa.array(new_ids)}
    for col in table.column_names:
        if col != id_column and col not in generate_univariate_targets_from:
            new_columns[col] = table.column(col).take(row_indices)

    # Interleave target columns: for row i we want [target_0[i], target_1[i], ..., target_D[i]]
    # Stack as [D, N] then transpose+flatten to get [N*D] in interleaved order
    # Promote compatible target types (e.g. float32 and float64) before interleaving them.
    target_tables = [pa.table({new_target_column: table.column(col)}) for col in generate_univariate_targets_from]
    stacked = pa.concat_tables(target_tables, promote_options="permissive").column(new_target_column)
    interleave_idx = np.arange(D * N).reshape(D, N).T.ravel()
    new_columns[new_target_column] = stacked.take(interleave_idx)

    return datasets.Dataset(pa.table(new_columns))


def convert_forecast_df_to_predictions(
    forecast_df: "pd.DataFrame",
    horizon: int,
    quantile_levels: list[float],
    target_columns: list[str],
) -> datasets.DatasetDict:
    """Convert a flat univariate forecast DataFrame into fev's DatasetDict format.

    Parameters
    ----------
    forecast_df
        DataFrame with columns "predictions" and one column per quantile level (as str).
        Rows are ordered as returned by ``fev.convert_input_data(..., as_univariate=True)``:
        items cycle through target columns, each item has ``horizon`` consecutive rows.
        Total rows = ``num_items * len(target_columns) * horizon``.
    horizon
        Forecast horizon.
    quantile_levels
        Quantile levels corresponding to columns in ``forecast_df``.
    target_columns
        Target column names from the task.
    """
    columns = ["predictions"] + [str(q) for q in quantile_levels]
    num_targets = len(target_columns)
    total_series = len(forecast_df) // horizon

    prediction_dict = {}
    for i, col in enumerate(target_columns):
        col_data = {}
        for key in columns:
            arr = forecast_df[key].to_numpy().reshape(total_series, horizon)
            col_data[key] = arr[i::num_targets]
        prediction_dict[col] = datasets.Dataset.from_dict(col_data)
    return datasets.DatasetDict(prediction_dict)


def combine_univariate_predictions_to_multivariate(
    predictions: datasets.Dataset | list[dict] | datasets.DatasetDict | dict[str, list[dict]],
    target_columns: list[str],
) -> datasets.DatasetDict:
    """Combine univariate predictions back into multivariate format.

    Assumes predictions are ordered by cycling through target columns. For example: if `target_columns = ["X", "Y"]`,
    predictions should be ordered as `[item1_X, item1_Y, item2_X, item2_Y, ...]`.

    Parameters
    ----------
    predictions
        Univariate predictions for a single evaluation window.

        For the list of accepted types, see [`Task.clean_and_validate_predictions`][fev.Task.clean_and_validate_predictions].
    target_columns
        List of target columns in the original `Task` / `EvaluationWindow`.

    Returns
    -------
    datasets.DatasetDict
        Predictions for the evaluation window converted to multivariate format.
    """
    if isinstance(predictions, (dict, datasets.DatasetDict)):
        assert len(predictions) == 1, "Univariate predictions must contain a single key/value"
        predictions = next(iter(predictions.values()))
    if isinstance(predictions, list):
        try:
            predictions = datasets.Dataset.from_list(predictions)
        except Exception:
            raise ValueError(
                "`datasets.Dataset.from_list(predictions)` failed. Please convert predictions to `datasets.Dataset` format."
            )
    assert isinstance(predictions, datasets.Dataset), "predictions must be a datasets.Dataset object"
    assert len(predictions) % len(target_columns) == 0, (
        "Number of predictions must be divisible by the number of target columns"
    )
    predictions = _flatten_indices(predictions)
    table = predictions.data.table
    prediction_dict = {}
    for i, col in enumerate(target_columns):
        indices = list(range(i, len(predictions), len(target_columns)))
        prediction_dict[col] = datasets.Dataset(table.take(indices))
    return datasets.DatasetDict(prediction_dict)


def _compute_cutoff_indices(
    timestamps_col: pa.Array, cutoff: int | str, lengths: np.ndarray, offsets: np.ndarray
) -> np.ndarray:
    """Compute cutoff index for each time series (number of elements at or before cutoff).

    For string cutoffs (timestamps), counts elements where timestamp <= cutoff.
    For integer cutoffs, treats as array index (negative indices count from end).
    """
    if isinstance(cutoff, str):
        timestamps_flat = pc.list_flatten(timestamps_col)
        cutoff_scalar = pc.cast(pa.scalar(cutoff), timestamps_flat.type)
        mask = pc.less_equal(timestamps_flat, cutoff_scalar)
        cumsum = np.concatenate([[0], np.cumsum(mask.to_numpy(zero_copy_only=False))])
        return cumsum[offsets[1:]] - cumsum[offsets[:-1]]
    else:
        cutoff_indices = np.where(cutoff >= 0, cutoff, lengths + cutoff)
        return np.clip(cutoff_indices, 0, lengths)


def _filter_by_length(
    dataset: datasets.Dataset,
    cutoff_indices: np.ndarray,
    lengths: np.ndarray,
    min_context_length: int,
    horizon: int,
) -> tuple[datasets.Dataset, np.ndarray, np.ndarray]:
    """Filter dataset to keep only series with sufficient context and future observations.

    Returns filtered (dataset, cutoff_indices, lengths) tuple.
    """
    valid_mask = (cutoff_indices >= min_context_length) & ((lengths - cutoff_indices) >= horizon)

    if valid_mask.all():
        return dataset, cutoff_indices, lengths

    valid_indices = np.nonzero(valid_mask)[0]
    filtered_dataset = dataset.select(valid_indices).flatten_indices()
    return filtered_dataset, cutoff_indices[valid_mask], lengths[valid_mask]


def _build_sliced_dataset(
    dataset: datasets.Dataset,
    table: pa.Table,
    sequence_columns: list[str],
    offsets: np.ndarray,
    slice_start: np.ndarray,
    slice_end: np.ndarray,
) -> datasets.Dataset:
    """Build a new dataset with sequence columns sliced to [slice_start, slice_end) per row.

    Uses an event-based approach to efficiently build a boolean mask for the flattened
    sequences, then reconstructs list arrays with new offsets.
    """
    slice_lengths = slice_end - slice_start
    total_elements = offsets[-1]

    # Build boolean mask using +1/-1 events at slice boundaries
    events = np.zeros(total_elements + 1, dtype=np.int8)
    global_starts = offsets[:-1] + slice_start
    global_ends = offsets[:-1] + slice_end
    np.add.at(events, global_starts, 1)
    np.add.at(events, global_ends, -1)
    mask = pa.array(np.cumsum(events[:total_elements], dtype=np.int8).view(bool))

    # Compute new offsets for the sliced arrays
    new_offsets = pa.array(np.concatenate([[0], np.cumsum(slice_lengths)]))

    # Build new columns
    new_columns = {}
    for col_name in dataset.column_names:
        col = table[col_name].combine_chunks()
        if col_name in sequence_columns:
            filtered_values = pc.filter(pc.list_flatten(col), mask)
            if isinstance(filtered_values, pa.ChunkedArray):
                filtered_values = filtered_values.combine_chunks()
            new_columns[col_name] = pa.ListArray.from_arrays(new_offsets, filtered_values)
        else:
            new_columns[col_name] = col

    new_table = pa.table(new_columns)
    new_dataset = datasets.Dataset(new_table, fingerprint=datasets.fingerprint.generate_random_fingerprint())
    return new_dataset.with_format(dataset.format["type"])


def past_future_split(
    dataset: datasets.Dataset,
    timestamp_column: str,
    cutoff: int | str,
    horizon: int,
    min_context_length: int,
    max_context_length: int | None = None,
) -> tuple[datasets.Dataset, datasets.Dataset]:
    """Filter and slice time series sequences in a single efficient pass.

    Computes cutoff indices once and returns both past and future data, filtering
    out series that don't have sufficient data. This is more efficient than calling
    separate filtering and slicing methods.

    Parameters
    ----------
    dataset
        Time series dataset to process.
    timestamp_column
        Name of the column containing timestamps.
    cutoff
        Cutoff point as integer index or timestamp string. Negative indices count from end.
    horizon
        Number of observations to include in future data.
    min_context_length
        Minimum required observations before cutoff for filtering.
    max_context_length
        Maximum observations to include in past data. If None, includes all data before cutoff.

    Returns
    -------
    tuple[datasets.Dataset, datasets.Dataset]
        Tuple of (past_data, future_data) with sequence columns sliced appropriately.
    """
    dataset = _flatten_indices(dataset)
    table = dataset.data.table
    timestamps_col = table[timestamp_column].combine_chunks()
    sequence_columns = [col for col, feat in dataset.features.items() if isinstance(feat, datasets.Sequence)]
    lengths = pc.list_value_length(timestamps_col).to_numpy()
    offsets = np.concatenate([[0], np.cumsum(lengths)])

    # Compute cutoff indices
    cutoff_indices = _compute_cutoff_indices(timestamps_col, cutoff, lengths, offsets)

    # Filter series with insufficient context or future observations
    dataset, cutoff_indices, lengths = _filter_by_length(dataset, cutoff_indices, lengths, min_context_length, horizon)

    # Re-extract table and recompute offsets after filtering
    table = dataset.data.table
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    n = len(dataset)

    # Past data: [max(0, cutoff - max_context_length), cutoff)
    # After filtering: cutoff_indices >= min_context_length, so cutoff_indices is valid
    if max_context_length is not None:
        past_start = np.maximum(cutoff_indices - max_context_length, 0)
    else:
        past_start = np.zeros(n, dtype=np.int64)
    past_data = _build_sliced_dataset(dataset, table, sequence_columns, offsets, past_start, cutoff_indices)

    # Future data: [cutoff, cutoff + horizon)
    # After filtering: lengths - cutoff_indices >= horizon, so cutoff + horizon <= lengths
    future_end = cutoff_indices + horizon
    future_data = _build_sliced_dataset(dataset, table, sequence_columns, offsets, cutoff_indices, future_end)

    return past_data, future_data


def maybe_cache_from_s3(path: str, cache_dir: str | None = None) -> str:
    """If path is an S3 URI, download and cache locally; otherwise return it as-is.

    Single objects are cached as files; prefixes are downloaded recursively into a
    directory. The cache key encodes the full S3 path, so distinct URIs never collide.
    Returns the local path. Re-uses any existing cache entry without re-downloading
    (no integrity check — clear the cache entry if a prior download was truncated).
    """
    import os

    if not path.startswith("s3://"):
        return path

    import s3fs

    if cache_dir is None:
        cache_dir = os.path.expanduser("~/.cache/fev")

    cache_key = path.replace("s3://", "").replace("/", "_")
    local_path = os.path.join(cache_dir, cache_key)

    if os.path.exists(local_path):
        return local_path

    fs = s3fs.S3FileSystem()
    print(f"Downloading {path} to {local_path}")
    if fs.isfile(path):
        os.makedirs(cache_dir, exist_ok=True)
        fs.get(path, local_path)
    else:
        os.makedirs(local_path, exist_ok=True)
        fs.get(path, local_path, recursive=True)
    return local_path
