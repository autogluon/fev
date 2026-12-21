"""LLM forecasting on Amazon Bedrock: direct forecasts and revision of a base model's forecasts with text."""

import dataclasses
import hashlib
import importlib.util
import json
import logging
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal

import datasets
import numpy as np

import fev

if TYPE_CHECKING:
    import boto3

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = "You are a useful forecasting assistant."
_DEFAULT_MAX_CONCURRENT_REQUESTS = 10
_CHUNKED_MAX_CONCURRENT_REQUESTS = 3
_RETRYABLE_HTTP_STATUS_CODES = frozenset({429, 500, 502, 503, 504, 529})
_RETRYABLE_OPENAI_RESPONSE_STATUSES = frozenset({"cancelled"})
_RETRYABLE_OPENAI_ERROR_CODES = frozenset({"rate_limit_exceeded", "server_error"})
_RETRYABLE_BEDROCK_ERROR_CODES = frozenset(
    {
        "InternalServerException",
        "ModelNotReadyException",
        "ModelTimeoutException",
        "ServiceUnavailableException",
        "ThrottlingException",
        "TooManyRequestsException",
    }
)

QuantileForecast = dict[str, dict[str, np.ndarray]]


class LLMModel(fev.ForecastingModel):
    """An LLM on Amazon Bedrock as a zero-shot probabilistic forecaster for tasks with text.

    Each item is forecast on its own. The prompt holds the task's ``text_*`` static columns, the history of every
    target as (timestamp, value) pairs (the last ``max_context_length`` steps, ``value_precision`` significant
    digits) and, with ``include_covariates``, the past and known covariates. Task names and item ids are not shown.
    The LLM returns a JSON object with every quantile level (and the median) for every target and forecast
    timestamp; the median is the point forecast. Crossing quantiles are sorted. A malformed reply is re-prompted
    with the error up to ``max_format_attempts`` times, then the horizon is split in half and each half forecast
    on its own, recursively. Outputs of more than ``max_output_values_per_call`` values are split across requests
    up front.

    ``method``:

    - ``"direct"``: the LLM forecasts from the inputs alone.
    - ``"direct_revision"``: the prompt also holds the quantile forecast of ``base_model`` (``{"name": <folder in
      models/>, "kwargs": {...}}``), which the LLM revises. The base model forecasts the task without its
      ``text_*`` columns; its inference time is included.

    Clients: ``"bedrock-converse"`` (Bedrock Converse API) and ``"bedrock-mantle"`` (Bedrock Mantle: the
    OpenAI-compatible Responses API, or Anthropic Messages for ``anthropic.*`` model ids). Credentials come from
    boto3's default chain or from ``session``, a ``boto3.Session``. Items of a window are forecast with up to
    ``max_concurrent_requests`` requests in flight (default: 10, or 3 when replies are split).

    With ``responses_dir``, each item's LLM replies and final forecast are saved to
    ``<responses_dir>/<task>/window_<k>/<item>.json`` and loaded from there when they exist, so an interrupted run
    resumes and a finished one can be rescored without LLM calls.
    """

    model_name = "llm"

    def __init__(
        self,
        model_id: str,
        method: Literal["direct", "direct_revision"] = "direct",
        client_type: Literal["bedrock-converse", "bedrock-mantle"] = "bedrock-converse",
        region_name: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 4096,
        max_format_attempts: int = 3,
        max_output_values_per_call: int | None = 5184,
        max_context_length: int | None = None,
        request_retries: int = 5,
        request_timeout_s: float = 600.0,
        reasoning_effort: str | None = None,
        additional_model_request_fields: Mapping | None = None,
        value_precision: int = 6,
        text_columns: Sequence[str] | None = None,
        include_covariates: bool = True,
        include_names: bool = False,
        max_concurrent_requests: int | None = None,
        max_item_attempts: int = 3,
        base_model: Mapping[str, Any] | None = None,
        responses_dir: str | None = None,
        session: "boto3.Session | None" = None,
    ):
        super().__init__()
        if method not in ("direct", "direct_revision"):
            raise ValueError(f"unsupported method: {method!r}")
        if (method == "direct_revision") != (base_model is not None):
            raise ValueError("base_model is required by method='direct_revision' and only used by it")
        if value_precision < 1:
            raise ValueError("value_precision must be positive")
        if max_context_length is not None and max_context_length < 1:
            raise ValueError("max_context_length must be positive")
        if max_concurrent_requests is not None and max_concurrent_requests < 1:
            raise ValueError("max_concurrent_requests must be positive")
        if not isinstance(max_item_attempts, int) or max_item_attempts < 1:
            raise ValueError("max_item_attempts must be a positive integer")
        if client_type == "bedrock-converse":
            if reasoning_effort is not None:
                raise ValueError("reasoning_effort is not supported by client_type='bedrock-converse'")
            client = BedrockConverseClient(
                model_id,
                region_name=region_name,
                request_retries=request_retries,
                request_timeout_s=request_timeout_s,
                additional_model_request_fields=additional_model_request_fields,
                session=session,
            )
        elif client_type == "bedrock-mantle":
            client = BedrockMantleClient(
                model_id,
                region_name=region_name,
                request_retries=request_retries,
                request_timeout_s=request_timeout_s,
                reasoning_effort=reasoning_effort,
                additional_model_request_fields=additional_model_request_fields,
                session=session,
            )
        else:
            raise ValueError(f"unsupported client_type: {client_type!r}")
        self.forecaster = DirectQuantileForecaster(
            client,
            temperature=temperature,
            max_tokens=max_tokens,
            max_format_attempts=max_format_attempts,
            max_output_values_per_call=max_output_values_per_call,
            include_names=include_names,
        )
        self.method = method
        self.value_precision = value_precision
        self.max_context_length = max_context_length
        self.text_columns = list(text_columns) if text_columns is not None else None
        self.include_covariates = include_covariates
        self.max_concurrent_requests = max_concurrent_requests
        self.max_item_attempts = max_item_attempts
        self.base_model = dict(base_model) if base_model is not None else None
        self.responses_dir = Path(responses_dir) if responses_dir else None
        self._base = None

    def _fit_predict(self, task: fev.Task) -> list[datasets.DatasetDict]:
        windows = list(task.iter_windows())
        base_forecasts, base_time = [None] * len(windows), 0.0
        if self.method == "direct_revision":
            base_forecasts, base_time = self._base_forecasts(task)
        with self._record_inference_time():
            predictions = [
                self._predict_window(task, k, window, base)
                for k, (window, base) in enumerate(zip(windows, base_forecasts))
            ]
        self.inference_time += base_time
        return predictions

    def _base_forecasts(self, task: fev.Task) -> tuple[list[QuantileForecast], float]:
        """The base model's forecasts of the task without text, per window as target -> level -> (items, horizon)."""
        if self._base is None:
            name = self.base_model["name"]
            path = Path(__file__).resolve().parent.parent / name / "model.py"
            spec = importlib.util.spec_from_file_location(f"models.{name}", path)
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
            self._base = fev.ForecastingModel.get_model_cls(name)(**dict(self.base_model.get("kwargs") or {}))
        no_text = [c for c in task.static_columns if not c.startswith("text_")]
        predictions = self._base.fit_predict(dataclasses.replace(task, static_columns=no_text))
        levels = [str(q) for q in sorted(set(float(q) for q in task.quantile_levels) | {0.5})]
        forecasts = []
        for window_predictions in predictions:
            window_predictions = task.clean_and_validate_predictions(window_predictions)
            window_forecast = {}
            for target in task.target_columns:
                columns = window_predictions[target]
                matrix = np.stack(
                    [
                        np.asarray(columns["predictions" if key == "0.5" and key not in columns.column_names else key])
                        for key in levels
                    ],
                    axis=1,
                ).astype(np.float64)  # (items, levels, horizon)
                matrix = np.stack([_repair_quantiles(m, [float(q) for q in levels]) for m in matrix])
                window_forecast[target] = {key: matrix[:, i, :] for i, key in enumerate(levels)}
            forecasts.append(window_forecast)
        return forecasts, self._base.inference_time + self._base.training_time

    def _predict_window(
        self, task: fev.Task, window_index: int, window: fev.EvaluationWindow, base: QuantileForecast | None
    ) -> datasets.DatasetDict:
        past_data, future_data = window.get_input_data()
        text_columns = _resolve_text_columns(task, self.text_columns)
        items = []
        for row, (past_row, future_row) in enumerate(zip(past_data, future_data, strict=True)):
            if str(past_row[window.id_column]) != str(future_row[window.id_column]):
                raise ValueError("past and future item order does not match")
            future_timestamps = [_format_timestamp(t) for t in future_row[window.timestamp_column]]
            if len(future_timestamps) != window.horizon:
                raise ValueError(f"future timestamps have length {len(future_timestamps)}, expected {window.horizon}")
            past_ts = past_row[window.timestamp_column]
            histories = {
                target: _history_pairs(past_ts, past_row[target], self.max_context_length)
                for target in window.target_columns
            }
            past_covariates, known_covariates = {}, {}
            if self.include_covariates:
                for column in task.past_dynamic_columns or []:
                    past_covariates[column] = _covariate_pairs(past_ts, past_row[column], self.max_context_length)
                for column in task.known_dynamic_columns or []:
                    known_covariates[column] = _covariate_pairs(
                        past_ts, past_row[column], self.max_context_length
                    ) + _covariate_pairs(future_row[window.timestamp_column], future_row[column])
                past_covariates = {k: v for k, v in past_covariates.items() if v}
                known_covariates = {k: v for k, v in known_covariates.items() if v}
            items.append(
                ForecastInput(
                    task_name=task.task_name,
                    item_id=str(past_row[window.id_column]),
                    histories=histories,
                    future_timestamps=future_timestamps,
                    text_sections=_extract_text_sections(past_row, text_columns),
                    past_covariates=past_covariates,
                    known_covariates=known_covariates,
                    base_forecast=(
                        {t: {q: v[row] for q, v in quantiles.items()} for t, quantiles in base.items()}
                        if base is not None
                        else {}
                    ),
                )
            )

        item_dir = None
        if self.responses_dir is not None:
            item_dir = self.responses_dir / _safe_name(task.task_name) / f"window_{window_index}"
            item_dir.mkdir(parents=True, exist_ok=True)

        def forecast_item(forecast_input: "ForecastInput") -> QuantileForecast:
            path = item_dir / f"{_safe_name(forecast_input.item_id)}.json" if item_dir is not None else None
            if path is not None and path.exists():
                saved = json.loads(path.read_text())
                return {
                    t: {q: np.asarray(v, dtype=np.float64) for q, v in qs.items()}
                    for t, qs in saved["forecast"].items()
                }
            replies = []
            forecast = self.forecaster.forecast(
                forecast_input=forecast_input,
                quantile_levels=task.quantile_levels,
                value_precision=self.value_precision,
                replies=replies,
            )
            if path is not None:
                record = {
                    "item_id": forecast_input.item_id,
                    "replies": replies,
                    "forecast": {t: {q: v.tolist() for q, v in qs.items()} for t, qs in forecast.items()},
                }
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(record))
                tmp.replace(path)
            return forecast

        forecasts = _map_items(
            items,
            forecast_item,
            max_concurrent_requests=self.max_concurrent_requests
            or _default_concurrency(items, task.quantile_levels, self.forecaster.max_output_values_per_call),
            max_item_attempts=self.max_item_attempts,
        )
        rows_by_target = {target: [] for target in window.target_columns}
        for forecast in forecasts:
            for target in window.target_columns:
                quantiles = forecast[target]
                record = {"predictions": quantiles["0.5"].tolist()}
                record.update({str(q): quantiles[str(q)].tolist() for q in task.quantile_levels})
                rows_by_target[target].append(record)
        return datasets.DatasetDict(
            {
                target: datasets.Dataset.from_list(rows, features=task.predictions_schema)
                for target, rows in rows_by_target.items()
            }
        )


# Inputs and prompts


@dataclasses.dataclass(frozen=True)
class ForecastInput:
    """What the LLM sees for one item and forecast window."""

    task_name: str
    item_id: str
    histories: dict[str, Sequence[tuple[str, float]]]
    future_timestamps: Sequence[str]
    text_sections: dict[str, str]
    #: Covariate name -> (timestamp, value) pairs over the history; a value is a number or a category.
    past_covariates: dict[str, Sequence[tuple[str, float | str]]] = dataclasses.field(default_factory=dict)
    #: Covariate name -> (timestamp, value) pairs over the history and the forecast horizon.
    known_covariates: dict[str, Sequence[tuple[str, float | str]]] = dataclasses.field(default_factory=dict)
    #: Base model quantiles to revise over the forecast horizon.
    base_forecast: dict[str, dict[str, Sequence[float]]] = dataclasses.field(default_factory=dict)


class _MalformedForecastError(RuntimeError):
    pass


class DirectQuantileForecaster:
    """Prompt an LLM for the quantiles of every target and forecast timestamp."""

    def __init__(
        self,
        client: "BedrockConverseClient | BedrockMantleClient",
        *,
        temperature: float | None = None,
        max_tokens: int = 4096,
        max_format_attempts: int = 3,
        max_output_values_per_call: int | None = None,
        include_names: bool = False,
    ):
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if max_format_attempts < 1:
            raise ValueError("max_format_attempts must be at least 1")
        if max_output_values_per_call is not None and max_output_values_per_call < 1:
            raise ValueError("max_output_values_per_call must be positive")
        self.client = client
        self.temperature = None if temperature is None else float(temperature)
        self.max_tokens = int(max_tokens)
        self.max_format_attempts = int(max_format_attempts)
        self.max_output_values_per_call = max_output_values_per_call
        # The task name and item id are bookkeeping keys and can encode the answer (e.g. a scenario's direction).
        self.include_names = include_names

    def forecast(
        self,
        *,
        forecast_input: ForecastInput,
        quantile_levels: Sequence[float],
        value_precision: int = 6,
        replies: list | None = None,
    ) -> QuantileForecast:
        """Validated quantile arrays for every target; each LLM reply is appended to ``replies``."""
        if not forecast_input.histories:
            raise ValueError("histories must contain at least one target")
        levels = sorted(set(float(q) for q in quantile_levels) | {0.5})
        values_per_timestamp = len(forecast_input.histories) * len(levels)
        chunk_size = len(forecast_input.future_timestamps)
        if self.max_output_values_per_call is not None:
            chunk_size = max(1, self.max_output_values_per_call // values_per_timestamp)
        chunks = [
            self._forecast_chunk_with_fallback(
                _slice_forecast_input(forecast_input, start, start + chunk_size), levels, value_precision, replies
            )
            for start in range(0, len(forecast_input.future_timestamps), chunk_size)
        ]
        return _concat_chunks(chunks, forecast_input.histories, levels)

    def _forecast_chunk_with_fallback(
        self, forecast_input: ForecastInput, levels: Sequence[float], value_precision: int, replies: list | None
    ) -> QuantileForecast:
        try:
            return self._forecast_chunk(forecast_input, levels, value_precision, replies)
        except _MalformedForecastError:
            horizon = len(forecast_input.future_timestamps)
            if horizon == 1:
                raise
            midpoint = horizon // 2
            logger.warning(
                "Splitting malformed forecast chunk with %d timestamps into chunks of %d and %d",
                horizon,
                midpoint,
                horizon - midpoint,
            )
            chunks = [
                self._forecast_chunk_with_fallback(
                    _slice_forecast_input(forecast_input, start, stop), levels, value_precision, replies
                )
                for start, stop in [(0, midpoint), (midpoint, horizon)]
            ]
            return _concat_chunks(chunks, forecast_input.histories, levels)

    def _forecast_chunk(
        self, forecast_input: ForecastInput, levels: Sequence[float], value_precision: int, replies: list | None
    ) -> QuantileForecast:
        prompt = build_direct_quantile_prompt(
            forecast_input=forecast_input,
            quantile_levels=levels,
            value_precision=value_precision,
            include_names=self.include_names,
        )
        last_error = None
        saw_malformed_response = False
        request_prompt = prompt
        for attempt in range(1, self.max_format_attempts + 1):
            reply = {"timestamps": [forecast_input.future_timestamps[0], forecast_input.future_timestamps[-1]]}
            try:
                response = self.client.generate(
                    system_prompt=_SYSTEM_PROMPT,
                    user_prompt=request_prompt,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                )
            except ValueError as error:
                last_error = error
            else:
                reply["response"] = response
                try:
                    parsed = parse_direct_quantile_response(
                        response,
                        target_names=list(forecast_input.histories),
                        quantile_levels=levels,
                        horizon=len(forecast_input.future_timestamps),
                    )
                except ValueError as error:
                    last_error = error
                    saw_malformed_response = True
                else:
                    if replies is not None:
                        replies.append(reply)
                    return parsed
            reply["error"] = str(last_error)
            if replies is not None:
                replies.append(reply)
            logger.warning(
                "Rejected malformed LLM forecast on attempt %d/%d: %s", attempt, self.max_format_attempts, last_error
            )
            request_prompt = (
                f"{prompt}\n\n"
                f"Correction: the previous response was rejected because {last_error}. "
                "Return the complete forecast again as only the requested JSON object, "
                "with no markdown fences or commentary."
            )
        error_type = _MalformedForecastError if saw_malformed_response else RuntimeError
        raise error_type(
            f"LLM did not return a valid forecast after {self.max_format_attempts} attempts: {last_error}"
        )


def build_direct_quantile_prompt(
    *,
    forecast_input: ForecastInput,
    quantile_levels: Sequence[float],
    value_precision: int = 6,
    include_names: bool = False,
) -> str:
    """The forecasting prompt; with a base forecast, the revision prompt."""
    if forecast_input.base_forecast:
        instruction = (
            "Revise the numeric model forecast using the histories, any covariates and the text context.\n"
            "Keep it unchanged where the other inputs give no evidence for an adjustment."
        )
        base_forecast_text = (
            "\n\n<numeric_forecast>\n"
            + _render_forecast_json(forecast_input.base_forecast, value_precision=value_precision)
            + "\n</numeric_forecast>"
        )
    else:
        instruction = (
            "Jointly forecast all target time series using their histories, any covariates and the text context.\n"
            "Use relationships between the series when they are predictive."
        )
        base_forecast_text = ""
    context, histories_text, covariates, future_text = _render_forecast_problem(
        forecast_input, value_precision=value_precision
    )
    names_text = f"\nTask: {forecast_input.task_name}\nItem: {forecast_input.item_id}\n" if include_names else ""
    covariates_text = (
        (
            "\n<covariates>\n"
            "Inputs to use, not to forecast. A past covariate is observed only over the history; a "
            "known covariate also has values over the forecast horizon.\n"
            f"{covariates}\n</covariates>\n"
        )
        if covariates
        else ""
    )
    quantile_keys = [str(float(q)) for q in quantile_levels]
    schema = json.dumps(
        {
            "forecasts": {
                target_name: {key: [0.0] * len(forecast_input.future_timestamps) for key in quantile_keys}
                for target_name in forecast_input.histories
            }
        },
        indent=2,
    )

    return f"""{instruction}
{names_text}
<context>
{context}
</context>

<histories>
{histories_text}
</histories>
{covariates_text}
Forecast timestamps, in output order:
{future_text}{base_forecast_text}

Return conditional quantiles {quantile_keys} for every target and forecast timestamp.
For each target and timestamp, values must be nondecreasing as the quantile increases.
Replace the example numbers and return only valid JSON with exactly this shape:
{schema}
"""


def _render_forecast_problem(forecast_input: ForecastInput, *, value_precision: int) -> tuple[str, str, str, str]:
    """Text context, histories, covariates and future timestamps."""
    context = "\n\n".join(f"[{name.upper()}]\n{text}" for name, text in forecast_input.text_sections.items())
    if not context:
        context = "(No text context was provided.)"
    histories = "\n\n".join(
        f"<target name={json.dumps(target)}>\n"
        + "\n".join(f"({timestamp}, {value:.{value_precision}g})" for timestamp, value in history)
        + "\n</target>"
        for target, history in forecast_input.histories.items()
    )
    covariates = "\n\n".join(
        f"<covariate name={json.dumps(name)} kind={json.dumps(kind)}>\n"
        + "\n".join(
            f"({timestamp}, {value:.{value_precision}g})" if isinstance(value, float) else f"({timestamp}, {value})"
            for timestamp, value in pairs
        )
        + "\n</covariate>"
        for kind, values in (("past", forecast_input.past_covariates), ("known", forecast_input.known_covariates))
        for name, pairs in values.items()
    )
    future = "\n".join(f"- {timestamp}" for timestamp in forecast_input.future_timestamps)
    return context, histories, covariates, future


def _render_forecast_json(forecast: Mapping[str, Mapping[str, Sequence[float]]], *, value_precision: int) -> str:
    rounded = {
        target: {
            quantile: [float(f"{value:.{value_precision}g}") for value in values]
            for quantile, values in quantiles.items()
        }
        for target, quantiles in forecast.items()
    }
    return json.dumps(rounded, indent=2)


def _slice_forecast_input(forecast_input: ForecastInput, start: int, stop: int) -> ForecastInput:
    return dataclasses.replace(
        forecast_input,
        future_timestamps=forecast_input.future_timestamps[start:stop],
        base_forecast={
            target: {quantile: values[start:stop] for quantile, values in quantiles.items()}
            for target, quantiles in forecast_input.base_forecast.items()
        },
    )


def _concat_chunks(
    chunks: list[QuantileForecast], targets: Sequence[str], levels: Sequence[float]
) -> QuantileForecast:
    return {
        target: {str(level): np.concatenate([chunk[target][str(level)] for chunk in chunks]) for level in levels}
        for target in targets
    }


def _parse_json_object(response: str, *, required_key: str) -> dict:
    """Parse a JSON object, allowing surrounding response text."""
    text = response.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as original_error:
        decoder = json.JSONDecoder()
        for index, char in enumerate(text):
            if char != "{":
                continue
            try:
                payload, _ = decoder.raw_decode(text[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict) and required_key in payload:
                return payload
        raise ValueError(f"response is not valid JSON: {original_error.msg}") from original_error


def parse_direct_quantile_response(
    response: str, *, target_names: Sequence[str], quantile_levels: Sequence[float], horizon: int
) -> QuantileForecast:
    """Parse and validate a reply; crossing quantiles are sorted."""
    payload = _parse_json_object(response, required_key="forecasts")
    if not isinstance(payload, dict) or set(payload) != {"forecasts"}:
        raise ValueError("response must contain only a 'forecasts' object")
    raw_forecasts = payload["forecasts"]
    if not isinstance(raw_forecasts, dict):
        raise ValueError("'forecasts' must be an object")

    expected_targets = list(target_names)
    if not expected_targets:
        raise ValueError("target_names must contain at least one target")
    if len(set(expected_targets)) != len(expected_targets):
        raise ValueError("target_names must be unique")
    if set(raw_forecasts) != set(expected_targets):
        raise ValueError(f"target keys must be exactly {expected_targets}, got {sorted(raw_forecasts)}")

    levels = sorted(float(q) for q in quantile_levels)
    expected_keys = [str(level) for level in levels]
    parsed = {}
    for target_name in expected_targets:
        raw_quantiles = raw_forecasts[target_name]
        if not isinstance(raw_quantiles, dict):
            raise ValueError(f"forecast for target {target_name!r} must be an object")
        if set(raw_quantiles) != set(expected_keys):
            raise ValueError(
                f"quantile keys for target {target_name!r} must be exactly {expected_keys}, "
                f"got {sorted(raw_quantiles)}"
            )
        target_quantiles = {}
        for key in expected_keys:
            values = raw_quantiles[key]
            if not isinstance(values, list) or len(values) != horizon:
                length = len(values) if isinstance(values, list) else type(values).__name__
                raise ValueError(
                    f"quantile {key} for target {target_name!r} must contain {horizon} values, got {length}"
                )
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
                raise ValueError(f"quantile {key} for target {target_name!r} contains a non-numeric value")
            array = np.asarray(values, dtype=np.float64)
            if not np.all(np.isfinite(array)):
                raise ValueError(f"quantile {key} for target {target_name!r} contains NaN or infinity")
            target_quantiles[key] = array

        matrix = np.stack([target_quantiles[key] for key in expected_keys])
        differences = np.diff(matrix, axis=0)
        crossings = differences < 0
        if np.any(crossings):
            logger.warning(
                "Sorted %d crossing quantile pair(s) for target %r; maximum violation: %.6g",
                np.count_nonzero(crossings),
                target_name,
                np.max(-differences[crossings]),
            )
            matrix = np.sort(matrix, axis=0)
            target_quantiles = {key: matrix[index] for index, key in enumerate(expected_keys)}
        parsed[target_name] = target_quantiles
    return parsed


# Data helpers


def _resolve_text_columns(task: fev.Task, configured: Sequence[str] | None) -> list[str]:
    declared = list(task.static_columns or [])
    if configured is None:
        return [column for column in declared if column.startswith("text_")]
    undeclared = sorted(set(configured) - set(declared))
    if undeclared:
        raise ValueError(f"text columns must be declared in task.static_columns: {undeclared}")
    return list(configured)


def _extract_text_sections(row: dict[str, Any], columns: Sequence[str]) -> dict[str, str]:
    sections = {}
    for column in columns:
        value = row.get(column)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            sections[column.removeprefix("text_").replace("_", " ")] = text
    return sections


def _history_pairs(
    timestamps: Sequence[Any], values: Sequence[float], max_length: int | None = None
) -> list[tuple[str, float]]:
    if len(timestamps) != len(values):
        raise ValueError("history timestamps and values have different lengths")
    if max_length is not None:
        timestamps, values = timestamps[-max_length:], values[-max_length:]
    history = [
        (_format_timestamp(timestamp), float(value))
        for timestamp, value in zip(timestamps, values, strict=True)
        if math.isfinite(float(value))
    ]
    if not history:
        raise ValueError("history contains no finite target values")
    return history


def _covariate_pairs(
    timestamps: Sequence[Any], values: Sequence[Any], max_length: int | None = None
) -> list[tuple[str, float | str]]:
    if max_length is not None:
        timestamps, values = timestamps[-max_length:], values[-max_length:]
    pairs = []
    for timestamp, value in zip(timestamps, values, strict=True):
        if value is None:
            continue
        if not isinstance(value, str):
            value = float(value)
            if not math.isfinite(value):
                continue
        pairs.append((_format_timestamp(timestamp), value))
    return pairs


def _format_timestamp(value: Any) -> str:
    if isinstance(value, np.datetime64):
        return np.datetime_as_string(value, unit="s").replace("T", " ")
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat(sep=" ", timespec="seconds")
        except TypeError:
            return value.isoformat()
    return str(value)


def _repair_quantiles(matrix: np.ndarray, levels: Sequence[float]) -> np.ndarray:
    """A base forecast (levels, horizon) with non-finite values interpolated and quantiles sorted."""
    matrix = np.asarray(matrix, dtype=np.float64).copy()
    if not np.isfinite(matrix).any():
        raise ValueError("base forecast contains no finite values")
    steps = np.arange(matrix.shape[1])
    for q in range(matrix.shape[0]):
        finite = np.isfinite(matrix[q])
        if finite.any():
            matrix[q] = np.interp(steps, steps[finite], matrix[q, finite])
    for step in range(matrix.shape[1]):
        finite = np.isfinite(matrix[:, step])
        if finite.any():
            matrix[:, step] = np.interp(levels, np.asarray(levels)[finite], matrix[finite, step])
    return np.sort(matrix, axis=0)


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def _default_concurrency(
    items: Sequence[ForecastInput], quantile_levels: Sequence[float], max_output_values_per_call: int | None
) -> int:
    if max_output_values_per_call is None:
        return _DEFAULT_MAX_CONCURRENT_REQUESTS
    num_quantiles = len(set(float(level) for level in quantile_levels) | {0.5})
    chunked = any(
        len(item.histories) * num_quantiles * len(item.future_timestamps) > max_output_values_per_call
        for item in items
    )
    # Split replies put a heavier output-token load on shared quotas.
    return _CHUNKED_MAX_CONCURRENT_REQUESTS if chunked else _DEFAULT_MAX_CONCURRENT_REQUESTS


def _map_items(
    items: Sequence[ForecastInput],
    forecast: Callable[[ForecastInput], QuantileForecast],
    *,
    max_concurrent_requests: int,
    max_item_attempts: int,
) -> list[QuantileForecast]:
    """Forecast items concurrently, in input order; an item failing on a transient error is retried."""

    def forecast_with_retries(item: ForecastInput) -> QuantileForecast:
        for attempt in range(max_item_attempts):
            try:
                return forecast(item)
            except RetryableLLMError as error:
                if attempt + 1 == max_item_attempts:
                    raise
                delay = min(2**attempt, 30)
                logger.warning(
                    "Retrying forecast item %s after transient error (attempt %d/%d, waiting %ds): %s",
                    item.item_id,
                    attempt + 1,
                    max_item_attempts,
                    delay,
                    error,
                )
                time.sleep(delay)
        raise AssertionError("unreachable")

    if max_concurrent_requests == 1 or len(items) < 2:
        return [forecast_with_retries(item) for item in items]
    executor = ThreadPoolExecutor(max_workers=min(max_concurrent_requests, len(items)))
    futures = [executor.submit(forecast_with_retries, item) for item in items]
    done, _ = wait(futures, return_when=FIRST_EXCEPTION)
    failed = next((future for future in done if future.exception() is not None), None)
    if failed is not None:
        for future in futures:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        failed.result()
    executor.shutdown(wait=True)
    return [future.result() for future in futures]


# Clients


class RetryableLLMError(RuntimeError):
    """A transient request failure after the client's own retries."""


class IncompleteLLMResponseError(ValueError):
    """The provider returned a response without usable text."""


class BedrockConverseClient:
    """Amazon Bedrock Converse API."""

    def __init__(
        self,
        model_id: str,
        *,
        region_name: str | None = None,
        request_retries: int = 5,
        request_timeout_s: float = 600.0,
        additional_model_request_fields: Mapping | None = None,
        session: "boto3.Session | None" = None,
    ):
        if not model_id:
            raise ValueError("model_id must be non-empty")
        if request_retries < 1:
            raise ValueError("request_retries must be at least 1")
        if request_timeout_s <= 0:
            raise ValueError("request_timeout_s must be positive")
        self.model_id = model_id
        self.region_name = region_name
        self.request_retries = request_retries
        self.request_timeout_s = request_timeout_s
        self.additional_model_request_fields = (
            dict(additional_model_request_fields) if additional_model_request_fields is not None else None
        )
        self.session = session
        self._client = None
        self._client_lock = Lock()

    def _get_client(self):
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    import boto3
                    from botocore.config import Config

                    self._client = (self.session or boto3).client(
                        "bedrock-runtime",
                        region_name=self.region_name,
                        config=Config(
                            read_timeout=self.request_timeout_s,
                            retries={"total_max_attempts": self.request_retries, "mode": "standard"},
                        ),
                    )
        return self._client

    def generate(self, *, system_prompt: str, user_prompt: str, max_tokens: int, temperature: float | None) -> str:
        inference_config = {"maxTokens": max_tokens}
        if temperature is not None:
            inference_config["temperature"] = temperature
        request = dict(
            modelId=self.model_id,
            system=[{"text": system_prompt}],
            messages=[{"role": "user", "content": [{"text": user_prompt}]}],
            inferenceConfig=inference_config,
        )
        if self.additional_model_request_fields is not None:
            request["additionalModelRequestFields"] = self.additional_model_request_fields
        try:
            response = self._get_client().converse(**request)
        except Exception as error:
            if _is_retryable_bedrock_error(error):
                raise RetryableLLMError("Bedrock Converse request failed after retries") from error
            raise
        blocks = response["output"]["message"]["content"]
        text = "\n".join(block["text"] for block in blocks if "text" in block)
        if not text:
            block_types = sorted({next(iter(block), "empty") for block in blocks})
            raise IncompleteLLMResponseError(
                "Bedrock response did not contain a text block "
                f"(stopReason={response.get('stopReason')!r}, blockTypes={block_types})"
            )
        return text


class BedrockMantleClient:
    """Amazon Bedrock Mantle: the Anthropic Messages API for ``anthropic.*`` model ids, else the OpenAI-compatible
    Responses API. Requests are signed directly, so hop-by-hop headers never enter the SigV4 signature."""

    def __init__(
        self,
        model_id: str,
        *,
        region_name: str | None = None,
        request_retries: int = 5,
        request_timeout_s: float = 600.0,
        reasoning_effort: str | None = None,
        additional_model_request_fields: Mapping | None = None,
        session: "boto3.Session | None" = None,
    ):
        if not model_id:
            raise ValueError("model_id must be non-empty")
        if request_retries < 1:
            raise ValueError("request_retries must be at least 1")
        if request_timeout_s <= 0:
            raise ValueError("request_timeout_s must be positive")
        self.api_format = "anthropic-messages" if model_id.startswith("anthropic.") else "openai-responses"
        if reasoning_effort is not None and self.api_format != "openai-responses":
            raise ValueError("reasoning_effort is only supported by the OpenAI Responses API")
        self.model_id = model_id
        self.region_name = region_name
        self.request_retries = request_retries
        self.request_timeout_s = request_timeout_s
        self.reasoning_effort = reasoning_effort
        self.additional_model_request_fields = (
            dict(additional_model_request_fields) if additional_model_request_fields is not None else None
        )
        self._boto_session = session
        self._session = None
        self._lock = Lock()

    def _get_sessions(self):
        if self._session is None:
            with self._lock:
                if self._session is None:
                    import boto3
                    import requests

                    if self._boto_session is None:
                        self._boto_session = boto3.Session(region_name=self.region_name)
                    self._session = requests.Session()
        return self._session, self._boto_session

    def _signed_headers(self, *, url: str, body: bytes, region: str, additional_headers: Mapping[str, str] | None):
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        credentials = self._get_sessions()[1].get_credentials()
        if credentials is None:
            raise ValueError("AWS credentials are unavailable for Bedrock Mantle")
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "X-Amz-Content-SHA256": hashlib.sha256(body).hexdigest(),
            **(additional_headers or {}),
        }
        request = AWSRequest(method="POST", url=url, data=body, headers=headers)
        SigV4Auth(credentials.get_frozen_credentials(), "bedrock-mantle", region).add_auth(request)
        return dict(request.headers.items())

    def generate(self, *, system_prompt: str, user_prompt: str, max_tokens: int, temperature: float | None) -> str:
        from requests.exceptions import ConnectionError as RequestsConnectionError
        from requests.exceptions import Timeout

        session, boto_session = self._get_sessions()
        region = self.region_name or boto_session.region_name
        if not region:
            raise ValueError("region_name must be set or available from the AWS configuration")
        if self.api_format == "anthropic-messages":
            url = f"https://bedrock-mantle.{region}.api.aws/anthropic/v1/messages"
            payload = {
                "model": self.model_id,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
                "max_tokens": max_tokens,
            }
            additional_headers = {"anthropic-version": "2023-06-01"}
        else:
            url = f"https://bedrock-mantle.{region}.api.aws/openai/v1/responses"
            payload = {
                "model": self.model_id,
                "instructions": system_prompt,
                "input": user_prompt,
                "max_output_tokens": max_tokens,
                "store": False,
            }
            if self.reasoning_effort is not None:
                payload["reasoning"] = {"effort": self.reasoning_effort}
            additional_headers = None
        if temperature is not None:
            payload["temperature"] = temperature
        if self.additional_model_request_fields is not None:
            conflicts = sorted(set(payload) & set(self.additional_model_request_fields))
            if conflicts:
                raise ValueError(f"additional_model_request_fields cannot override request fields: {conflicts}")
            payload.update(self.additional_model_request_fields)

        body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
        response = None
        for attempt in range(self.request_retries):
            try:
                response = session.post(
                    url,
                    data=body,
                    headers=self._signed_headers(
                        url=url, body=body, region=region, additional_headers=additional_headers
                    ),
                    timeout=self.request_timeout_s,
                )
            except (RequestsConnectionError, Timeout) as error:
                if attempt + 1 == self.request_retries:
                    raise RetryableLLMError("Bedrock Mantle request failed after retries") from error
                _sleep_before_retry(attempt)
                continue
            if response.status_code in _RETRYABLE_HTTP_STATUS_CODES:
                if attempt + 1 < self.request_retries:
                    _sleep_before_retry(attempt, response=response)
                    continue
                break
            if response.status_code >= 400:
                break

            result = response.json()
            if self.api_format == "anthropic-messages":
                blocks = result.get("content", [])
                text = "\n".join(b["text"] for b in blocks if b.get("type") == "text" and b.get("text"))
            else:
                blocks = [
                    content
                    for output in result.get("output", [])
                    if output.get("type") == "message"
                    for content in output.get("content", [])
                ]
                text = "\n".join(c["text"] for c in blocks if c.get("type") == "output_text" and c.get("text"))
            if text:
                return text

            block_types = sorted({block.get("type", "unknown") for block in blocks})
            stop_reason = result.get("stop_reason") or result.get("status")
            error = result.get("error")
            error_code = error.get("code") if isinstance(error, Mapping) else None
            if self.api_format == "openai-responses" and (
                stop_reason in _RETRYABLE_OPENAI_RESPONSE_STATUSES
                or (stop_reason == "failed" and error_code in _RETRYABLE_OPENAI_ERROR_CODES)
            ):
                if attempt + 1 < self.request_retries:
                    _sleep_before_retry(attempt, response=response)
                    continue
                raise RetryableLLMError(
                    f"Bedrock Mantle response remained {stop_reason!r} after {self.request_retries} attempts"
                )
            raise IncompleteLLMResponseError(
                "Bedrock response did not contain output text "
                f"(stopReason={stop_reason!r}, errorCode={error_code!r}, blockTypes={block_types})"
            )

        assert response is not None
        if response.status_code in _RETRYABLE_HTTP_STATUS_CODES:
            raise RetryableLLMError(
                f"Bedrock Mantle request failed after retries ({response.status_code}): {response.text[:2000]}"
            )
        raise RuntimeError(f"Bedrock Mantle request failed ({response.status_code}): {response.text[:2000]}")


def _is_retryable_bedrock_error(error: Exception) -> bool:
    from botocore.exceptions import (
        ClientError,
        ConnectionClosedError,
        ConnectTimeoutError,
        EndpointConnectionError,
        ReadTimeoutError,
    )

    if isinstance(error, ClientError):
        status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        code = error.response.get("Error", {}).get("Code")
        return status == 429 or (status is not None and status >= 500) or code in _RETRYABLE_BEDROCK_ERROR_CODES
    return isinstance(error, (ConnectionClosedError, ConnectTimeoutError, EndpointConnectionError, ReadTimeoutError))


def _sleep_before_retry(attempt: int, *, response=None) -> None:
    delay = min(2**attempt, 30)
    retry_after = getattr(response, "headers", {}).get("Retry-After") if response is not None else None
    if retry_after is not None:
        try:
            delay = max(delay, float(retry_after))
        except ValueError:
            pass
    time.sleep(delay)
