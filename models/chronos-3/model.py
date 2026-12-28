import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import datasets

import fev

if TYPE_CHECKING:
    import boto3

logger = logging.getLogger(__name__)


class Chronos3Model(fev.ForecastingModel):
    """Chronos-3 from https://github.com/amazon-science/chronos-forecasting, conditioned on the task's ``text_*``
    static columns, which an LLM on Amazon Bedrock translates for the model.

    Bedrock credentials come from boto3's default chain (e.g. ``AWS_PROFILE``), or from ``session``, a
    ``boto3.Session``. Translations are saved to ``translations_dir`` (if given) and loaded from there when they
    exist. The inference time includes translation; each task's translation time is saved next to its translations
    and counted again when they are loaded from there.

    ``dtype`` (e.g. "float16") defaults to the pipeline's choice: the checkpoint's dtype on CUDA, float32 otherwise.
    ``cross_learning`` is turned off for tasks where series have different cutoff timestamps (see
    ``fev.Task.has_aligned_cutoffs``), since the model would otherwise see other series' data after the cutoff.
    ``predict_kwargs`` are passed to ``predict_fev``; with text, the pipeline forecasts items independently and
    turns off ``symmetric_averaging`` and ``trend_differencing``, whatever is passed.

    The fev-bench results (``benchmarks/fev_bench/results/chronos-3-*.csv``) were run on an AWS g6e instance (one
    NVIDIA L40S GPU) with torch 2.15.0 and ``compile=True``; inference times depend on this hardware.
    """

    model_name = "chronos-3"

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        dtype: str | None = None,
        compile: bool = True,
        batch_size: int = 128,
        cross_learning: bool = True,
        as_univariate: bool = False,
        predict_kwargs: dict[str, Any] | None = None,
        translator_model_id: str = "us.anthropic.claude-opus-5-5",
        translator_kwargs: dict[str, Any] | None = None,
        translations_dir: str | None = None,
        session: "boto3.Session | None" = None,
    ):
        super().__init__()
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.compile = compile
        self.batch_size = batch_size
        self.cross_learning = cross_learning
        self.as_univariate = as_univariate
        self.predict_kwargs = dict(predict_kwargs or {})
        self.translator_model_id = translator_model_id
        self.translator_kwargs = dict(translator_kwargs or {})
        self.translations_dir = Path(translations_dir) if translations_dir else None
        self.session = session
        self._translator = None
        self._pipeline = None

    def _get_pipeline(self):
        if self._pipeline is None:
            from chronos import BaseChronosPipeline

            kwargs = {} if self.dtype is None else {"dtype": self.dtype}
            model_path = fev.utils.maybe_cache_from_s3(self.model_path)
            self._pipeline = BaseChronosPipeline.from_pretrained(model_path, device_map=self.device, **kwargs)
            if self.compile:
                self._pipeline.compile()
        return self._pipeline

    def _get_translator(self):
        if self._translator is None:
            from chronos.chronos3 import BedrockTranslator

            kwargs = dict(self.translator_kwargs)
            client = None
            if self.session is not None:
                from botocore.config import Config
                from chronos.chronos3.text.bedrock import CLIENT_CONFIG

                client = self.session.client(
                    "bedrock-runtime", region_name=kwargs.pop("region_name", None), config=Config(**CLIENT_CONFIG)
                )
            self._translator = BedrockTranslator(self.translator_model_id, client=client, **kwargs)
        return self._translator

    def _translate(self, task: fev.Task, text_columns: list[str]) -> tuple[list, float]:
        """The translated texts per window and the time it took to translate them."""
        from chronos.chronos3 import ForecastTexts

        task_dir = None
        if self.translations_dir is not None:
            task_dir = self.translations_dir / task.task_name.replace("/", "__")
            paths = [task_dir / f"window_{i}.json" for i in range(task.num_windows)]
            if all(p.exists() for p in [*paths, task_dir / "info.json"]):
                info = json.loads((task_dir / "info.json").read_text())
                return [ForecastTexts.load(p) for p in paths], info["translation_time_s"]

        texts = []
        start_time = time.monotonic()
        for window in task.iter_windows():
            past_df, future_df, _ = fev.convert_input_data(window, adapter="pandas")
            if not window.known_dynamic_columns:
                future_df = None
            past, _ = window.get_input_data()
            item_texts = {
                str(row[window.id_column]): {c: str(row[c] or "").strip() for c in text_columns}
                for row in past.select_columns([window.id_column] + text_columns)
            }
            window_texts = self._get_translator().translate_df(
                past_df,
                item_texts,
                window.horizon,
                future_df,
                id_column=window.id_column,
                timestamp_column=window.timestamp_column,
                target=window.target_columns,
            )
            if window_texts.failures:
                logger.warning(
                    f"{task.task_name}: {len(window_texts.failures)} items failed to translate and are forecast "
                    "without text"
                )
            texts.append(window_texts)
        translation_time_s = time.monotonic() - start_time

        if task_dir is not None:
            task_dir.mkdir(parents=True, exist_ok=True)
            for i, window_texts in enumerate(texts):
                window_texts.save(task_dir / f"window_{i}.json")
            (task_dir / "info.json").write_text(json.dumps({"translation_time_s": translation_time_s}))
        return texts, translation_time_s

    def _fit_predict(self, task: fev.Task) -> list[datasets.DatasetDict]:
        text_columns = [c for c in task.static_columns if c.startswith("text_")]
        texts, translation_time_s = None, 0.0
        if text_columns:
            if self.as_univariate:
                raise ValueError("Text conditioning is not supported with as_univariate=True")
            texts, translation_time_s = self._translate(task, text_columns)

        # Cross-learning would leak future data between series whose cutoffs are not aligned
        cross_learning = self.cross_learning and task.has_aligned_cutoffs
        if self.cross_learning and not cross_learning:
            logger.info("Disabling cross_learning for task %s because its cutoffs are not aligned", task.task_name)
        predictions_per_window, self.inference_time = self._get_pipeline().predict_fev(
            task,
            batch_size=self.batch_size,
            cross_learning=cross_learning,
            as_univariate=self.as_univariate,
            texts=texts,
            **self.predict_kwargs,
        )
        self.inference_time += translation_time_s
        return predictions_per_window
