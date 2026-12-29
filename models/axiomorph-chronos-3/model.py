import time
from typing import Any

import datasets

import fev


class AxiomorphChronos3Model(fev.ForecastingModel):
    """Drop-in wrapper for Axiomorph-Chronos-3 checkpoints using ``chronos-forecasting``."""

    model_name = "axiomorph-chronos-3"
    trained_on_datasets: list[str] = []

    def __init__(
        self,
        model_path: str = "axiomorph-research/Axiomorph-Chronos-3-Base-v1",
        device: str = "cuda",
        dtype: str | None = "float16",
        compile: bool = False,
        batch_size: int = 128,
        cross_learning: bool = True,
        as_univariate: bool = False,
        predict_kwargs: dict[str, Any] | None = None,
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
        self._pipeline = None

    def _get_pipeline(self):
        if self._pipeline is None:
            from chronos import BaseChronosPipeline

            kwargs = {} if self.dtype is None else {"dtype": self.dtype}
            self._pipeline = BaseChronosPipeline.from_pretrained(self.model_path, device_map=self.device, **kwargs)
            if self.compile:
                self._pipeline.compile()
        return self._pipeline

    def predict(self, task: fev.Task) -> tuple[list[datasets.DatasetDict], float, dict]:
        pipeline = self._get_pipeline()
        start_time = time.monotonic()
        predictions_per_window, _ = pipeline.predict_fev(
            task,
            batch_size=self.batch_size,
            cross_learning=self.cross_learning,
            as_univariate=self.as_univariate,
            **self.predict_kwargs,
        )
        inference_time = time.monotonic() - start_time
        return predictions_per_window, inference_time, {}
