"""Official autogluon/fev ForecastingModel wrapper for the AION suite (Pure Apache-2.0 / MIT)."""

from __future__ import annotations

from typing import ClassVar

import datasets

import fev


class AionModel(fev.ForecastingModel):
    """Thin adapter for ``aion-forecast`` (https://pypi.org/project/aion-forecast/).

    Runs one fixed causal Empirical-Bayes stacking configuration over a zero-overlap
    Apache-2.0 expert pool (``Chronos-3`` anchor + ``Chronos-2``, ``T0-Gamma``,
    ``Toto-2.0``, ``TiRex-2``, ``Ridge-Fourier``, ``Damped-Theta``) loaded from a
    pinned Hugging Face revision. Reports per-task validation-fold fitting time in
    ``training_time_s`` and test-window forecasting time in ``inference_time_s``.
    """

    model_name = "aion"
    trained_on_datasets: ClassVar[list[str]] = []
    _REVISIONS: ClassVar[dict[str, str]] = {
        "tablinum/aion-tiny": "250fa8634a2d1649103c69a4b6188a70c442d0d7",
        "tablinum/aion-mini": "fcfb3c12f2bbd96e4f2226794a61e3f7c9204236",
        "tablinum/aion-small": "d676648757ce1514cfbd96dcc7089c083d1b7b7f",
        "tablinum/aion-base": "e24984d8bc322ebee9b2243a396198e034b42ca7",
        "tablinum/aion-large": "ef38ae5d5df5b375af2ff1a130b20a573fd2e5ed",
    }

    def __init__(
        self,
        model_path: str = "tablinum/aion-large",
        revision: str | None = None,
        experts: str = "config",
        device: str = "auto",
        batch_size: int = 128,
        cross_learning: bool = True,
    ):
        super().__init__()
        self.model_path = model_path
        self.revision = revision or self._REVISIONS.get(model_path)
        if not self.revision:
            raise ValueError(
                f"No pinned revision configured for {model_path!r}; pass an explicit 40-char HF commit SHA."
            )
        self.experts = experts
        self.device = device
        self.batch_size = int(batch_size)
        self.cross_learning = bool(cross_learning)
        self._pipeline = None

    def _get_pipeline(self):
        if self._pipeline is None:
            from aion import AionPipeline

            self._pipeline = AionPipeline.from_pretrained(
                self.model_path,
                revision=self.revision,
                experts=self.experts,
                device_map=self.device,
                cross_learning=self.cross_learning,
            )
        return self._pipeline

    def _fit_predict(self, task: fev.Task) -> list[datasets.DatasetDict]:
        predictions, self.training_time, self.inference_time = self._get_pipeline().predict_fev(
            task,
            batch_size=self.batch_size,
            cross_learning=self.cross_learning,
        )
        return predictions
