"""Official autogluon/fev ForecastingModel wrapper for the AION suite (Pure Apache-2.0 / MIT)."""

from __future__ import annotations

from typing import ClassVar

import datasets

import fev


class AionModel(fev.ForecastingModel):
    """Thin adapter for ``aion-forecast`` (https://pypi.org/project/aion-forecast/).

    Runs one fixed causal Empirical-Bayes stacking configuration over a zero-overlap
    Apache-2.0 expert pool (``Chronos-3`` anchor + ``Chronos-2``, ``T0-Gamma``,
    ``Toto-2.0``, ``NX-AI/TiRex-2-fevbench``, ``Ridge-Fourier``, ``Damped-Theta``)
    loaded from a pinned Hugging Face revision. Reports per-task validation-fold fitting
    time in ``training_time_s`` and test-window forecasting time in ``inference_time_s``.
    """

    model_name = "aion"
    trained_on_datasets: ClassVar[list[str]] = []
    _REVISIONS: ClassVar[dict[str, str]] = {
        "tablinum/aion-tiny": "106062738f9de23d9955b9bfb767e493cdf24640",
        "tablinum/aion-mini": "fc25d376034b4619880373da2078a1a239bbe523",
        "tablinum/aion-small": "7104037bacdc3c3e656849ee2276a41307577621",
        "tablinum/aion-base": "19573927c5ad0395776e55e6c962bcda146b6550",
        "tablinum/aion-large": "4c90f73de4b9dabb31f8aff78860eca1a8aa81a9",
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
