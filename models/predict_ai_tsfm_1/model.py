from __future__ import annotations

import os
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import ClassVar

import datasets

import fev

_RELEASE_BASE = "https://github.com/CelMind/predict-ai-tsfm-1/releases/download/v1.0.0"


def _ensure_checkpoint(revision: str, checkpoint_dir: str | None = None) -> Path:
    if checkpoint_dir is not None:
        return Path(checkpoint_dir).expanduser()
    cache_root = Path(os.environ.get("PREDICTAI_TSFM_CACHE", Path.home() / ".cache" / "predictai_tsfm"))
    target = cache_root / revision
    if (target / "manifest.json").is_file() and (target / "model.safetensors").is_file():
        return target
    cache_root.mkdir(parents=True, exist_ok=True)
    url = f"{_RELEASE_BASE}/{revision}.tar.gz"
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        urllib.request.urlretrieve(url, tmp_path)
        with tarfile.open(tmp_path, "r:gz") as tar:
            tar.extractall(path=cache_root, filter="data")
    finally:
        tmp_path.unlink(missing_ok=True)
    return target


class PredictAITSFM1Model(fev.ForecastingModel):
    """Zero-shot Predict.ai TSFM-1 models (4M, 10M, 28M, 120M, 224M) by CelMind Labs."""

    model_name = "predict_ai_tsfm_1"
    trained_on_datasets: ClassVar[list[str]] = []

    def __init__(
        self,
        revision: str = "tsfm-1-224m-v1",
        device: str = "cuda",
        dtype: str = "float32",
        checkpoint_dir: str | None = None,
    ) -> None:
        super().__init__()
        self.revision = revision
        self.device = device
        self.dtype = dtype
        self.checkpoint_dir = checkpoint_dir
        self._model = None

    def _fit_predict(self, task: fev.Task) -> list[datasets.DatasetDict]:
        import torch
        from predictai_tsfm import load_model
        from predictai_tsfm.fev_adapter import predict_fev_task

        if self._model is None:
            dev = self.device
            if dev == "auto":
                dev = "cuda" if torch.cuda.is_available() else "cpu"
            ckpt = _ensure_checkpoint(self.revision, self.checkpoint_dir)
            self._model = load_model(
                "tsfm-1",
                checkpoint=ckpt,
                revision=self.revision,
                device=dev,
                dtype=self.dtype,
                mirror_average=True,
            )

        preds, self.inference_time = predict_fev_task(self._model, task)
        self.training_time = 0.0
        return preds
