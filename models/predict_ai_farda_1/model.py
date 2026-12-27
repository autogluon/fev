from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import datasets

import fev

_HF_REPO_ID = "CelMind/predict-ai-farda-1"
_HF_COMMIT = "3eb8bc1fd4e621e8f98fc7f11863fa728152607b"


def _ensure_checkpoint(
    revision: str,
    repo_id: str = _HF_REPO_ID,
    hf_revision: str = _HF_COMMIT,
    checkpoint_dir: str | None = None,
) -> Path:
    if checkpoint_dir is not None:
        return Path(checkpoint_dir).expanduser()

    from huggingface_hub import snapshot_download

    root = Path(
        snapshot_download(
            repo_id=repo_id,
            revision=hf_revision,
            allow_patterns=[f"{revision}/*"],
        )
    )
    return root / revision


class PredictAIFarda1Model(fev.ForecastingModel):
    """Zero-shot Predict.ai Farda-1 models (4M, 10M, 28M, 120M, 224M) by CelMind Labs."""

    model_name = "predict_ai_farda_1"
    trained_on_datasets: ClassVar[list[str]] = []

    def __init__(
        self,
        revision: str = "farda-1-224m-v1",
        repo_id: str = _HF_REPO_ID,
        hf_revision: str = _HF_COMMIT,
        device: str = "cuda",
        dtype: str = "float32",
        checkpoint_dir: str | None = None,
    ) -> None:
        super().__init__()
        self.revision = revision
        self.repo_id = repo_id
        self.hf_revision = hf_revision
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
            ckpt = _ensure_checkpoint(
                self.revision,
                repo_id=self.repo_id,
                hf_revision=self.hf_revision,
                checkpoint_dir=self.checkpoint_dir,
            )
            self._model = load_model(
                "farda-1",
                checkpoint=ckpt,
                revision=self.revision,
                device=dev,
                dtype=self.dtype,
                mirror_average=True,
            )

        preds, self.inference_time = predict_fev_task(self._model, task)
        self.training_time = 0.0
        return preds
