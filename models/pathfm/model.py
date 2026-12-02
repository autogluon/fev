import hashlib
import json
import random
from typing import ClassVar

import datasets

import fev


class PathFMModel(fev.ForecastingModel):
    """PathFM general models from https://github.com/autogluon/PathFM."""

    model_name = "pathfm"
    # Same training-data overlap declaration as the Chronos-2 submission.
    trained_on_datasets: ClassVar[list[str]] = []
    _revisions: ClassVar[dict[str, str]] = {
        "autogluon/pathfm-125m": "18038c93c5188de3323c036c902821102d9e4179",
        "autogluon/pathfm-300m": "7a365c501033584acae524dc5fb7331306cf7156",
    }

    def __init__(
        self,
        model_path: str = "autogluon/pathfm-125m",
        revision: str | None = None,
        device: str = "cuda",
        batch_size: int = 64,
        context_length: int | None = None,
        num_samples: int = 32,
        steps: int = 1,
        token_budget: int = 32768,
        seed: int = 42,
    ):
        super().__init__()
        self.model_path = model_path
        self.revision = revision if revision is not None else self._revisions.get(model_path)
        self.device = device
        self.batch_size = batch_size
        self.context_length = context_length
        self.num_samples = num_samples
        self.steps = steps
        self.token_budget = token_budget
        self.seed = seed
        self._pipeline = None
        self._task_indices = None

    def _fit_predict(self, task: fev.Task) -> list[datasets.DatasetDict]:
        import numpy as np
        import torch
        from pathfm import PathFMPipeline
        from pathfm.benchmarks.fev import task_name, tasks

        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        if self._pipeline is None:
            device = self.device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self._pipeline = PathFMPipeline.from_pretrained(
                self.model_path,
                revision=self.revision,
                device=device,
                steps=self.steps,
                num_samples=self.num_samples,
                token_budget=self.token_budget,
                seed=self.seed,
                source_sampling="stratified",
                sampler_method="parallel",
            )
            # Preserve the release's noise streams even when task order changes.
            self._task_indices = {task_name(config): index for index, config in enumerate(tasks())}

        stream = self._task_indices.get(task.task_name)
        if stream is None:
            # Also support benchmarks outside the release's pinned fev-bench tasks.
            identity = json.dumps(task.to_dict(), sort_keys=True, default=str)
            stream = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:4], "big")
        self._pipeline.set_stream(stream)
        predictions, self.inference_time = self._pipeline.predict_fev(
            task,
            batch_size=self.batch_size,
            context_length=self.context_length,
            cross_learning=False,
            as_univariate=False,
        )
        return predictions
