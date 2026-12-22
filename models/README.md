# Model Wrappers

Each subfolder contains a forecasting model wrapper. Below is how to run evaluation for existing wrappers and how to add your own.

## Prerequisites

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone the repo and install fev in editable mode
git clone https://github.com/autogluon/fev.git
cd fev
uv pip install -e .
```

## Evaluate a model

```bash
python models/evaluate.py -m chronos
```

Options:
- `-m` — model name (must match a subfolder in `models/`)
- `-b` — path or URL to benchmark YAML (default: `fev_bench_mini`)
- `-n` — display name for results (default: same as `-m`)
- `-k` — JSON dict of kwargs passed to the model constructor
- `-t` — limit number of tasks (useful for quick testing)

Model dependencies are installed automatically in an ephemeral environment. Your project environment is not modified.

## Reproducibility

Each results CSV records the metadata needed to reproduce a run:

- `model_class` — the wrapper used (the `models/<name>/` folder). Several models can share one wrapper (e.g. `CatBoost` and `LightGBM` both use `mlforecast`). Recorded by `evaluate.py`.
- `model_kwargs` — the JSON kwargs passed to the model constructor (`-k`). Reproduce the run by passing the same dict. Recorded by `evaluate.py`.
- `fev_commit` — the fev commit the results were merged at. Added by the maintainer when merging the PR. Check out this commit to get the exact `models/<model_class>/` wrapper code and its `requirements.txt`.

To reproduce a published result, check out its `fev_commit`, then run `evaluate.py` for its `model_class` with its `model_kwargs`.

## Add a custom model

1. Create a folder `models/<name>/` where `<name>` is how you'll refer to the model with `-m`.

2. Add `model.py` with a subclass of `ForecastingModel`. Set `model_name` to match the folder name.

```python
import datasets
import fev
from fev.model import ForecastingModel

class MyModel(ForecastingModel):
    model_name = "my-model"  # must match the folder name

    # List HF dataset configs (from autogluon/fev_datasets) used during pretraining.
    # This is used to flag potential data leakage during evaluation.
    trained_on_datasets = ["kdd_cup_2022_10T", "m5_1D"]

    def __init__(self, model_size: str = "small"):
        super().__init__()
        self.model_size = model_size

    def _fit_predict(self, task: fev.Task) -> list[datasets.DatasetDict]:
        ...
```

3. Add `requirements.txt` that pins every dependency exactly: `pkg==X.Y.Z`, or a git URL with
   `@<commit or tag>`.

   Keep the wrapper thin: put the model code in a package released on PyPI, pin its exact version
   in `requirements.txt`, and keep `models/<name>/` to a single `model.py` that adapts the package to
   `ForecastingModel` (a few hundred lines is typically enough, CI allows at most 500). The wrapper folder may only
   contain `model.py`, `requirements.txt`, and an optional `README.md`. CI rejects anything else.

4. For pretrained models, set `trained_on_datasets` to the list of dataset configs from `autogluon/fev_datasets` that overlap with the model's training data. Leave empty for models that train from scratch.

## Submit results to a leaderboard

fev maintains leaderboards for two benchmarks, [fev-bench](../benchmarks/fev_bench/) and
[fev-text](../benchmarks/fev_text/), shown on the [Benchmarks](https://autogluon.github.io/fev/latest/benchmarks/fev-bench/)
pages of the docs. Submitting to either works the same way.

The leaderboards compare distinct general-purpose forecasting methods, so we discourage models tuned for one
domain. Entries built from existing models (fine-tuned checkpoints, or systems that combine or select between
models) should be described in a peer-reviewed publication, or score at least 1 SQL point above the best model
they build on and within 4 points of the leaderboard's best. Name the models your entry builds on in the PR
description. Maintainers may decline submissions that don't add meaningful information to the leaderboard.

1. Run your model on all tasks of the full benchmark and save the results as one CSV per model.

   fev-bench:

   ```bash
   python models/evaluate.py -m <name> -b benchmarks/fev_bench/tasks.yaml
   mv <name>.csv benchmarks/fev_bench/results/<name>.csv
   ```

   fev-text, on the restored data (see [`benchmarks/fev_text/`](../benchmarks/fev_text/README.md#restoring-the-data)),
   with per-item scores, from which its leaderboard is computed:

   ```bash
   export FEV_DATASETS_PREFIX=/path/to/fev-text-data/
   python models/evaluate.py -m <name> -b benchmarks/fev_text/tasks.yaml --per-item
   mv <name>.csv <name>_items.csv benchmarks/fev_text/results/
   ```

   Items of a fev-text task can share time ranges and histories, so models must forecast them without learning
   across items (e.g. `cross_learning: false`).

   Every row must report `training_time_s` and `inference_time_s`: wall-clock seconds for the whole
   system on that task, including any per-task fitting, model selection, and member forecasts used
   for calibration. Use the `_record_training_time` / `_record_inference_time` helpers of
   `ForecastingModel`. Models trained on each task (`zero_shot: false`, except `statistical`) must
   report a positive training time.

   Each results file must contain exactly one `model_name`. If your wrapper covers several models
   (e.g. checkpoint sizes), run it once per model with `-n` and save one file for each.

2. Add an entry for your results to the benchmark's `models.yaml`. This is what the leaderboard displays for your
   model.
   - fev-bench: [`benchmarks/fev_bench/models.yaml`](../benchmarks/fev_bench/models.yaml), in the format defined by
     `ModelMetadata` in [`scripts/fev_bench_metadata.py`](../scripts/fev_bench_metadata.py). The
     [interactive leaderboard](https://huggingface.co/spaces/autogluon/fev-leaderboard) shows the same entries.
   - fev-text: [`benchmarks/fev_text/models.yaml`](../benchmarks/fev_text/models.yaml), with `display_name`,
     `organization`, `url` and optionally `hidden`.

   > [!IMPORTANT]
   > **Submitting several models from one family?** Keep at most one model per family visible (e.g. if variants differ only in size, pick the one to highlight) and set `hidden: true` for the rest. Two are OK only for major differences (e.g. a thinking mode). Many correlated entries crowd the board and make win rates less meaningful.

3. Open a pull request with `models/<name>/model.py`, `models/<name>/requirements.txt`, your results
   files, and the `models.yaml` entry. `results/` holds only results CSVs: link logs, manifests, and
   other evidence from the PR description instead. CI validates the submission; we then reproduce the results
   independently before they appear on the leaderboard.

   Reviewers also go through the [`review-fev-submission`](../.agents/skills/review-fev-submission/SKILL.md)
   checklist, which you can run on your PR with a coding agent.
