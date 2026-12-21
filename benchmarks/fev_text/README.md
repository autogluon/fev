## fev-text

Forecasting with time series and text: 895 items across 126 tasks, in which a text context carries information the history alone does
not reveal (an event, a relation between series, a rule, an explanation of a past anomaly), plus restraint tasks
where the right forecast ignores the text. Each base window comes with counterfactual variants (no-op, opposite,
different-magnitude or distractor text) that share its history. Items built on recent data have forecast horizons
starting on or after 2026-04-01.

Data: https://huggingface.co/datasets/autogluon/fev_text_datasets. Task names start with the scenario family:

| family | name |
|---|---|
| `S1` | Operations & capacity |
| `S2` | Planned events |
| `S3` | Linked systems & propagation |
| `S4` | Cold start & analogues |
| `S5` | History explanation |
| `S6` | Constraints & targets |
| `S7` | Restraint |

### Restoring the data

Some sources do not allow redistributing their data, so it is not included in the released parquets, and the tasks
that use it fail with missing columns until the data is restored. `scripts/restore.py` rebuilds it from the original
public sources, verifies every series against its SHA-256 and writes a complete copy of the benchmark:

```bash
python benchmarks/fev_text/scripts/restore.py --out /path/to/fev-text-data/
export FEV_DATASETS_PREFIX=/path/to/fev-text-data/  # fev loads every task from the restored copy
```

### Running

```python
import fev

tasks = fev.Benchmark.from_yaml("benchmarks/fev_text/tasks.yaml").tasks
```

The text is in two static columns, `text_background` and `text_context`.

**IMPORTANT:** Items of a task can share time ranges and histories, so cross series learning across different items should be disabled.

### Results and leaderboard

The leaderboard is at https://autogluon.github.io/fev/latest/benchmarks/fev-text/.

fev-text is scored per item. Run `models/evaluate.py` with `--per-item`, which also writes `<name>_items.csv`
(per-item `MQL` and `MAE`). `scripts/leaderboard.py` computes the leaderboard from these files: each item's
error relative to seasonal naive (clipped to [1/30, 30]), weighted so that every unit (a base window with its counterfactual variants) counts
equally within its scenario family and every family counts equally, with confidence intervals that resample units
within families. Units and families are read from the `_meta` column of the data.

`results/` holds, per model, the task summaries (`<name>.csv`, the full record of the run) and the per-item
scores (`<name>_items.csv`, which the leaderboard is computed from).

```bash
python models/evaluate.py -m <model> -b benchmarks/fev_text/tasks.yaml --per-item
```

```python
# run from benchmarks/fev_text/
import sys; sys.path.append("scripts")
import pandas as pd
from leaderboard import compute_leaderboard

models = ["seasonal_naive", "chronos-2"]
results = pd.concat(pd.read_csv(f"results/{m}_items.csv") for m in models)
summaries = pd.concat(pd.read_csv(f"results/{m}.csv") for m in models)  # optional: adds the runtime
compute_leaderboard(results, metric_column="MQL", summaries=summaries)
```

**Note on runtime.** The leaderboard's runtime is the total wall-clock time to forecast all items with `models/evaluate.py`,
per 100 items. It includes every LLM request (translation for Chronos-3, forecasting for the LLM baselines) and
excludes model loading. Items are processed concurrently: up to 16 parallel Bedrock requests for Claude Opus 5.5, 4
for Claude Haiku 5.5 (the settings are in each result's `model_kwargs`), and 8 for the Chronos-3 translator (its
default). Runtimes therefore depend on the concurrency setting and on Bedrock quotas and load at the time of the run.
They are not directly comparable to the per-series latencies in the [Chronos-3 blog
post](https://www.amazon.science/blog/introducing-chronos-3-steering-forecasts-with-natural-language), which were
measured with one request running at a time.
