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

fev-text is scored per item. Run `models/evaluate.py` with `--per-item`, which also writes `<name>_items.csv`
(per-item `MQL` and `MAE`). `scripts/leaderboard.py` computes the leaderboard from these files: each item's
error relative to seasonal naive (clipped to [1/30, 30]), weighted so that every unit (a base window with its counterfactual variants) counts
equally within its scenario family and every family counts equally, with confidence intervals that resample units
within families. Units and families are read from the `_meta` column of the data.

`results/` holds, per model, the task summaries (`<name>.csv`, the full record of the run) and the per-item
scores (`<name>_items.csv`, which the leaderboard is computed from).

```bash
python models/evaluate.py -m <model> -b benchmarks/fev_text/tasks.yaml --per-item
# the seasonal naive baseline (needs Python 3.12: statsforecast's dependencies have no Python 3.14 wheels)
uv venv -p 3.12 && uv pip install -e . -r models/statsforecast/requirements.txt
.venv/bin/python models/evaluate.py -d -m statsforecast -n seasonal_naive -k '{"model": "seasonalnaive"}' \
    -b benchmarks/fev_text/tasks.yaml --per-item
```

```python
# run from benchmarks/fev_text/
import sys; sys.path.append("scripts")
import pandas as pd
from leaderboard import compute_leaderboard

results = pd.concat(pd.read_csv(f) for f in ["results/seasonal_naive_items.csv", "results/chronos-2_items.csv"])
compute_leaderboard(results, metric_column="MQL")
```
