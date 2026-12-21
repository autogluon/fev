"""Sanity checks for fev-text leaderboard submissions.

A submission is a pair of results files in ``benchmarks/fev_text/results/`` (the task summaries ``<name>.csv`` and
the per-item scores ``<name>_items.csv``, both written by ``models/evaluate.py --per-item``) plus its entry in
``benchmarks/fev_text/models.yaml``. These tests check that every submission covers the full benchmark, reports
runtimes and has metadata, so that it slots into the leaderboard. They are offline: the set of items is taken from
the seasonal naive baseline's per-item scores.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import fev

REPO_ROOT = Path(__file__).resolve().parent.parent
FEV_TEXT_DIR = REPO_ROOT / "benchmarks" / "fev_text"
RESULTS_DIR = FEV_TEXT_DIR / "results"
MODELS_DIR = REPO_ROOT / "models"
BASELINE = "seasonal_naive"

METRICS = ["MQL", "MAE"]
TIME_COLUMNS = ["training_time_s", "inference_time_s"]
ITEM_KEY = ["task_name", "item_id", "window", "target"]
REQUIRED_METADATA = ["display_name", "organization", "url"]

STEMS = sorted(p.stem for p in RESULTS_DIR.glob("*.csv") if not p.stem.endswith("_items"))
METADATA = yaml.safe_load((FEV_TEXT_DIR / "models.yaml").read_text())


@pytest.fixture(scope="module")
def task_names() -> set[str]:
    return {task.task_name for task in fev.Benchmark.from_yaml(str(FEV_TEXT_DIR / "tasks.yaml")).tasks}


@pytest.fixture(scope="module")
def item_keys() -> set[tuple]:
    items = pd.read_csv(RESULTS_DIR / f"{BASELINE}_items.csv")
    return set(items[ITEM_KEY].astype(str).itertuples(index=False, name=None))


def test_when_submission_added_then_results_come_in_pairs():
    entries = [p for p in RESULTS_DIR.iterdir() if p.name != "__pycache__"]
    unexpected = sorted(p.name for p in entries if p.suffix != ".csv")
    assert not unexpected, f"benchmarks/fev_text/results/ must only contain results CSVs, found {unexpected}"
    items = {p.stem.removesuffix("_items") for p in entries if p.stem.endswith("_items")}
    unpaired = sorted(set(STEMS) ^ items)
    assert not unpaired, f"each model needs both <name>.csv and <name>_items.csv (--per-item), unpaired: {unpaired}"


def test_when_submission_added_then_metadata_matches_results():
    assert set(METADATA) == set(STEMS), (
        f"benchmarks/fev_text/models.yaml must have exactly one entry per results file: "
        f"missing {sorted(set(STEMS) - set(METADATA))}, without results {sorted(set(METADATA) - set(STEMS))}"
    )
    for stem, entry in METADATA.items():
        missing = [k for k in REQUIRED_METADATA if not entry.get(k)]
        assert not missing, f"models.yaml entry '{stem}' is missing {missing}"


def test_when_submission_added_then_model_names_are_unique():
    names = {stem: pd.read_csv(RESULTS_DIR / f"{stem}.csv")["model_name"].unique().tolist() for stem in STEMS}
    owners = {}
    for stem, stem_names in names.items():
        for name in stem_names:
            owners.setdefault(name, []).append(stem)
    duplicates = {name: stems for name, stems in owners.items() if len(stems) > 1}
    assert not duplicates, f"several results files report the same model_name: {duplicates}"


@pytest.mark.parametrize("stem", STEMS)
def test_when_submission_added_then_summaries_cover_every_task(stem: str, task_names: set[str]):
    summary = pd.read_csv(RESULTS_DIR / f"{stem}.csv")
    names = summary["model_name"].unique().tolist()
    assert len(names) == 1, f"{stem}.csv must contain exactly one model_name, found {names}"
    assert summary["task_name"].is_unique, f"{stem}.csv has duplicate tasks"
    missing, extra = sorted(task_names - set(summary["task_name"])), sorted(set(summary["task_name"]) - task_names)
    assert not missing and not extra, f"{stem}.csv: missing tasks {missing[:5]}, unknown tasks {extra[:5]}"
    for column in TIME_COLUMNS:
        values = pd.to_numeric(summary[column], errors="coerce")
        bad = summary.loc[~np.isfinite(values) | (values < 0), "task_name"].tolist()
        assert not bad, f"{stem}.csv: '{column}' must be a finite non-negative number, invalid for tasks {bad[:5]}"
    assert (summary["inference_time_s"] > 0).all(), f"{stem}.csv: 'inference_time_s' must be > 0 for every task"
    model_class = summary["model_class"].unique().tolist() if "model_class" in summary else []
    assert len(model_class) == 1, f"{stem}.csv must record one model_class (use models/evaluate.py), got {model_class}"
    assert (MODELS_DIR / str(model_class[0]) / "model.py").is_file(), (
        f"{stem}.csv was produced by wrapper '{model_class[0]}', but models/{model_class[0]}/model.py does not exist"
    )


@pytest.mark.parametrize("stem", STEMS)
def test_when_submission_added_then_items_cover_every_item(stem: str, item_keys: set[tuple]):
    items = pd.read_csv(RESULTS_DIR / f"{stem}_items.csv")
    summary_names = pd.read_csv(RESULTS_DIR / f"{stem}.csv")["model_name"].unique().tolist()
    assert items["model_name"].unique().tolist() == summary_names, f"{stem}_items.csv and {stem}.csv name other models"
    keys = list(items[ITEM_KEY].astype(str).itertuples(index=False, name=None))
    assert len(keys) == len(set(keys)), f"{stem}_items.csv has duplicate rows"
    missing, extra = item_keys - set(keys), set(keys) - item_keys
    assert not missing and not extra, (
        f"{stem}_items.csv: {len(missing)} items missing (e.g. {sorted(missing)[:2]}), {len(extra)} unknown"
    )
    for metric in METRICS:
        values = pd.to_numeric(items[metric], errors="coerce")
        assert np.isfinite(values).all() and (values >= 0).all(), f"{stem}_items.csv: '{metric}' must be finite, >= 0"
