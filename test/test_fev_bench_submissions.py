"""Sanity checks for fev-bench leaderboard submissions.

A submission is a results CSV in ``benchmarks/fev_bench/results/`` plus its entry in
``benchmarks/fev_bench/models.yaml``. These tests run in CI whenever ``benchmarks/`` is modified
and verify that submissions are formatted correctly: right task-definition columns, valid task
names, no duplicates, valid metadata, and that they slot into the leaderboard without breaking
metric aggregation. They are intentionally lightweight and offline.
"""

import ast
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pytest
from packaging.requirements import InvalidRequirement, Requirement

import fev
from fev.analysis import TASK_DEF_COLUMNS, pivot_table

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from fev_bench_metadata import load_model_metadata  # noqa: E402

FEV_BENCH_DIR = REPO_ROOT / "benchmarks" / "fev_bench"
RESULTS_DIR = FEV_BENCH_DIR / "results"
TASKS_YAML = FEV_BENCH_DIR / "tasks.yaml"

# Metrics reported on the leaderboard that every submission must provide.
REQUIRED_METRICS = ["MASE", "SQL"]
# Runtime columns the leaderboard reports. Values are wall-clock seconds for the whole system.
TIME_COLUMNS = ["training_time_s", "inference_time_s"]
# Model types that fit inside `predict` and may legitimately report zero training time.
TYPES_WITHOUT_TRAINING_STEP = {"statistical"}
# Task-definition columns feed the pivot; a malformed one silently splits a task into extra rows.
REQUIRED_COLUMNS = TASK_DEF_COLUMNS + ["model_name", "task_name", *REQUIRED_METRICS, *TIME_COLUMNS]

# Reject pathological files before parsing. Legitimate submissions are well under 1 MB.
MAX_RESULT_FILE_BYTES = 5 * 1024 * 1024

RESULT_FILES = sorted(RESULTS_DIR.glob("*.csv"))

MODELS_DIR = REPO_ROOT / "models"
WRAPPER_DIRS = sorted(p for p in MODELS_DIR.iterdir() if p.is_dir() and p.name != "__pycache__")
# Everything a wrapper folder may contain. README.md is optional.
WRAPPER_FILES = {"model.py", "requirements.txt", "README.md"}
# Wrappers merged before exact pins were required. Do not add new entries.
UNPINNED_REQUIREMENTS_ALLOWLIST = {"flowstate", "sundial", "timesfm-2.5", "timesfm-3", "tirex-2"}
# A wrapper adapts a released package to `ForecastingModel`; more than this means model code lives here.
MAX_WRAPPER_LINES = 500
# Maintainer wrappers allowed to exceed MAX_WRAPPER_LINES. Do not add new entries.
LONG_WRAPPER_ALLOWLIST = {"bedrock-llm"}

# Results files (without .csv) merged before every task was required. Do not add new entries.
INCOMPLETE_RESULTS_ALLOWLIST = {"autoarima", "autoets", "deepar", "stat_ensemble", "tabpfn-ts"}
# Results files (without .csv) whose `model_class` does not name a wrapper in models/. Do not add new entries.
MODEL_CLASS_ALLOWLIST = {"citras-fm", "t0-gamma", "tirex-2"}
# Library wrappers that cover several unrelated models, so they are not one model family.
LIBRARY_WRAPPERS = {"autogluon", "mlforecast", "statsforecast"}
# Visible models allowed per family. 2 only for major differences (e.g. a thinking mode).
MAX_VISIBLE_PER_FAMILY = 2


@pytest.fixture(scope="module")
def benchmark_task_names() -> set[str]:
    return {task.task_name for task in fev.Benchmark.from_yaml(str(TASKS_YAML)).tasks}


@pytest.mark.parametrize("result_file", RESULT_FILES, ids=lambda p: p.name)
def test_when_submission_added_then_it_is_valid(result_file: Path, benchmark_task_names: set[str]):
    assert result_file.stat().st_size <= MAX_RESULT_FILE_BYTES, (
        f"{result_file.name} is unexpectedly large (> {MAX_RESULT_FILE_BYTES} bytes)"
    )

    # Parsing untrusted submission data: read as plain data, never evaluated as code.
    summary = pd.read_csv(result_file)

    missing_columns = sorted(col for col in REQUIRED_COLUMNS if col not in summary.columns)
    assert not missing_columns, f"{result_file.name} is missing required columns: {missing_columns}"

    duplicates = summary[summary.duplicated(["model_name", "task_name"])]
    assert duplicates.empty, (
        f"{result_file.name} has duplicate (model_name, task_name) rows: "
        f"{duplicates[['model_name', 'task_name']].values.tolist()[:5]}"
    )

    # Every reported task must belong to the benchmark. Omitting tasks is allowed (imputed downstream).
    extra_tasks = sorted(set(summary["task_name"]) - benchmark_task_names)
    assert not extra_tasks, f"{result_file.name} reports tasks not in fev-bench: {extra_tasks}"

    for metric in REQUIRED_METRICS:
        n_missing = summary[metric].isna().sum()
        assert n_missing == 0, f"{result_file.name} has {n_missing} missing/NaN values in '{metric}'"


@pytest.mark.parametrize("result_file", RESULT_FILES, ids=lambda p: p.name)
def test_when_submission_added_then_it_covers_every_task(result_file: Path, benchmark_task_names: set[str]):
    if result_file.stem in INCOMPLETE_RESULTS_ALLOWLIST:
        pytest.skip("Merged before every task was required")
    missing_tasks = sorted(benchmark_task_names - set(pd.read_csv(result_file)["task_name"]))
    assert not missing_tasks, f"{result_file.name} is missing results for tasks {missing_tasks[:5]}"


def _trained_on_datasets(model_file: Path) -> list[str] | None:
    """Read `trained_on_datasets` from a wrapper without importing it. None if it is not a literal."""
    values = []
    for node in ast.walk(ast.parse(model_file.read_text())):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == "trained_on_datasets" for t in targets):
            try:
                values.extend(ast.literal_eval(value))
            except ValueError:
                return None
    return values


@pytest.mark.parametrize("result_file", RESULT_FILES, ids=lambda p: p.name)
def test_when_submission_added_then_it_was_produced_by_its_wrapper(result_file: Path):
    if result_file.stem in MODEL_CLASS_ALLOWLIST:
        pytest.skip("Merged before model_class was required to name a wrapper")
    summary = pd.read_csv(result_file)
    assert "model_class" in summary.columns, f"{result_file.name} is missing 'model_class'. Use models/evaluate.py."
    model_classes = summary["model_class"].unique().tolist()
    assert len(model_classes) == 1, f"{result_file.name} mixes several model_class values: {model_classes}"
    model_file = MODELS_DIR / str(model_classes[0]) / "model.py"
    assert model_file.is_file(), (
        f"{result_file.name} was produced by wrapper '{model_classes[0]}', but models/{model_classes[0]}/model.py "
        "does not exist. Run models/evaluate.py with the -m of the wrapper included in the PR."
    )

    # `trained_on_this_dataset` drives leakage imputation. It must agree with the wrapper's disclosure.
    trained_on = _trained_on_datasets(model_file)
    if trained_on is None:
        return
    flagged = set(summary.loc[summary["trained_on_this_dataset"].astype(bool), "dataset_config"])
    expected = set(summary["dataset_config"]) & set(trained_on)
    assert flagged == expected, (
        f"{result_file.name}: 'trained_on_this_dataset' disagrees with trained_on_datasets in {model_file.parent.name}"
        f"/model.py (flagged but not listed: {sorted(flagged - expected)}, listed but not flagged: "
        f"{sorted(expected - flagged)}). Re-run evaluation with the current wrapper."
    )


def test_when_model_family_added_then_at_most_two_models_are_visible():
    visible = defaultdict(list)
    for model_name, metadata in load_model_metadata().items():
        if metadata["hidden"]:
            continue
        summary = pd.read_csv(RESULTS_DIR / metadata["results_file"])
        if "model_class" in summary.columns and summary["model_class"].iloc[0] not in LIBRARY_WRAPPERS:
            visible[summary["model_class"].iloc[0]].append(model_name)
    crowded = {family: names for family, names in visible.items() if len(names) > MAX_VISIBLE_PER_FAMILY}
    assert not crowded, (
        f"Keep at most 1 model per family visible (2 for major differences) and set `hidden: true` on the rest "
        f"in models.yaml, found {crowded}"
    )


@pytest.mark.parametrize("metric", REQUIRED_METRICS)
def test_when_all_submissions_loaded_then_leaderboard_covers_every_task(metric: str, benchmark_task_names: set[str]):
    summaries = pd.concat([pd.read_csv(f) for f in RESULT_FILES], ignore_index=True)

    # Task-definition columns must be correct: the union of all submissions must pivot to exactly one
    # row per benchmark task. An extra row here means a task-def column is malformed in some submission.
    pivot = pivot_table(summaries, metric_column=metric)
    assert len(pivot) == len(benchmark_task_names), (
        f"Pivot for '{metric}' has {len(pivot)} tasks, expected {len(benchmark_task_names)}"
    )

    lb = fev.analysis.leaderboard(
        summaries=summaries,
        metric_column=metric,
        missing_strategy="impute",
        baseline_model="Seasonal Naive",
        leakage_imputation_model="Chronos-Bolt",
    )
    assert set(summaries["model_name"]) == set(lb.index)


@pytest.mark.parametrize("model_name", sorted(load_model_metadata()))
def test_when_submission_added_then_it_reports_runtimes(model_name: str):
    metadata = load_model_metadata()[model_name]
    summary = pd.read_csv(RESULTS_DIR / metadata["results_file"])
    for column in TIME_COLUMNS:
        values = pd.to_numeric(summary[column], errors="coerce")
        bad = summary.loc[~(values >= 0) | values.isin([float("inf")]), "task_name"].tolist()
        assert not bad, f"{model_name}: '{column}' must be a finite non-negative number, invalid for tasks {bad[:5]}"

    no_inference = summary.loc[summary["inference_time_s"] <= 0, "task_name"].tolist()
    assert not no_inference, f"{model_name}: 'inference_time_s' must be > 0, got 0 for tasks {no_inference[:5]}"

    if not metadata["zero_shot"] and metadata["model_type"] not in TYPES_WITHOUT_TRAINING_STEP:
        no_training = summary.loc[summary["training_time_s"] <= 0, "task_name"].tolist()
        assert not no_training, (
            f"{model_name} is trained on each task (zero_shot: false) but reports 'training_time_s' <= 0 "
            f"for tasks {no_training[:5]}. Report the full per-task training time of the whole system."
        )


def test_when_submission_added_then_it_has_valid_metadata():
    # Validates every models.yaml entry and that entries and results files match one-to-one.
    load_model_metadata()


def _unexpected_entries(directory: Path, allowed) -> list[str]:
    # Bytecode caches appear locally after running evaluate.py and are never committed.
    return sorted(p.name for p in directory.iterdir() if p.name != "__pycache__" and not allowed(p))


def test_when_submission_added_then_results_dir_only_contains_csv_files():
    # Logs, manifests and other evidence belong in the submitter's own repo, linked from the PR.
    unexpected = _unexpected_entries(RESULTS_DIR, lambda p: p.is_file() and p.suffix == ".csv")
    assert not unexpected, (
        f"benchmarks/fev_bench/results/ must only contain one results CSV per model, found {unexpected}. "
        "Host supporting files elsewhere and link them from the PR description."
    )


@pytest.mark.parametrize("wrapper_dir", WRAPPER_DIRS, ids=lambda p: p.name)
def test_when_wrapper_added_then_it_is_a_single_model_file(wrapper_dir: Path):
    # Model code belongs in a released package. The wrapper is one model.py adapter plus requirements.txt.
    assert (wrapper_dir / "model.py").is_file(), f"models/{wrapper_dir.name}/ is missing model.py"
    assert (wrapper_dir / "requirements.txt").is_file(), f"models/{wrapper_dir.name}/ is missing requirements.txt"
    unexpected = _unexpected_entries(wrapper_dir, lambda p: p.is_file() and p.name in WRAPPER_FILES)
    assert not unexpected, (
        f"models/{wrapper_dir.name}/ may only contain {sorted(WRAPPER_FILES)}, found {unexpected}. "
        "Move the model code into a package released on PyPI and pin it in requirements.txt."
    )
    n_lines = len((wrapper_dir / "model.py").read_text().splitlines())
    assert n_lines <= MAX_WRAPPER_LINES or wrapper_dir.name in LONG_WRAPPER_ALLOWLIST, (
        f"models/{wrapper_dir.name}/model.py has {n_lines} lines (max {MAX_WRAPPER_LINES}). "
        "Move the model code into a package released on PyPI and pin it in requirements.txt."
    )


def _is_exact_pin(requirement: Requirement) -> bool:
    if requirement.url:
        # VCS URLs must reference a commit or tag. Archive URLs point to a fixed file.
        return not requirement.url.startswith("git+") or "@" in requirement.url.split("://", 1)[-1]
    specifiers = list(requirement.specifier)
    return len(specifiers) == 1 and specifiers[0].operator in ("==", "===") and "*" not in specifiers[0].version


@pytest.mark.parametrize("wrapper_dir", WRAPPER_DIRS, ids=lambda p: p.name)
def test_when_wrapper_added_then_requirements_are_pinned(wrapper_dir: Path):
    if wrapper_dir.name in UNPINNED_REQUIREMENTS_ALLOWLIST:
        pytest.skip("Merged before exact pins were required")
    unpinned = []
    for line in (wrapper_dir / "requirements.txt").read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            requirement = Requirement(line)
        except InvalidRequirement:
            unpinned.append(line)
            continue
        if not _is_exact_pin(requirement):
            unpinned.append(line)
    assert not unpinned, (
        f"models/{wrapper_dir.name}/requirements.txt must pin every dependency exactly "
        f"(`pkg==X.Y.Z`, or a git URL with `@<commit or tag>`), found {unpinned}"
    )
