---
name: review-fev-submission
description: Check a fev-bench leaderboard submission (results CSV, models.yaml entry, models/<name>/ wrapper) for problems the CI tests cannot catch. Use when reviewing a submission PR, or before opening one. Pass a PR number or URL (default is the current branch) and optionally --comment to post the report on the PR.
---

# Review a fev-bench submission

CI (`test/test_fev_bench_submissions.py`) already checks the file layout, CSV format, task coverage, runtimes,
pinned requirements, wrapper size, leakage flags against `trained_on_datasets`, and the per-family visibility
limit. This skill covers what needs judgment or a look outside the repo. Submission rules are in
`models/README.md`, and the `models.yaml` fields are documented in `ModelMetadata` in
`scripts/fev_bench_metadata.py`.

Keep it proportionate. Flag clear problems and say what to change. Don't audit the submitter's git history,
rerun the model, or speculate about tuning on the test set without concrete evidence in the code.

## 1. Get the submission

- **PR number or URL:** work in a temporary worktree so the current checkout is untouched:
  `git worktree add /tmp/fev-submission-<pr> --detach`, then `gh pr checkout <pr>` inside it. Remove the
  worktree when done.
- **No input:** use the current branch.

List the files changed against `origin/main` (`git diff --name-only origin/main...HEAD`). Note the new or
changed results CSVs, their `models.yaml` entries, and the wrapper folder named by `model_class` in the CSV.
Read the PR description (`gh pr view <pr>`); it usually links the model card, paper and code.

## 2. Check CI

Never run code from someone else's PR locally (tests, scripts, `uv run`): the PR controls `conftest.py`, the
tests, and `src/fev`. Read the CI results on GitHub instead:

```bash
gh pr checks <pr>
gh run view <run-id> --log   # the `leaderboard` job prints the leaderboard with the new models
```

- A failing check is a blocker: report the assertion message.
- If the checks haven't run yet (e.g. awaiting approval), say so and stop.
- A submission PR has no reason to touch `test/`, `scripts/`, `src/`, `.github/`, or `pyproject.toml`. If it
  does, report it as a blocker, since passing CI then proves nothing.
- On your own branch (no PR yet), run `uv run pytest test/test_fev_bench_submissions.py -q` and
  `uv run python scripts/render_fev_bench_leaderboard.py` locally instead.

Note where the new models land on the leaderboard; this is context for the reviewer, not a check.

## 3. Checks

Mark each one ✅ OK, ⚠️ issue, or ❔ couldn't verify (say why, e.g. a gated model card).

1. **`model_type` and `zero_shot` match what the wrapper does.** Read `model.py` and the package code it
   calls.
   - Combines, ensembles, or routes between several models (even when shipped as one checkpoint) → `system`.
   - Fits or selects anything per task (including LLM- or agent-built pipelines) → `zero_shot: false`.
   - Weights not public, or any forecasting component runs behind an API → `closed-api`.
2. **`commercial_use` matches the license** shown at `url` (e.g. CC-BY-NC, research-only, or gated
   non-commercial terms → `false`).
3. **`trained_on_datasets` matches the disclosed training data.** Compare it with the training-data list in
   the model card, paper, or tech report against the configs in
   [autogluon/fev_datasets](https://huggingface.co/datasets/autogluon/fev_datasets). If nothing is disclosed,
   say so.
4. **Runtimes cover the whole system.** `training_time_s` must include all per-task fitting, model selection,
   and member forecasts used for calibration. Compare the median `inference_time_s` with models of similar size
   in `benchmarks/fev_bench/results/`. Flag only differences of an order of magnitude or more, or times that are
   estimated or extrapolated rather than measured, and ask what hardware was used.
5. **The wrapper is a thin adapter around released code.**
   - The model package is public and pinned exactly in `requirements.txt` (PyPI version, or git URL at a commit
     or tag).
   - Weights load from Hugging Face at a pinned revision. Flag tarballs or archives from other hosts,
     `trust_remote_code=True`, and code downloaded or `exec`'d at runtime.
   - No settings keyed by task or dataset name (per-task hyperparameters, lookup tables), in the wrapper or in
     the package it calls.
   - No credentials in the code. API keys come from environment variables.
6. **Leaderboard metadata looks right.** `model_name` in the CSV (or `display_name`) is the real model name,
   not a run or debug name. `organization` is correct, and `url` points to the model page, repo, or API docs.
7. **The reproduce command matches the CSV.** The command in the PR description uses `-m <model_class>` and the
   same kwargs as the CSV's `model_kwargs`. If `model_kwargs` differs between rows, ask why. Execution-only
   settings such as batch size are fine.

## 4. Report

Print a short report:

```markdown
**Automated submission check** (`.agents/skills/review-fev-submission`)

CI tests: ✅ pass | ❌ <failing test>: <message>

| # | Check | Result |
|---|---|---|
| 1 | Model type / zero-shot | ✅ |
| 2 | Commercial use | ⚠️ License is CC-BY-NC-4.0, but `commercial_use: true` |
| ... | | |

**Requested changes**
- <one bullet per ⚠️/❌ item, saying exactly what to change>
```

Leave out the "Requested changes" section if everything passes. Address the submitter directly and keep the tone
friendly.

## 5. Post the report (only with `--comment`)

Without `--comment`, stop after printing the report.

With `--comment`, show the exact comment text and ask for confirmation before posting. Then:

```bash
gh pr comment <pr> --body-file <file with the report>
```

Post one comment per run. Don't approve, request changes, or merge.
