---
name: review-fev-submission
description: Check a fev-bench leaderboard submission PR for problems the CI tests cannot catch. Pass a PR number, optionally with --comment to post the report on the PR.
---

# Review a fev-bench submission

Submission rules are in `models/README.md`. The `models.yaml` fields are documented in `ModelMetadata` in
`scripts/fev_bench_metadata.py`. Flag clear problems only. Don't speculate about tuning on the test set.

## 1. Read the PR

```bash
gh pr view <pr>
gh pr diff <pr>
gh pr checks <pr>
```

Don't run the PR's code locally. Failing CI checks are blockers. If the PR touches anything outside
`benchmarks/fev_bench/` and `models/<name>/`, flag it.

## 2. Checks

1. **`model_type` and `zero_shot` match what the model does.**
   - Combines or routes between several models → `system`.
   - Fits or selects anything per task → `zero_shot: false`.
   - Weights not public, or runs behind an API → `closed-api`.
2. **`commercial_use` matches the license** at `url`.
3. **`trained_on_datasets` matches the training data** listed in the model card or paper.
4. **Runtimes cover the whole system.** `training_time_s` includes all per-task fitting and selection.
   `inference_time_s` is in line with models of similar size in `benchmarks/fev_bench/results/`.
5. **The wrapper is a thin adapter.** It calls a public package pinned in `requirements.txt` and loads weights
   from Hugging Face at a pinned revision. No per-task settings keyed by task or dataset name, no
   `trust_remote_code=True`.
6. **`model_name`, `display_name`, `organization` and `url` are correct.**

## 3. Report

```markdown
**Automated submission check** (`.agents/skills/review-fev-submission`)

| # | Check | Result |
|---|---|---|
| 1 | Model type / zero-shot | ✅ |
| 2 | Commercial use | ⚠️ License is CC-BY-NC-4.0, but `commercial_use: true` |

**Requested changes**
- <what to change, one bullet per ⚠️>
```

With `--comment`, show the comment and ask for confirmation, then post it. If there are requested changes,
post it as a review that requests changes, so the PR shows "Changes requested":
`gh pr review <pr> --request-changes --body-file <file>`. Otherwise post it as a plain comment with
`gh pr comment <pr> --body-file <file>`.
