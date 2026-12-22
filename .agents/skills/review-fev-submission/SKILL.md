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

1. **Metadata matches the model.**
   - `model_type`: combines or routes between models → `system`; weights not public or behind an API →
     `closed-api`.
   - Anything fit or selected per task → `zero_shot: false`, and `training_time_s` includes that time.
   - `inference_time_s` is in line with models of similar size in `benchmarks/fev_bench/results/`.
   - `commercial_use` matches the license at `url`, `trained_on_datasets` matches the model card or paper.
   - `model_name`, `display_name`, `organization` and `url` are correct.
2. **The wrapper is a thin adapter.** It calls a public package pinned in `requirements.txt` and loads weights
   from Hugging Face at a pinned revision. No per-task settings keyed by task or dataset name, no
   `trust_remote_code=True`.
3. **The entry meets the acceptance criteria** in `models/README.md`: it is general-purpose, not tuned for one
   domain. If it builds on existing models, the PR names them and the entry clears the publication or SQL bar.

## 3. Report

```markdown
**Automated submission check** (`.agents/skills/review-fev-submission`)

| # | Check | Result |
|---|---|---|
| 1 | Metadata | ⚠️ License is CC-BY-NC-4.0, but `commercial_use: true` |
| 2 | Wrapper | ✅ |

**Requested changes**
- <what to change, one bullet per ⚠️>
```

With `--comment`, show the comment and ask for confirmation, then post it. If there are requested changes,
post it as a review that requests changes, so the PR shows "Changes requested":
`gh pr review <pr> --request-changes --body-file <file>`. Otherwise post it as a plain comment with
`gh pr comment <pr> --body-file <file>`.
