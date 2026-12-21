---
hide:
  - toc
---

# fev-bench

fev-bench is a benchmark of 100 forecasting tasks from energy, retail, transportation, healthcare, economics,
weather, cloud operations and other domains, at frequencies from minutes to years. 46 tasks come with covariates (known future inputs such as holidays or prices,
or past-only signals), and 35 are multivariate. The benchmark is described in
[fev-bench: A Realistic Benchmark for Time Series Forecasting](https://arxiv.org/abs/2509.26468).

**How models are ranked.** Every model is compared with every other model on each task; the win rate is the share of
those comparisons it wins, averaged over tasks. The skill score is 1 minus the geometric mean of the model's error relative to Seasonal Naive. Tasks a model failed on count as
Seasonal Naive, and tasks whose data was in the model's training corpus count as Chronos-Bolt, so every model is
scored on all 100 tasks. Runtime is the median over tasks of the training and inference time per 100 series.

For confidence intervals, filters by model type and pairwise comparisons, see the
[interactive leaderboard](https://huggingface.co/spaces/autogluon/fev-leaderboard). The task definitions are in [`benchmarks/fev_bench/`](https://github.com/autogluon/fev/tree/main/benchmarks/fev_bench), and
how to submit results is described in [`models/README.md`](https://github.com/autogluon/fev/blob/main/models/README.md#submit-results-to-a-leaderboard).

<div class="fev-leaderboard" data-benchmark="fev-bench" markdown>
<p>Loading the leaderboard…</p>
</div>
