---
hide:
  - toc
---

# fev-text

fev-text is a benchmark of 895 forecasting items in which a text context carries information that the history alone
does not reveal, such as a planned event, a capacity migration, a relation between series or a constraint on the
future values. The items fall into seven scenario families: operations and capacity, planned events, linked systems,
cold starts, explanations of past anomalies, constraints, and restraint, where the text is irrelevant or misleading
and the right forecast ignores it.

Each base item comes with counterfactual variants that share its history but change the text: no-op, opposite,
different-magnitude or distractor. The data, the scoring and how to run the benchmark and compute the leaderboard are described in
[`benchmarks/fev_text/`](https://github.com/autogluon/fev/tree/main/benchmarks/fev_text), and how to submit results in
[`models/README.md`](https://github.com/autogluon/fev/blob/main/models/README.md#submit-results-to-a-leaderboard).

**How models are ranked.** On each item, a model's error is compared with every other model's; the win rate is the
share of those comparisons it wins. The skill score is 1 minus the geometric mean of the model's error relative to Seasonal Naive, with each item's relative error clipped to
[1/30, 30]. Items are weighted so that each base window and its variants count once within their family, and the seven
families count equally.

<div class="fev-leaderboard" data-benchmark="fev-text" markdown>
<p>Loading the leaderboard…</p>
</div>

**Note on runtime.** The runtime is the total wall-clock time to forecast all items with `models/evaluate.py`, per
100 items. It includes every LLM request (translation for Chronos-3, forecasting for the LLM baselines) and excludes
model loading. Items are processed concurrently: up to 16 parallel Bedrock requests for Claude Opus 5.5, 4 for Claude
Haiku 5.5 (the settings are in each result's `model_kwargs`), and 8 for the Chronos-3 translator (its default).
Runtimes therefore depend on the concurrency setting and on Bedrock quotas and load at the time of the run. They are
not directly comparable to the per-series latencies in the [Chronos-3 blog
post](https://www.amazon.science/blog/introducing-chronos-3-steering-forecasts-with-natural-language), which were
measured with one request running at a time.
