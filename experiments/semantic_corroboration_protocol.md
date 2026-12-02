# Semantic corroboration work-order pilot, version 1

Freeze date: 2026-10-13, before the new Kaggle run. This is a new controlled
mechanism benchmark. It does not alter the earlier conversation pilots, the
Phase 8 results, or their data.

## Question and hypothesis

When long work-order notes contain repeated paraphrases of the same
asset-to-team and asset-to-handling-rule links, does SR-KV retain enough
semantic evidence to outperform SnapKV at the same cache budget? The primary
exploratory comparison is paired SR-KV minus SnapKV accuracy at both 30% and
40% budgets. A positive signal requires the lower bound of both 95% intervals
to exceed zero and no lower SR-KV mean on either question type. Recency-only,
StreamingLLM, and full-cache results remain mandatory comparisons. Full cache
is reported as the task-solvability reference, not included in compressed
method rankings.

## Frozen data and procedure

- 50 pilot work orders (seed 261014) and five held-out sanity work orders
  (seed 261013), generated independently by `eval/semantic_corroboration.py`.
- Each work order contains four assets. Each asset-owner relation and each
  asset-handling rule is restated three times in varied wording and placed at
  randomized depths in an identical 4,096-token Paul Graham essay haystack.
- Two four-choice questions per work order ask for the owner and the handling
  rule of the same randomly selected asset. Every method sees the same context;
  each question starts from a fresh cache and is asked only after compression.
- Qwen2.5-1.5B-Instruct, fp16, greedy decoding, repository-frozen cache policy,
  and budgets 0.3/0.4 for each compressed method. Full cache runs once.
- The sanity gate requires full-cache accuracy >= 0.90 overall and >= 0.80 on
  each question type, complete cache accounting, and every compressed cache
  within its token budget. Failure stops the pilot.
- Primary accuracy averages the two question scores within each work order.
  Bootstrap resampling uses work orders as the unit (10,000 paired draws,
  95% percentile intervals). All methods and both question types are reported.

The hypothesis is intentionally mechanism-specific: this corpus includes
repeated semantic evidence because SR-KV clusters and merges related states.
It is synthetic work-order content inside real-prose filler, not a sample of
real maintenance conversations. No data, thresholds, or parameters will be
changed after inspecting sanity or pilot answers. A negative or mixed result
will be reported as generated.

## Run

```bash
python scripts/run_semantic_corroboration_pipeline.py
```

Outputs are isolated in `results/semantic_corroboration_v1/`. The pilot is 900
answers total: four compressed methods at each of two cache budgets, plus one
full-cache condition, with 100 paired answers per condition.
