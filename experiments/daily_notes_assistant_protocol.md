# Daily work and study notes assistant benchmark, v1

Freeze date: 2026-10-14, before GPU inference.

## Application and question

Application: a personal assistant that answers questions over accumulated
meeting, study, and project notes. Does SR-KV preserve repeated semantic facts
well enough to improve note retrieval over the same-budget cache baselines?

The controlled workload has two question types: identify who owns a project,
and recall its next action. Four project facts of each type are restated three
times in different note styles and placed at randomized positions in a fixed
4,096-token Paul Graham prose haystack. Each workday contains four projects;
two questions are asked about one randomly selected project. All methods see
identical contexts and questions. This is synthetic data, not a real user's
notes or evidence about production use.

## Frozen procedure

- Dataset: `eval/daily_notes.py`, version `daily-notes-assistant-v1`.
- Model: Qwen2.5-1.5B, fp16, greedy decoding, 4,096-token context.
- Methods: full cache, StreamingLLM, SnapKV unified, recency hard eviction,
  and SR-KV using repository defaults.
- Compressed cache budgets: 30% and 40%; full cache is a solvability reference.
- Sanity: five independent workdays, seed 261013. Require full-cache accuracy
  >=0.90 overall and >=0.80 on each question type; require complete cache
  accounting and each compressed cache within its token budget. Stop if any
  gate fails.
- Pilot: 50 new workdays, seed 261014, 100 paired questions per condition.
- Primary unit: workday, averaging the two question accuracies. Compare SR-KV
  with SnapKV using paired bootstrap over workdays (10,000 draws, 95% CI).
  Explore a positive SR-KV signal only if both budget intervals are above zero
  and neither question type has lower SR-KV mean accuracy at either budget.
- Report every method, question type, full-cache score, cache accounting,
  timings, and failed or incomplete runs. No dataset, threshold, or parameter
  changes after sanity or pilot outputs are inspected.

## Limits

This is a preregistered mechanism test for a plausible daily assistant task.
Repeated semantically equivalent facts give clustering an opportunity to
help, so the result will not establish general cache-method superiority. A
real daily-use claim requires opt-in real notes, stronger diverse baselines,
and privacy-aware evaluation. Preserve all result records and report a
negative or mixed result as generated.
