# Daily notes assistant v1: sanity gate stopped the run

**Status:** stopped before the main pilot. No 50-workday results or valid method ranking exist.

The frozen protocol required the full-cache reference to reach at least 90% overall and 80% on each question type. It scored 60% overall (6/10), with 60% on project-owner questions and 60% on next-step questions. The sanity gate therefore failed. The pilot seed was not run.

All 90 planned sanity outputs were produced: five workdays, two questions per workday, full cache plus four compressed methods at 30% and 40%. The runner returned its gate report after its cache-accounting and budget checks completed. The compressed scores below are diagnostic only (five examples per question type and cache condition); they must not be described as benchmark wins.

| Method | 30% owner | 30% next step | 30% combined | 40% owner | 40% next step | 40% combined |
|---|---:|---:|---:|---:|---:|---:|
| Full cache | 60% | 60% | 60% | Reference | Reference | Reference |
| StreamingLLM | 60% | 40% | 50% | 60% | 40% | 50% |
| SnapKV | 0% | 40% | 20% | 20% | 40% | 30% |
| Recency hard eviction | 0% | 20% | 10% | 40% | 40% | 40% |
| SR-KV | 0% | 20% | 10% | 20% | 20% | 20% |

Four of the ten full-cache answers were wrong. The recorded misses show the model selecting a different listed owner or next step, even though the target facts were repeated in the notes. This indicates the task was not reliably solvable by the reference model under this setup; the compressed-method numbers cannot establish a useful application result.

Artifacts saved from Kaggle: `sanity.json`, `sanity.jsonl`, `sanity_dataset.jsonl`, `sanity_gate.json`, `sanity.log`, and `pipeline_status.json`. The benchmark definition is in `experiments/daily_notes_assistant_protocol.md`; source package SHA-256: `59D3B349D1BB8877C00B7C4EC6BB31046A6261B69091F1DBDFDB39F6249708A1`.

Per the frozen protocol, this run was not tuned or continued after seeing the failed gate. A retry would need a newly frozen, independent task/model setup and a fresh sanity set.
