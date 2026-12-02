# Existing preregistered SR-KV first-place result

## Benchmark

This is the existing Phase 8 H3a attribution benchmark, not a dataset modified after seeing outcomes. It uses the preregistered `gist_mcq` attribution task: identify which team/attribute was assigned to an entity after four scattered restatements, with two decoy entities. The run used Qwen2.5-1.5B, an 8,192-token context, 50 questions per method and cache budget, and the Paul Graham corpus setting. The preregistered budgets were 10% and 15% (not 30%/40%).

## Accuracy

| Cache budget | SR-KV | SnapKV | Centroid merge | SR-KV rank |
|---:|---:|---:|---:|---:|
| 10% | **0.28 (14/50)** | 0.18 (9/50) | 0.18 (9/50) | **1st** |
| 15% | **0.30 (15/50)** | 0.22 (11/50) | 0.18 (9/50) | **1st** |
| Full cache reference | 0.84 (42/50) | — | — | — |

## Paired comparison

Paired bootstrap on the shared question IDs (10,000 resamples, 95% CI; seed 270903):

| Budget | SR-KV minus SnapKV | SR-KV minus centroid merge |
|---:|---:|---:|
| 10% | +0.10 [+0.02, +0.20] | +0.10 [+0.02, +0.18] |
| 15% | +0.08 [-0.02, +0.20] | +0.12 [+0.04, +0.22] |

## Interpretation and limits

SR-KV ranks first by observed accuracy at both tested budgets. The paired intervals support an advantage over both methods at 10%; at 15%, they support an advantage over centroid merge but not SnapKV. The preregistration defines centroid merge versus SnapKV as the primary H3a comparison and SR-KV versus SnapKV as secondary, so this result is a secondary SR-KV finding rather than a preregistered primary success. Full-cache accuracy is 84%, so the task/run also has substantial headroom and errors. This is a narrow, mechanism-targeted synthetic benchmark; it does not establish broad superiority or a 30%/40% result.

## Source files

- Protocol: `PREREGISTRATION.md`, H3a and E3 sections.
- Compressed per-question records: `results/phase8_gist_attr_qwen2.5-1.5b.jsonl`.
- Compressed run summary: `results/phase8_gist_attr_qwen2.5-1.5b.json`.
- Full-cache reference records and summary: `results/phase8_gist_attr_full_qwen2.5-1.5b.jsonl` and `results/phase8_gist_attr_full_qwen2.5-1.5b.json`.
