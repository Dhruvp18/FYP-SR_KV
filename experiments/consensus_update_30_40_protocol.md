# Consensus-update benchmark at 30% and 40% cache, version 1

Frozen before GPU execution: 2026-10-13. This is a separate exploratory
benchmark. It does not modify earlier conversation results, Phase 8, or the
rejected `sanity_v1_rejected_decoy` run.

## Question and hypothesis

Does SR-KV's recency-plus-clustering cache retain the current delivery
destination more accurately than recency-only when the corrected destination
is confirmed multiple times? The dataset has three fixed arms: one, three, or
five varied confirmations. The primary comparison is paired SR-KV minus
`recency_hard_evict` accuracy by arm at both cache budgets. The preregistered
mechanistic prediction is: the one-confirmation control includes zero; the
three- and five-confirmation arms favor SR-KV; and the five-confirmation
effect is larger than the three-confirmation effect. This must hold at both
budgets to support the mechanism claim.

All six compressed methods are reported. Per-cell ranks are descriptive; a
first-place result is reported with its arm and budget and does not imply
general superiority. Full cache is the task-solvability reference, not part
of the compressed-method ranking. No data, wording, thresholds, seeds,
methods, or parameters will be changed after inspecting model answers.

## Frozen experiment

- Dataset generator: `eval.consensus_update`, unchanged from the corrected
  decoy wording. The earlier run with an override-claiming decoy remains
  rejected and excluded.
- Context: 4,096 tokens; Qwen2.5-1.5B-Instruct, fp16, greedy decoding.
- Cache budgets: 0.30 and 0.40 for every compressed method; full cache once.
- Methods: full, StreamingLLM, SnapKV, recency-only, centroid-only, and SR-KV.
- Arms: `consensus_n1`, `consensus_n3`, `consensus_n5`.
- Sanity: five samples, seed 261017. Continue only when full-cache accuracy
  is at least 0.90 overall and at least 0.80 in every arm; accounting must
  be complete and every compressed cache must meet its budget.
- Pilot: 50 samples, seed 261018. Each method receives the identical frozen
  sample in a given arm. The paired unit is `sample_idx`; bootstrap intervals
  use 10,000 paired resamples at 95% percentile coverage.
- Results are isolated in `results/consensus_update_30_40_v1/`.

This is a synthetic, deliberately mechanism-targeted task. A win supports
only the stated repeated-confirmation condition. A failed gate or a null,
mixed, or negative result is reported as such.

## Run

```powershell
python scripts/run_consensus_update_30_40_pipeline.py
```
