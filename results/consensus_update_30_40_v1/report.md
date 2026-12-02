# Consensus-update cache benchmark: 30% and 40%

## Result

SR-KV did **not** rank strictly first in any of the six compressed-method
cells. It tied for first in three cells because several methods reached 100%:
30%/five confirmations, 40%/three confirmations, and 40%/five confirmations.
In those tied cells SR-KV did not outperform the other methods.

| Method | 30% n=1 | 30% n=3 | 30% n=5 | 40% n=1 | 40% n=3 | 40% n=5 |
|---|---:|---:|---:|---:|---:|---:|
| StreamingLLM | 8% | 100% | 100% | 100% | 100% | 100% |
| SnapKV | 84% | 92% | 98% | 90% | 100% | 100% |
| Recency-only | 46% | 96% | 100% | 78% | 100% | 100% |
| Centroid-only | 84% | 98% | 100% | 90% | 100% | 100% |
| **SR-KV** | **40%** | **94%** | **100%** | **62%** | **100%** | **100%** |

Full-cache accuracy was 100% in all three arms. Every compressed condition
was run on the same 50 pilot samples per arm and budget.

## Paired SR-KV minus recency-only

| Budget | Arm | Difference | 95% paired CI |
|---|---|---:|---:|
| 30% | n=1 | -6 pp | [-14, +2] pp |
| 30% | n=3 | -2 pp | [-6, 0] pp |
| 30% | n=5 | 0 pp | [0, 0] pp |
| 40% | n=1 | -16 pp | [-30, -4] pp |
| 40% | n=3 | 0 pp | [0, 0] pp |
| 40% | n=5 | 0 pp | [0, 0] pp |

The preregistered mechanism criterion was **not supported**: SR-KV did not
beat recency-only at n=3 or n=5 at either budget. The 100% cells are ties,
not wins.

## Protocol and integrity

- The five-sample sanity set passed: full cache scored 15/15 overall, with
  5/5 in each arm. All 165 sanity records passed cache-accounting checks.
- The pilot contains 1,650 answers across 33 cells (50 answers per cell).
- Local audit confirmed identical paired contexts, valid cache accounting,
  and compressed caches within their stated token budgets.
- Runtime: Tesla T4, Qwen2.5-1.5B-Instruct, fp16, greedy decoding.
- This is a synthetic, mechanism-targeted task. The result applies to this
  task and does not establish general cache-method superiority.
- The raw records are unchanged. The Kaggle analysis used the old budget
  constants for its verdict loop; `pilot_analysis.json` was regenerated
  locally with the frozen 30%/40% budgets. The original Kaggle analysis is
  preserved as `pilot_analysis_kaggle.json`; details are in
  `analysis_correction.json`.

See `consensus_update_30_40_protocol.md` for the frozen design and
`execution_status.json` for run hashes and completion details.
