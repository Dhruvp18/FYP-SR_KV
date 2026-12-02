# 5. Results and Discussion

## 5.1 Experiment 1 Results

SR-KV was evaluated using Qwen2.5-1.5B-Instruct on a synthetic multiple-choice attribution task containing four scattered restatements of an entity-attribute relationship within an 8,192-token passage. Each method was evaluated on 50 questions per cache budget. The comparison included attention-only hard eviction, implemented as SnapKV within the unified framework, centroid merging without recency, and the complete SR-KV policy. The uncompressed full cache provided a reference.

Table 4. Attribution accuracy at 10% and 15% cache budgets.

| Method | 10% budget | 15% budget |
|---|---:|---:|
| SnapKV (unified) | 9/50 (18%) | 11/50 (22%) |
| Centroid merge | 9/50 (18%) | 9/50 (18%) |
| SR-KV | 14/50 (28%) | 15/50 (30%) |
| Full-cache reference | 42/50 (84%) | 42/50 (84%) |

The same full-cache reference is shown in both columns. Figure 3 presents the corresponding attribution accuracies.

![Attribution accuracy](Figure_3_attribution_accuracy.png)

Figure 3. Attribution accuracy at 10% and 15% cache budgets.

## 5.2 Experiment 2 Results

The streaming service-log experiment examined incident-state identification under a fixed capacity of 512 KV entries for compressed methods. The sanity stage contained four streams with three checkpoints each, yielding twelve answers per method and 72 records overall. Table 5(a) and Figure 4 report overall accuracy; Table 5(b) reports the scenario breakdown.

Table 5(a). Overall streaming sanity-stage accuracy.

| Method | Correct answers | Accuracy |
|---|---:|---:|
| Full cache | 6/12 | 50.0% |
| StreamingLLM | 3/12 | 25.0% |
| SnapKV (unified) | 3/12 | 25.0% |
| Recency-only eviction | 5/12 | 41.7% |
| Centroid merge | 4/12 | 33.3% |
| SR-KV | 5/12 | 41.7% |

![Streaming accuracy](Figure_4_streaming_accuracy.png)

Figure 4. Streaming sanity-test accuracy across KV-cache methods.

Table 5(b). Correct answers by streaming scenario (three checkpoints per scenario).

| Method | Handoff | Persistent | Recovery | Recurrence |
|---|---:|---:|---:|---:|
| Full cache | 1/3 | 1/3 | 1/3 | 3/3 |
| StreamingLLM | 0/3 | 0/3 | 1/3 | 2/3 |
| SnapKV (unified) | 0/3 | 0/3 | 1/3 | 2/3 |
| Recency-only eviction | 0/3 | 1/3 | 1/3 | 3/3 |
| Centroid merge | 0/3 | 0/3 | 2/3 | 2/3 |
| SR-KV | 0/3 | 1/3 | 1/3 | 3/3 |

The full-cache reference scored 6/12, below the predefined requirement of at least 10/12 correct answers. The planned main experiment therefore did not proceed; these results describe the sanity stage only.

## 5.3 Memory and Time

Table 6 reports maximum retained KV memory and mean ingestion and question-answering times recorded in the streaming diagnostic. All compressed methods used a fixed capacity of 512 entries.

Table 6. Retained KV memory and mean recorded times in Experiment 2.

| Method | Retained KV memory (MiB) | Ingestion (s) | Question answering (s) |
|---|---:|---:|---:|
| Full cache | 166.88 | 0.640 | 0.373 |
| StreamingLLM | 14.00 | 0.574 | 0.361 |
| SnapKV (unified) | 14.00 | 0.708 | 0.485 |
| Recency-only eviction | 14.00 | 0.733 | 0.466 |
| Centroid merge | 14.00 | 1.647 | 1.035 |
| SR-KV | 14.00 | 1.659 | 0.953 |

The compressed caches reduced maximum retained KV memory from approximately 167 MiB to 14 MiB, corresponding to a 91.6% reduction, or approximately twelvefold smaller retained state. This measurement excludes model weights and temporary allocations and does not represent an equivalent reduction in total GPU memory.

SR-KV took approximately 2.34 times as long as SnapKV for ingestion and 1.96 times as long for question answering. Centroid merge took approximately 2.33 and 2.13 times as long, respectively. Thus, both merging policies incurred roughly twice the measured time of SnapKV in this diagnostic. Figure 5 shows the recorded times in seconds.

![Timing chart](Figure_5_timing.png)

Figure 5. Mean ingestion and question-answering times in the streaming diagnostic.

## 5.4 Discussion

SR-KV achieved the highest observed compressed accuracy in Experiment 1, with 14/50 and 15/50 correct answers at the 10% and 15% budgets. In Experiment 2, it tied recency-only eviction at 5/12 correct answers and exceeded the other compressed methods. These outcomes indicate a task-specific accuracy benefit, rather than proving that SR-KV universally retains the most information.

Paired bootstrap analysis using 10,000 resamples gave a 95% confidence interval of +2 to +20 percentage points for SR-KV relative to SnapKV at the 10% attribution budget. At 15%, the interval was -2 to +20 points and included zero. Against centroid merge, the corresponding intervals were +2 to +18 and +4 to +22 points. The supported 10% SR-KV advantage is a secondary finding; it does not establish success of the preregistered primary comparison between centroid merge and SnapKV. Absolute accuracy remained low at 28-30%, compared with 84% for full cache.

Recency provides a plausible explanation for some streaming outcomes. Recent ERROR and RECOVERY entries may receive higher scores, influencing which tokens remain individually represented and which enter the merge pool. However, the identical SR-KV and recency-only scenario scores do not demonstrate an additional merging benefit. Token-level tracing would be needed to establish which retained entries caused particular answers.

Centroid merge showed mixed results: it tied SnapKV at 10% and trailed it at 15% in Experiment 1, but exceeded it in Experiment 2. A possible explanation is that averaging older and newer states can blur an entity-attribute relationship while preserving a partial trace of earlier errors. This remains a hypothesis rather than a verified causal explanation. The scenario breakdown is also mixed: centroid merge answered more recovery checkpoints correctly than SR-KV, but fewer persistent and recurrence checkpoints.

In Experiment 1, the passage cache was compressed before the question was appended. SnapKV's observation window therefore came from the end of the passage rather than the later question. Initial selection was not conditioned on that question, which helps explain why passage-attention scores may fail to preserve the subsequently requested fact. This constraint also applies to the other policies' initial attention scores.

The 50% full-cache score in Experiment 2 shows a substantial limitation in the model-task setup even without compression; it does not establish a 50% ceiling or isolate model size as the sole cause. The failed solvability gate prevents a validated ranking for incident monitoring. Full cache remains a necessary reference, although its retained state grows with sequence length and can become impractical for long streams.

Relative to the survey's design expectations, bounded retained memory was demonstrated, and the combined SR-KV policy provided a narrow attribution advantage. However, centroid merging alone did not consistently improve accuracy, the positional strategy was not established as superior, and clustering introduced a measurable runtime cost. The results therefore support a conditional memory-quality-time trade-off rather than a general superiority claim.

## 5.5 Limitations

These two experiments used one small language model, synthetic tasks and modest sample sizes. Experiment 1 tested only two cache budgets with 50 questions per cell; Experiment 2 contained only four independent streams, with three correlated checkpoints per stream. Its failed full-cache solvability gate prevents conclusions about reliable application performance.

Grouped-query attention already reduces the model's KV-head count and cache footprint. The observed absolute reduction, approximately 153 MiB of retained KV state, should therefore be distinguished from total-device memory savings and from results expected for other architectures or larger models.

Clustering and centroid construction were evaluated in a research prototype rather than an optimized production implementation. The recorded timing ratios characterize this implementation and harness, not an unavoidable cost of all merging methods. Likewise, these experiments did not directly establish the internal cause of individual correct or incorrect answers.

RoPE-strategy ablations and perplexity evaluations exist in the broader project but are outside the two experiments presented here. The earlier RoPE study did not identify a statistically distinguished position strategy. Broader claims require fresh held-out tasks, reliable uncompressed references, additional model sizes and deployment-oriented timing evaluation.
