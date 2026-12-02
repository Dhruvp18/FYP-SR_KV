"""Page-specific manuscript for the SR-KV final project report."""
PAGES = {}
def add(n,title,text,figure=None,table=None,source=None):
    PAGES[n]=dict(title=title,text=text.strip(),figure=figure,table=table,source=source)

add(2,'1.1 Introduction', '''Large language models generate a response one token at a time. Each transformer layer projects the current representation into queries, keys and values. Attention compares a query with earlier keys and combines the corresponding values. Saving the earlier keys and values avoids repeating their projections during every decoding step. This saved state is the key-value cache, usually abbreviated to KV cache.

The optimization has a direct cost: every additional token creates state in every layer. Longer conversations, document collections and continuous streams therefore increase memory consumption even when the model weights remain unchanged. Serving multiple independent requests multiplies this state. A model that fits on a GPU can still exhaust the available memory when its context grows.

This project studies training-free cache management through SR-KV, a summarise-and-retain policy. Important entries remain individually accessible, while selected lower-scoring entries are combined into centroid vectors. A recency term influences selection, and explicit position conventions determine how merged keys participate in rotary positional embeddings. These operations change the inference cache without retraining the language model.

We investigate whether this additional computation preserves useful context at a fixed cache budget. Our answer is conditional. The implementation provides bounded retained state and controlled ablations, but measured accuracy depends strongly on the task and budget. Some synthetic attribution and conversation comparisons favour SR-KV; several retrieval and consensus comparisons do not. The project therefore contributes an implemented framework and an evidence-based account of its trade-offs, rather than a claim that merging is universally superior. [1-3]''')
add(3,'1.2 Background and motivation', '''The distinction between model parameters and request state is essential to understanding the problem. Parameters encode information learned during training and are shared by requests using the same loaded model. A KV cache records intermediate representations for one particular input and its generated continuation. Deleting a request's cache does not alter the model weights, but it changes the information available to subsequent attention operations.

In a long conversation, useful evidence can occur far from the current question. A customer may state a restriction early and give a new request much later. A log stream may contain an unresolved error followed by many harmless events. A fixed recent window retains the continuation but may lose the older condition that determines the correct answer. Conversely, retaining every old entry is expensive when most entries have little influence on a particular continuation.

The motivation for SR-KV is to preserve a partial representation of the discarded region. Similar keys are grouped and represented by a weighted key and value. This is a numerical summary inside attention, not a natural-language summary. It cannot promise to preserve names, exact numbers or logical relations that disappear through averaging.

The engineering challenge is consequently broader than shrinking tensors. The policy must select entries cheaply, maintain a valid causal mask, preserve consistent cache lengths across layers, assign positions to synthetic entries and measure its own overhead. These requirements guide the architecture described in Chapter 3 and the implementation in Chapter 4. They also explain why a memory reduction alone is insufficient evidence of a better inference system. [1,3]''')
add(4,'1.3 The cache memory problem', '''For a conventional key-value representation, retained tensor storage can be estimated from the number of layers L, batch size B, KV heads Hkv, entries T, head dimension D and bytes per element s. Both keys and values must be counted. The expression below measures stored tensor elements in bytes; metadata, temporary tensors, allocator reservations and model weights are additional costs.

Mkv = 2 × L × B × Hkv × T × D × s

For a fixed model, batch size and dtype, this quantity grows linearly with T. Grouped-query attention changes Hkv and therefore changes the coefficient. A formula expressed only with the model hidden dimension can overestimate grouped-query cache storage if it assumes that every query head owns a separate KV head. The report uses the actual KV-head count when discussing measured cache sizes.

A token budget limits the retained entry count rather than the entire GPU footprint. During prefill, attention and compression may briefly allocate larger tensors. Clustering also requires assignments and centroid working state. Consequently, keeping 10% of the reference cache does not imply a 90% reduction in peak device memory or a tenfold speedup.

The incident-stream diagnostic illustrates the distinction: retained compressed KV storage was 14 MiB, while the full reference reached approximately 166.88 MiB. Those values describe cache tensors for that run. They do not describe total application memory, and the run failed its task-solvability gate. Chapter 4 reports the memory observation alongside that limitation rather than treating it as application validation. [3]''')
add(5,'1.4 Previous approaches and present challenge', '''Existing strategies make different choices about which part of the cache representation to reduce. Hard eviction removes complete entries. Quantization stores entries at lower numerical precision. Merging replaces multiple states with fewer representative states. Adaptive allocation varies the available capacity across layers or heads. These choices can sometimes be combined, but they impose different correctness and implementation requirements.

StreamingLLM provides a simple structural baseline: preserve initial attention-sink entries and a recent window. Attention-based selection, including SnapKV-style selection, attempts to preserve influential older entries as well. The advantage is direct access to retained states without centroid approximation. The cost is irreversible loss of the removed entries unless the original text is recomputed or maintained elsewhere.

Merging creates another trade-off. It retains aggregate information from more source states but spends part of the fixed budget on synthetic representatives. Each representative replaces an individual slot that could otherwise hold an exact state. Whether that exchange helps depends on redundancy, query relevance and the information required by the task.

Our approach uses a shared scored-cache implementation to make these alternatives comparable. Turning clustering off produces hard eviction; turning recency off removes the temporal prior. The reference-adapted methods are described as SnapKV-style and StreamingLLM-style implementations where appropriate. They should not be interpreted as reproducing every optimization or benchmark claim from the original systems. The shared implementation isolates the local mechanisms being tested, which is the purpose of the ablations. [1,3-6]''')
add(6,'1.5 Problem statement', '''The problem is to manage the KV cache of a decoder-only language model under a fixed retained-entry budget while preserving task-relevant context. The policy must operate without updating model weights. It must remain compatible with generation and must expose measurements that distinguish retained state, answer quality and computational overhead.

Three research questions define the project. First, does replacing discarded entries with centroid summaries improve performance relative to hard eviction when both policies use the same scoring and capacity? Second, does an explicit recency term help tasks with current-state information without causing unacceptable loss of older evidence? Third, does the position assigned to a merged key measurably affect downstream quality under a controlled comparison?

These questions require separate baselines. Comparing full SR-KV only with a recent window would mix attention scoring, recency and clustering. We therefore include attention-only hard eviction, centroid merge without recency, recency-weighted hard eviction, and the full recency-plus-clustering policy. Full cache provides a task-solvability reference. Structural streaming remains a separate reference because it does not use the same scoring mechanism.

The success condition is not defined as producing the highest number in any available table. A mechanism claim requires the relevant paired comparison, the correct sample unit and an experiment that the uncompressed model can solve. Failed sanity gates, ties, uncertain effects and negative outcomes remain part of the final analysis. This formulation makes the project useful even when its initial hypothesis receives limited empirical support. [1,3]''')
add(7,'1.6 Objectives and scope', '''The first objective is to implement a memory-bounded cache with explicit bookkeeping. The implementation records retained entries, merged representatives, source weights and positions so that compression can be audited. Every scored condition must use compatible tensor shapes and the same budget calculation.

The second objective is to combine a trailing observation-window attention signal with an exponential recency term. The attention signal estimates relevance using a limited set of recent queries. The recency term is a configurable prior, not a guarantee of importance. Its coefficient and decay rate must be reported because they affect which older entries survive.

The third objective is to evaluate centroid merging and rotary position assignment. Keys assigned to a cluster are aligned to a representative position before aggregation; values are aggregated with the corresponding weights. Earliest, latest and attention-weighted position conventions are compared under the same experiment. The chosen default must be distinguished from a statistically demonstrated winner.

The final objective is reproducible evaluation. The repository contains task builders, resumable record writing, analysis scripts and frozen protocols. The report covers implemented cache behavior and saved experiments, including long-context retrieval, conversation state, attribution and current-state diagnostics. It does not claim validation for production incident response, arbitrary model families or all possible context lengths.

The published survey establishes the literature and proposed design. The later source code and saved records establish implementation and experimental outcomes. Keeping those stages separate prevents a design proposal from being mistaken for an empirical result. [1-3]''')
add(8,'1.7 Contributions and report organization', '''The principal software contribution is a unified cache class whose switches isolate recency and clustering. This reduces the risk that an ablation measures incidental differences between separate implementations. A common evaluation path records both answer metrics and cache statistics, while resumable JSONL output supports interrupted GPU runs.

The methodological contribution is explicit treatment of the position assigned to merged keys. Rather than assuming that a centroid has an obvious location, the project implements competing conventions and records the evidence used to choose a default. The broader study also tests whether observations from exact retrieval transfer to distributed attribution and conversation-state tasks.

The empirical contribution is a bounded conclusion. The 10% attribution setting provides a narrow secondary advantage over the two reported scored baselines. Conversation pilots show gains over recency-only at some budgets but generally stronger SnapKV accuracy. The consensus-update experiment does not support its mechanism prediction. Several practical tasks stop when the full-cache reference cannot meet a predefined solvability threshold.

Chapter 2 develops the relevant transformer theory and literature. Chapter 3 specifies requirements, architecture, data flow, diagrams and the experiment design. Chapter 4 explains the implementation, presents code extracts and compares saved results. Chapter 5 discusses conclusions, limitations and future work. References identify the supplied publications and repository evidence. The appendix reproduces the team's eight-page published survey with its original attribution and publication details.

Together, these contributions make SR-KV a testable research framework. The value lies in showing exactly what each mechanism does and where the evidence supports using it, including the conditions in which additional compression machinery fails to improve accuracy. [1-3]''')

add(10,'2.1 Transformer inference and cached state', '''A transformer layer converts a token representation into query, key and value vectors. For a query matrix Q and cached matrices K and V, scaled dot-product attention forms scores from QKᵀ, applies a causal constraint and normalizes them with softmax. The resulting distribution weights V to produce an output representation. The causal constraint prevents a token from using future input positions.

Attention(Q, K, V) = softmax(QKᵀ / √D + causal mask) V

During prefill, the model processes the input context. During autoregressive decoding, it typically processes one new token at a time against the saved cache. Retaining historical K and V avoids recomputing their projections. It does not make the attention operation independent of context length: a new query still interacts with the retained keys and values.

Cache compression changes the state that later queries can access. Removing an entry eliminates one direct attention target; merging changes the target and its value content. Because later layers and later tokens depend on these outputs, small local approximations can affect subsequent generation. The impact cannot be established from a tensor-size calculation alone.

The SR-KV implementation compresses after an attention operation has access to the relevant queries. That timing is central to query-aware scoring. It also means that a retained cache budget is not necessarily the maximum transient length seen during a forward pass. Both logical accounting and runtime measurements are required to characterize the system accurately. [1,3]''')
add(11,'2.2 Prefill and decoding workloads', '''Prefill and decoding place different demands on the inference system. A long prefill can require substantial temporary attention workspace. Single-token decoding repeatedly reads the saved state. An optimization that reduces the retained cache may improve the latter while introducing work during the former. Conversely, a cheap prefill selection rule may become expensive if repeated after every generated token.

The project uses observation-window scoring to avoid a full sequence-by-sequence attention map for importance estimation. Only a trailing set of query states participates in scoring historical keys. With a fixed window W and T retained candidates, the scoring interaction has a W by T structure rather than a T by T structure. This observation concerns the scoring component; it does not remove all attention computation from the language model.

The experiment boundary also matters. In delayed-question tasks, the passage is ingested and compressed before the final question arrives. This tests whether the cache retains evidence without access to a future question. In other settings, a question may already be present in the prompt. Scores from these two protocols answer different questions and should not be combined without qualification.

Latency is therefore reported in the units produced by the actual harness: mean answer time, compression time, or ingestion and probe time. These are different measurements. End-to-end deployment throughput would additionally require controlled batching, warmup, concurrency and hardware measurements beyond the experiments documented here. The implementation supplies useful components for such a study without claiming that the study has already been completed. [2,3]''')
add(12,'2.3 Taxonomy of cache management', '''The team's survey organizes post-hoc cache optimization into four broad families. Hard eviction selects a subset of entries and removes the rest. Merging reduces entry count by constructing representatives. Quantization and low-rank methods reduce numerical storage or representation size. Adaptive allocation redistributes capacity among layers or heads. The taxonomy describes the primary mechanism rather than mutually exclusive categories.

The comparison below separates these mechanisms by what they change. SR-KV primarily modifies the token-entry dimension. It retains normal-precision representatives in the evaluated configuration and keeps a uniform cache length across layers and heads. Consequently, it should not inherit the compression ratios or kernels reported for quantized or head-adaptive systems.

An important distinction is whether a method requires retraining or learned allocation. SR-KV operates after model loading without gradient updates. That property supports experimentation on existing checkpoints, but it does not imply that every runtime cost is small. Clustering, query capture, sorting and position correction remain additional operations.

This taxonomy motivates a focused comparison. The project directly studies structural retention, attention selection, recency and centroid merging. Other families provide context and possible future combinations. Their reported advantages in the literature are not experimental results of this repository. [1]''',table=('Cache optimization families',['Family','Primary change','Main trade-off'],[['Eviction','Remove entries','Exact retained states; lost history'],['Merging','Combine entries','Aggregate information; approximation'],['Quantization','Reduce precision','Smaller values; numerical error'],['Adaptive allocation','Redistribute slots','Better targeting; irregular storage']]))
add(13,'2.4 Attention sinks and StreamingLLM', '''StreamingLLM motivates retaining a small set of initial tokens alongside a sliding window of recent tokens. The initial entries can attract substantial attention even when their semantic content is not the immediate subject of the continuation. Preserving these attention sinks stabilizes a streaming cache more effectively than blindly retaining only the newest entries. [4]

The policy is structural. It does not ask whether an older middle token contains the answer to a later question. Once that token leaves the window, its direct state is removed. This makes the baseline particularly useful for exposing tasks that require both old constraints and recent requests.

The repository implements a reference-adapted sink-plus-window cache as a separate class. It shares the evaluation harness with the scored methods but does not share their importance calculation. Treating the streaming rule as another setting of an attention-score coefficient would obscure its different selection mechanism.

The presentation uses full cache and StreamingLLM as reference points. This is appropriate when interpreted carefully: full cache measures the model's ability to solve the task with complete retained context, while StreamingLLM measures what a cheap structural rule preserves. Neither establishes a universal bound on downstream quality. A compressed method can occasionally change an answer favourably, and full cache can fail the task for reasons unrelated to compression.

The conversation pilots illustrate the limitation of a recent window. Current requests can remain available while older constraints disappear. The appropriate conclusion is that this retention rule is poorly matched to those older-evidence questions under the tested budgets, rather than that streaming retention is ineffective for every workload. [2-4]''')
add(14,'2.5 Heavy hitters and persistent importance', '''Attention-based eviction begins from the observation that the influence of cached entries is uneven. Some entries receive more attention than others and may remain influential across multiple generation steps. H2O uses heavy-hitter information to guide retention, while Scissorhands studies persistence of importance. These approaches motivate preserving selected older states instead of retaining history only by age. [5,7]

Historical importance is nevertheless an estimate. A low-attention state can become necessary when a later question changes the topic. A high-attention state may serve structural normalization rather than carrying the answer. A cache policy therefore cannot equate an attention score with semantic truth or future usefulness in all contexts.

Collecting importance also has a cost. Tracking broad attention information during a long prefill can be expensive. The SR-KV project avoids materializing a full square attention matrix for its scoring component. This is an implementation choice motivated by the intended 16 GB GPU setting; it should not be generalized into a claim about every possible implementation of heavy-hitter policies.

The project's literature review uses these systems to define the design space, but they are not all direct baselines in the saved experiments. The direct attention-selection baseline is the repository's SnapKV-style implementation. This separation matters because a review of an algorithm and a measured reproduction are different forms of evidence. A fair final comparison names the exact local method and configuration associated with each recorded answer. [1,3]''')
add(15,'2.6 SnapKV style observation scoring', '''SnapKV motivates estimating influential prompt entries from a trailing observation window. Recent query states effectively vote for earlier keys, and pooled scores encourage retaining useful local neighborhoods. This supplies an importance estimate without requiring every prompt query to score every historical key for cache selection. [6]

In the project, the scoring utilities compute attention scores over saved observation queries, pool the candidate scores and optionally normalize them. Protected sinks and the newest window are handled separately. The remaining budget is assigned to selected historical entries and, when enabled, centroid slots.

The independent SnapKV-style baseline provides an implementation reference. The unified scored class with both recency and clustering disabled is expected to retain the same token set under the corresponding configuration. This agreement is useful because subsequent ablations change one mechanism within the shared class instead of comparing unrelated implementations.

Attention-only selection is a demanding baseline for SR-KV. At a fixed budget, adding centroids reduces the capacity available for exact selected entries. A gain from summarizing the remainder must compensate for that lost exact capacity and for the time spent clustering. The later conversation results show why this baseline cannot be omitted: SR-KV can improve on recency-only while still remaining below attention-only selection.

The report uses the identifier snapkv_unified for the shared-class attention-only condition when discussing saved records. This identifier is a local experimental label and does not imply that all optimizations from the original SnapKV publication are present. [1,3,6]''')
add(16,'2.7 Recency as an importance prior', '''Recency assigns greater importance to states nearer the current sequence position. It can be helpful when the task concerns the latest request or an updated condition. It can be harmful when the answer depends on an older fact placed uniformly throughout a long passage. The same mathematical prior can therefore help one benchmark and damage another.

The SR-KV score combines an attention term aᵢ with an exponential age term. With current position t and cached position pᵢ, the recency contribution is exp minus lambda times t minus pᵢ. Alpha controls the attention contribution, beta controls the recency contribution, and lambda controls how quickly the temporal preference decays.

importanceᵢ = α × aᵢ + β × exp(−λ × (t − pᵢ))

The terms must be scaled consistently. An unnormalized attention distribution and a bounded decay signal can have very different ranges. The scoring configuration therefore includes normalization options, and the alpha-beta choice is recorded with experiments rather than treated as an irrelevant implementation detail.

The Phase 6 sweep found that beta equal to zero was strongest on the measured retrieval task. However, that setting removes the mechanism being studied and makes the recency-enabled condition rank-equivalent to the no-recency condition. The repository consequently retains a nonzero recency default and explains the design decision. This does not turn the retained default into the numerical optimum for retrieval; it keeps the ablation scientifically interpretable. [3]''')
add(17,'2.8 Why merge discarded states', '''Hard eviction makes a binary decision: an entry remains exact or disappears. A merging policy introduces a third possibility by retaining an aggregate representation. If discarded states contain redundant information, one representative may preserve enough of that information for a future query to benefit. The idea is attractive for passages with repeated descriptions or several restatements of one fact.

A centroid is not equivalent to a compressed text document. It is an average in the model's representation space. Opposing or unrelated values can interfere, and an identifier may not survive averaging. A future query may also assign the centroid an attention weight that differs substantially from the sum of weights it would assign to the original entries.

The fixed-budget comparison is especially important. A merging method uses some slots for centroids, leaving fewer slots for individual entries. Comparing it with an eviction method that has fewer total slots would confound representation strategy with capacity. The shared implementation fixes the total budget so that centroids must justify their space.

The strongest mechanism test compares centroid merge without recency against attention-only hard eviction. Both use the same attention scores; clustering is the principal switch. Comparing full SR-KV against hard eviction instead would mix the effect of merging with the effect of recency.

This logic explains the negative findings as well as the positive ones. A neutral result does not prove that the code failed to merge states. It can mean that the retained aggregate information did not help the chosen metric enough to offset lost exact entries or approximation error. [1,3]''')
add(18,'2.9 Centroid based compression', '''The project's clustering component groups candidate keys using similarity and forms weighted representatives. Spherical k-means uses normalized directions to define assignments, which is consistent with cosine-based similarity. A fixed cluster count is used so that every layer and head produces the same number of retained slots.

For a cluster C with weights wᵢ, a representative value is the weighted sum of member values divided by the total member weight. The representative key requires an additional positional alignment step when the stored keys already contain rotary transformations. Source weights also allow a previously merged slot to represent more than one original entry.

vC = sum over C of wᵢ vᵢ divided by sum over C of wᵢ

Empty clusters require explicit handling. Simply dropping an empty cluster would change cache length in a data-dependent way. That can break downstream assumptions about masks and sequence dimensions. The clustering routine therefore enforces an exact output count rather than relying on the number of nonempty groups produced by an unconstrained procedure.

Repeated merging introduces another approximation. A centroid from an earlier step can be merged again, carrying accumulated weight and its representative position. Repeated compression is therefore a stateful process, not a sequence of independent averages over untouched tokens. The implementation tracks summary flags and weights so that these operations can be inspected.

The report treats the centroid as a partial semantic trace. Its existence proves that some aggregate state remains; it does not prove that all source information or every future answer remains recoverable. Those claims require task-level evaluation. [1,3,8]''')
add(19,'2.10 Related merging strategies', '''The survey discusses several approaches that preserve information from entries selected for reduction. CaM transfers information into retained states. D2O combines adaptive operations with similarity-based merging. LOOK-M addresses multimodal long-context inputs, and MiniCache explores compression across the depth dimension. CentroidKV is closely related to clustering-based cache reduction. [8-12]

These systems demonstrate that merging can be applied at different levels. Combining nearby layers is not the same operation as clustering entries within a head. A multimodal method may exploit redundancy between image-related and text-related states that does not exist in an essay-only benchmark. Reported results from those settings should not be attributed to SR-KV.

The team's design focuses on an interpretable local combination: observation-window selection, optional recency, centroid representatives and explicit rotary position conventions. It leaves other axes unchanged where possible. This narrower scope supports ablation, although it also limits the set of engineering optimizations available in the prototype.

The literature therefore provides motivation and alternatives rather than a numerical leaderboard for this report. A fair comparison across merging methods would require matched checkpoints, tasks, context lengths, budgets, precision, generation settings and resource accounting. The current repository directly measures its own conditions and reference-adapted baselines.

The research gap is framed as an implementation and evaluation question. Can this particular combination retain useful information cheaply enough, and can the positional choice be tested explicitly? The answer must come from the saved experiments, not from assuming that all techniques described as semantic compression have equivalent behavior. [1,3]''')
add(20,'2.11 Quantization and low rank reduction', '''Quantization reduces the number of bits used to represent numerical values. Unlike entry eviction, it can retain a state for every position while approximating each state numerically. KIVI, GEAR and KVQuant illustrate different treatments of precision, outliers and reconstruction error in the surveyed literature. [13-15]

The numerical structure of keys and values can differ. A method may therefore quantize channels and token dimensions differently or preserve a recent residual region at higher precision. These choices affect both storage and the kernels needed to read the cache efficiently.

Low-rank correction or compact representations provide another way to reduce storage. Their benefit depends on the rank and error structure of the state being approximated. A small theoretical representation does not guarantee a fast implementation if reconstruction or data movement dominates the generation path.

The SR-KV experiments primarily reduce entry count. A lower-bit model-loading fallback, where used for a feasibility test, is not evidence that the project's cache itself implements a particular quantization algorithm. Weight precision, cache precision and tensor count must be recorded independently.

Combining quantization with centroid merging is a possible extension. The combination would introduce two error sources: aggregation across entries and numerical approximation within entries. It would require a factorial comparison to determine whether the mechanisms complement one another. The present report does not assume that their memory reductions or accuracy effects multiply without interaction. [1,3]''')
add(21,'2.12 Architectural and adaptive reductions', '''Grouped-query attention reduces the number of distinct KV heads relative to query heads. Several query heads share each KV representation. This changes the base memory coefficient before any runtime eviction or merging is applied. Multi-head latent attention likewise changes the underlying representation rather than merely selecting fewer historical entries. [16,17]

Adaptive allocation asks a different question: given a total capacity, how should it be distributed across layers or heads? PyramidKV and PyramidInfer motivate nonuniform layer allocations. Ada-KV and DuoAttention study finer differences in head requirements, while learned-budget approaches extend this idea further. [18-21]

The project intentionally uses uniform retained lengths for its scored conditions. Uniformity simplifies compatibility with the selected attention path and makes the bookkeeping law easy to audit. It also prevents adaptive allocation from confounding the recency and clustering comparison.

A uniform policy may leave potential efficiency unused. Some layers or heads may need more exact historical entries than others. However, adding nonuniform budgets would require changes to masks, layout, statistics and the fairness definition of a shared budget. This is a substantive extension rather than a one-line tuning improvement.

Architectural sharing, adaptive capacity and entry compression address related but distinct sources of memory use. The report compares them conceptually while limiting experimental claims to the methods actually run. This keeps the literature review broad enough to explain the field and the implementation study narrow enough to remain reproducible. [1,3]''')
add(22,'2.13 Rotary positional embeddings', '''Rotary positional embeddings encode position through rotations of query and key components. For a key at position p, its stored representation can be expressed as a position-dependent rotation R p applied to an unrotated vector. The relative rotation between query and key contributes to their attention interaction. [22]

For an ordinary cache entry, the position is inherited from a real token. A centroid can represent source states from several distant positions. Assigning it one position compresses both content and spatial information. No single representative index can preserve every original relative distance to every future query.

Directly averaging already-rotated keys mixes different coordinate frames. The project's approach instead aligns member keys to a chosen representative position before taking the weighted average. The rotation-by-delta identity allows the stored key at p to be moved to target pC through a rotation corresponding to pC minus p.

k aligned at pC = R(pC − p) × k stored at p

This operation addresses a concrete representation inconsistency, but it does not make merging lossless. The centroid still replaces several distinct vectors and positions with one. A correct delta rotation and a beneficial downstream position convention are separate questions.

The distinction shapes validation. Unit tests can check rotation identities and norm behavior. Only experiments can establish whether earliest, latest or attention-weighted positioning yields a measurable advantage for the evaluated tasks. The report presents both kinds of evidence without substituting one for the other. [1,3,22]''')
add(23,'2.14 Position conventions for merged keys', '''The earliest-position convention anchors a cluster at its oldest source position. The latest-position convention anchors it at its newest source position. The attention-weighted convention derives a representative location from member positions and weights. Each is a convention for a synthetic state rather than recovery of a uniquely correct original index.

Earliest anchoring can make a summary appear older than much of its content. Latest anchoring can make old content appear more recent. A weighted location can fall between real source positions. These differences can influence future rotary interactions and the age used by a recency score.

The project compares the conventions while holding the remaining configuration fixed. An initial high-budget setting reached a ceiling and therefore could not discriminate among them. A tighter setting provided more errors but still yielded very similar accuracies. The stored configuration records the weighted convention as a principled default, not an empirically superior mode.

This is an important reporting distinction. Choosing a default is necessary for subsequent runs even when the data do not identify a winner. A reasoned default can be frozen to prevent further opportunistic tuning. The freeze itself should not be described as proof that the selected mode won an experiment.

The positional study thus contributes an explicit method and a negative comparison. It establishes how centroids are aligned in the implemented system and documents that the tested conventions were not distinguished under the recorded conditions. Larger samples or different tasks may produce different evidence, but such outcomes remain future work. [3]''')
add(24,'2.15 Query awareness and causal validity', '''A score can depend on the queries available at compression time. If a future question is included before the cache is reduced, the policy can preferentially preserve evidence needed by that question. If the question arrives later, the policy must retain useful context based on the passage and its recent continuation. These are different experimental settings.

The attribution experiment highlighted in the presentation uses a delayed question. The passage is ingested, the cache is compressed, and the final question is appended afterward. This prevents the final question from directly steering passage selection. It does not prevent earlier passage queries from informing the observation-window score.

Causal masking is equally important. During a multi-token forward against a populated cache, a new query must see the correct historical prefix and only the allowed part of the new block. A missing or misaligned mask can silently change the task by hiding history or admitting future information.

The repository identified a mask-registry bug during an earlier Phase 8 run. Registering an attention implementation did not automatically register its corresponding mask construction. Invalid records were quarantined, and the integration was corrected. The issue demonstrates why zero execution errors are not enough to prove experimental validity.

The final analysis excludes explicitly quarantined records. It uses the saved protocols and valid output paths associated with the corrected integration. A document about cache quality must establish that later queries actually had access to the intended retained cache before interpreting their answers. [2,3]''')
add(25,'2.16 Benchmarks and task alignment', '''Exact retrieval tests ask whether the model can recover a specific fact from a long context. They provide clear scoring and can vary the depth of the relevant fact. However, they may favour exact token retention over averaged representatives, particularly when the answer is a name or number with little semantic redundancy.

LongBench tasks broaden the evaluation to question answering and summarization metrics. The repository records task-specific scores such as token-overlap F1 and ROUGE-L. These metrics measure different aspects of output quality and must retain their task labels. A value from one metric should not be read as an accuracy percentage for another task.

Distributional and multiple-choice tasks address additional questions. Perplexity measures predictive likelihood rather than exact surface-form reproduction. Gist attribution asks the model to identify an entity's assigned attribute from scattered restatements. Conversation pilots ask for both a current request and an earlier constraint. Consensus updates test whether repeated confirmations improve current-state retention.

Task choice can influence apparent success. A recency prior is poorly matched to uniformly positioned retrieval needles, while repeated recent confirmations may favour it. A benchmark designed around merging must still include meaningful baselines and a full-cache solvability check.

The report therefore interprets each result in its own protocol. It does not pool unrelated percentages into a single overall ranking. The central question is which information structure benefits from each cache mechanism, at what budget and computational cost. [1-3]''')
add(26,'2.17 Metrics and paired uncertainty', '''Accuracy is the fraction of valid questions answered correctly under the task's scoring rule. For conversation state, the analysis also reports current-request accuracy, old-constraint accuracy and the fraction of conversations with both answers correct. These quantities reveal different failure patterns even when overall answer accuracy is similar.

Paired comparisons use the same underlying samples for both methods. For each sample, the difference between method scores is computed; resampling the paired units estimates uncertainty in the mean difference. A confidence interval excluding zero in the predicted direction supports that comparison under the stated analysis, while an interval including zero leaves the direction uncertain.

The unit of resampling matters. Two answers from one conversation are related. The conversation pilots therefore report paired comparisons over conversations rather than pretending that every answer is independent. Incident probes from one stream are similarly related and should not be interpreted as a large independent sample merely because there are several checkpoints.

Rank and statistical support are distinct. The largest observed score can be called the highest observed score in that cell, but it is not automatically a significant advantage. A tie at 100% gives no evidence that one mechanism is better. A failed full-cache sanity gate restricts the interpretation further because the model has not demonstrated adequate task solvability.

These principles prevent narrow successes from becoming general claims. They are especially important when a project contains several exploratory tasks and repeated experiments. The report names the relevant task, sample size, budget and comparison whenever drawing a performance conclusion. [3]''')
add(27,'2.18 Literature comparison and research gap', '''The reviewed systems reveal a recurring tension between exact retention, aggregate retention and implementation cost. Structural windows are cheap but can forget old evidence. Attention selection preserves exact influential entries but removes the remainder. Merging retains a partial trace of that remainder while adding approximation and position handling. Precision and allocation methods attack other dimensions of the same resource problem.

SR-KV occupies the intersection of three local design choices: a cheap observation score, a temporal prior and a centroid representation. Its distinctive evaluation concern is to separate these choices and test position assignment explicitly. The framework does not need to claim that every individual ingredient is new in order to make the combination scientifically testable.

The comparison table summarizes the direct local conditions rather than borrowing performance figures from unrelated publications. The full two-switch design also includes recency-only hard eviction, which helps determine whether an SR-KV gain is attributable to summaries rather than to the temporal prior alone.

The resulting gap is empirical: does the combined policy improve a relevant task at the same retained capacity, and is any benefit worth its runtime cost? The following chapters answer that question with architecture, source extracts and saved records. [1,3]''',table=('Direct experimental conditions',['Condition','Recency','Centroids'],[['Attention hard eviction','Off','Off'],['Centroid merge','Off','On'],['Recency hard eviction','On','Off'],['SR-KV','On','On'],['Streaming reference','Structural window','None'],['Full reference','All entries retained','None']]))
add(28,'2.19 Chapter summary', '''The literature motivates reducing the KV cache because request state grows with context length. It also shows why cache management cannot be evaluated through memory alone. A policy decides which information remains available, how approximate that information becomes and what additional work generation must perform.

The theory establishes three implementation obligations for SR-KV. Importance scoring must be defined over the queries available at the stated boundary. Centroid formation must handle the positions already encoded in cached keys. The compressed representation must remain compatible with causal masking and cache-length assumptions throughout the model.

The evaluation obligations are equally specific. Hard eviction, recency-only and centroid-only controls are required to isolate the proposed mechanisms. Full cache must demonstrate sufficient ability on practical tasks before a compressed ranking is treated as application evidence. Statistical intervals and descriptive ranks must remain distinct.

The review also limits what can be concluded from the project. SR-KV is not a reproduction of every surveyed system, an implementation of low-bit KV quantization, or a proof that semantic information survives every merge. It is a training-free entry-compression framework with controlled switches and measurable behavior.

Chapter 3 turns these requirements into a concrete design. The architecture separates cache state, attention integration, scoring, clustering, rotary handling, task generation and analysis. That separation lets the implementation enforce its invariants and lets the experiments report a negative or mixed result without obscuring whether the underlying software operated correctly. [1,3]''')

add(30,'3.1 System overview', '''The system has two principal paths. The research path loads a model, constructs a task, attaches a cache policy, performs inference and writes records for analysis. A separate demonstration path exposes selected behavior through a backend and browser interface. Research conclusions are derived from saved evaluation records rather than from the presence of a user interface.

The model-loading layer centralizes supported checkpoints and precision choices. Cache construction selects either full retention, a structural streaming rule or a condition of the shared scored class. Attention integration supplies the queries needed for scoring and delegates normal attention to the selected backend.

The cache layer owns the retained keys, values and metadata. Scoring ranks the candidate region; clustering constructs representatives when enabled; rotary utilities align their keys to representative positions. The evaluation layer generates prompts and expected answers and applies task-specific metrics.

The output layer writes one record at a time so that work can resume after interruption. Analysis groups valid records by configuration, checks expected counts and computes comparisons. Frozen protocols specify when a pilot should stop before the expensive run begins.

This organization supports two forms of review. A developer can inspect whether the state transformation satisfies its invariants. A reviewer can trace a reported percentage to its dataset, raw answers and analysis. Both are necessary because correct tensor operations alone do not establish useful answers, while plausible answers alone do not establish a fair cache comparison. [3]''',figure='architecture')
add(31,'3.2 Functional requirements', '''The system shall accept a supported decoder-only checkpoint and a method identifier through a common evaluation entry point. Every scored condition shall use the same data preparation, decoding settings and output schema for a given experiment. Configuration overrides shall be explicit and preserved with the resulting record.

The cache shall retain no more than its configured entry budget after compression. It shall preserve protected sink and recent regions where the budget permits. The remaining capacity shall be allocated between exact selected entries and centroid representatives according to configuration. Hard-eviction conditions shall use the same selection logic without representatives.

The system shall capture observation queries before compression decisions require them. It shall maintain positions, weights and summary flags alongside the keys and values. It shall provide statistics sufficient to audit retained length, represented source mass and compression time.

The evaluation harness shall generate or load deterministic samples, preserve expected answers and score outputs with the metric appropriate to the task. It shall write incremental records and avoid silently duplicating completed samples during a resumed run.

The analysis shall distinguish execution failure, accounting failure, an incomplete result grid and a valid negative result. A task-solvability gate shall prevent a failed full-cache sanity test from being promoted to a successful application benchmark. These requirements make the software suitable for a controlled experimental report rather than merely for a visual demonstration. [3]''')
add(32,'3.3 Nonfunctional requirements', '''Reproducibility requires that a result can be linked to a model, configuration, task definition and saved sample. Seeds are necessary but are not a substitute for preserving actual generated contexts and answers. Where an archive is used for remote execution, its hash helps identify the exact source bundle.

Compatibility requires consistent retained dimensions and a valid attention mask. The implementation targets the cache and attention-interface APIs used by the repository's Transformers integration. A dependency change can alter those interfaces, so the report records the project requirement rather than implying compatibility with every library release.

Resource feasibility motivates the use of a 16 GB GPU class and observation-window scoring. Temporary allocation and clustering still require headroom. A memory-bounded retained cache must therefore be assessed alongside measured peak memory and wall-clock overhead.

Auditability requires readable records and explicit exclusions. Invalid mask diagnostics are separated from valid runs. Earlier rejected sanity data are preserved without being included in the accepted pilot. Corrected analysis output is distinguished from the original remote analysis when a budget-loop error is repaired.

Maintainability follows from separating cache mechanics from task-specific code. New tasks should use the same cache interface; new cache policies should not duplicate metric logic. These requirements reduce the chance that a future improvement changes several experimental factors at once and makes an apparent gain impossible to explain. [3]''')
add(33,'3.4 Use case model', '''The primary actor is a researcher configuring and executing a cache experiment. The actor selects a task, checkpoint, cache method and capacity, launches the run, monitors its progress and inspects the saved analysis. The model and GPU runtime are supporting systems rather than human actors.

Before launching a main pilot, the researcher freezes the protocol and runs a smaller sanity stage. The sanity stage checks that the model can solve the task with full cache and that compressed methods obey their budgets. A failed gate leads to a stopped experiment and a documented diagnosis, not to an automatic relaxation of the threshold.

During execution, the system writes incremental outputs. If the run stops, the researcher can resume the same configuration while preserving completed samples. Once the grid is complete, analysis produces method summaries and paired comparisons. Reviewing an unexpected result can involve inspecting raw generations and cache statistics.

The diagram below shows these interactions at the level of the research workflow. It does not represent deployment approval or a claim that the software independently diagnoses real incidents. The actor remains responsible for interpreting the evidence and choosing a new frozen experiment when a task or model must change.

This use case structure explains why configuration, execution, audit and interpretation are separate operations. A run can complete technically and still fail its scientific gate, as the later diagnostic examples demonstrate. [3]''',figure='usecase')
add(34,'3.5 Inference sequence', '''A run begins by resolving the effective configuration and loading the selected checkpoint. The harness constructs a cache object with the correct budget and method switches, then attaches the attention integration. Task preparation supplies an input context and expected answer under the chosen protocol.

During a forward pass, projected keys and values enter the cache. Attention consumes the available state under the causal mask. Observation queries are recorded, and the post-attention hook invokes compression when the retained state exceeds its budget. This ordering allows selection to use the queries from the attention operation that has just occurred.

Compression computes candidate scores, reserves the protected regions, selects exact entries and merges the remainder if clustering is active. Rotary alignment and metadata updates produce a coherent compressed state. Subsequent generation uses that state without changing the model weights.

The evaluator records the answer, metric, configuration and cache statistics. The record writer flushes progress incrementally. The analysis stage runs after the expected set is available and compares matched sample identifiers.

For delayed-question experiments, the sequence has an additional boundary between passage compression and question insertion. The diagram emphasizes this boundary because exposing the final question earlier would change the retention problem. The same cache algorithm can be valid in both protocols, but its results must retain the protocol label. [3]''',figure='sequence')
add(35,'3.6 Activity and stopping logic', '''The evaluation activity begins with protocol selection and sample construction. Configuration and accounting checks precede expensive execution. A sanity dataset then tests whether full retention provides an adequate task reference. The decision threshold is fixed before interpreting the pilot results.

If the sanity gate passes, the full pilot proceeds with the frozen settings. All methods receive matched contexts for each paired comparison. Record-level failures are counted explicitly. The expected result grid is checked before aggregate accuracy or confidence intervals are interpreted.

If the gate fails, the activity stops and preserves its diagnostics. This is the path followed by the incident-stream, daily-notes and semantic-corroboration sanity stages in the saved repository snapshot. Their outputs can reveal task difficulty or integration behavior, but they do not become evidence of general application performance.

The final decision concerns a hypothesis, not merely a process exit code. A complete run may produce a supported, unsupported or inconclusive mechanism claim. Ties and intervals containing zero remain valid outcomes. The consensus-update pilot completed its records yet did not support its predicted benefit from repeated confirmations.

This separation prevents pipeline success from being confused with research success. The software is expected to finish reliably and preserve evidence; the hypothesis is allowed to fail. A report that keeps both outcomes visible is more informative than a report that retains only favourable cells. [3]''',figure='activity')
add(36,'3.7 Component design', '''The cache base component owns common state and bookkeeping. The structural streaming cache implements sink-plus-window retention. The scored cache implements the factorial conditions using recency and clustering flags. An independent attention-only implementation provides a reference for retained-token agreement.

Scoring utilities compute observation attention, pooling, normalization and temporal decay. Clustering utilities perform exact-count grouping and weighted aggregation. Rotary utilities expose position modes and the rotation-by-delta operation. The attention patch connects these components to the loaded model's forward path.

The evaluation package contains task builders and metrics. A common memory and generation path reduces the risk that method-specific execution changes the comparison. Scripts handle remote packaging, completeness checks, analysis and figure generation.

The browser demonstration and backend sit outside the core research path. Their existence can support explanation and interactive inspection, but their behavior is not used to infer missing benchmark evidence. A visually working dashboard cannot validate a causal mask or establish a statistically meaningful advantage.

These boundaries make failures easier to diagnose. A wrong answer can be traced through task construction, retained state, attention integration and scoring. A cache-length error can be localized without changing the task metric. A reporting error can be corrected from unchanged raw records, as occurred in the consensus-update analysis. [3]''',figure='components')
add(37,'3.8 Cache data model', '''Each layer stores keys and values with dimensions corresponding to batch, KV heads, retained entries and head dimension. Metadata arrays track representative positions, source weights and summary flags. The metadata follows every gather, reorder and merge applied to the main tensors.

An individual entry normally represents one source state. A summary entry can represent several states and carries their accumulated source weight. This distinction supports both conservation checks and repeated merging. A centroid is not counted as several retained entries merely because it represents several source states.

Positions are required for temporal scoring and rotary alignment. Cache slot order and original token position are different concepts after selection. A compressed cache can hold noncontiguous positions, and a representative can occupy an index that was not itself an original token location.

The data model therefore separates retained capacity from represented mass. A policy can preserve aggregate source mass while still losing answer-relevant detail. Conservation is an engineering invariant; semantic fidelity is a task outcome. Confusing these quantities would overstate what bookkeeping proves.

The table lists the central fields and their purposes. Their exact tensor shape depends on the layer and supported checkpoint, but their alignment with retained entries is mandatory throughout the cache lifecycle. [3]''',table=('Cache state and metadata',['Field','Purpose'],[['Keys and values','Retained attention state'],['Positions','Age and rotary coordinates'],['Weights','Represented source mass'],['Summary flags','Individual versus merged state'],['Query buffer','Observation-window scoring'],['Statistics','Budget and runtime audit']]))
add(38,'3.9 Budget partition design', '''The scored cache partitions its capacity into protected sinks, a recent observation window, exact selected entries and centroid representatives. The sum of these regions equals the retained-entry budget after compression. The partition depends on capacity and configuration rather than on the number of nonempty clusters produced by the data.

budget = sinks + selected individuals + centroids + recent window

The recent region is capped relative to the available budget so that small capacities remain feasible. The sink count is similarly bounded. When clustering is enabled, the centroid target is limited so that the remaining regions still fit. The number of exact historical picks uses the residual capacity.

This arrangement makes the trade-off explicit. Increasing the centroid fraction reduces exact historical capacity. Increasing the observation window protects more recent state but leaves fewer slots for old evidence. None of these choices creates free storage.

Very small budgets require a safe fallback when the desired protected regions cannot coexist. The implementation can retain a valid tail instead of constructing an impossible layout. That path maintains a usable cache but should not be mistaken for the normal balance of the scored policy.

Uniform region counts across layers and heads support compatible mask dimensions. The source-code extract in Chapter 4 shows how the implementation enforces these counts. The design's main advantage is predictable retained shape, which simplifies both generation and experimental accounting. [3]''',figure='budget')
add(39,'3.10 Importance scoring design', '''The attention score is computed from recent observation queries against the cached keys. Scores over candidate historical entries are pooled and optionally normalized. Protected regions are excluded from competition so that the selection stage only ranks entries eligible for replacement.

The recency contribution uses original or representative positions rather than the compressed slot index. Using slot indices would make an entry appear recent merely because a gather operation moved it toward the end of a tensor. The current sequence position remains distinct from retained length after compression.

The combined score is additive. Alpha and beta determine the balance of attention and age; lambda determines decay. With recency disabled, the contribution does not change the ranking. With beta equal to zero, a recency-enabled condition becomes rank-equivalent to its no-recency counterpart, which is why that setting requires special interpretation in an ablation.

Existing summary entries need deliberate treatment. In the configured reclustering mode, they return to the merge pool instead of repeatedly occupying exact-individual slots. This keeps summary capacity aligned with its intended role and avoids letting a representative accumulate an unfair retention advantage merely because it already summarizes many states.

The scoring component returns selection information, not a task answer. Its quality is inferred from downstream comparisons under matched samples. A high attention score can be useful without being a universal explanation of linguistic importance. [3]''')
add(40,'3.11 Clustering and aggregation design', '''After exact picks are selected, the remaining candidates form the merge pool. The configured number of centroid slots determines the target cluster count. Similarity grouping uses key directions, while the aggregate key and value use weights associated with source influence and represented mass.

The clustering routine must return the exact requested number of representatives when its preconditions hold. Degenerate directions and empty groups need deterministic handling because data-dependent output counts would violate the uniform-length invariant. Fixed iteration counts bound work per compression step, although total runtime still depends on candidate count and hardware.

Centroid positions are derived from the selected convention. Member keys are rotated into the representative frame before aggregation. Values are combined with corresponding weights. The new metadata records the representative position, total source weight and summary flag.

Repeated compression can merge previous summaries with newly displaced entries. The policy therefore approximates an evolving history rather than only compressing the original prompt once. Weight and position handling must remain consistent across these steps.

The design cannot promise that a cluster corresponds to a human topic. Key similarity is a property of a layer's representation and can differ across heads. The term semantic compression describes the intended information-preservation mechanism, while the experiments determine whether the resulting approximation actually improves task performance. [3]''',figure='merge')
add(41,'3.12 Position and mask design', '''The rotary helper supplies the rotations needed to move a stored key from its source frame to a centroid frame. The position modes are explicit configuration values, validated when the cache is constructed. Invalid mode names fail early rather than silently selecting a fallback.

Causal masking must remain valid when cache slots represent noncontiguous historical positions. The attention integration is registered together with the mask construction expected by its delegated attention backend. Multi-token forwards against an existing cache receive particular scrutiny because their query and key lengths differ.

The earlier Phase 8 masking issue arose at this integration boundary. The attention function existed, but its custom name lacked the corresponding mask registry entry. A top-left non-square causal interpretation then obscured the intended prefix. Correcting the registry restored the comparison against an uncompressed reference in the diagnostic ladder.

The incident is documented as an experimental integrity issue. Invalid files remain in a diagnostic quarantine and are excluded from evidence. The correction does not automatically validate every possible future task; it identifies the specific integration fault and motivates regression checks.

This design demonstrates why a cache algorithm includes more than selection and averaging. Position metadata, sequence progress, query length and mask construction jointly determine which retained states the model can actually use. All must be consistent before task-level accuracy is meaningful. [3]''')
add(42,'3.13 Experiment data design', '''The project uses both established long-context task forms and synthetic mechanism-targeted datasets. Retrieval tasks vary context length and needle depth. Conversation tasks place an old constraint and a current request within the same passage. Attribution tasks scatter restatements of an entity's attribute among distractors. Consensus tasks vary the number of confirmations of an updated destination.

Synthetic generation allows the expected answer and sample identity to be controlled. It also narrows external validity: success on inserted facts in essay text is not evidence of performance on every naturally occurring document. The report therefore retains the synthetic label when interpreting those results.

Each paired sample is shared across the methods compared in one protocol. Stored datasets and answer records provide stronger evidence than a seed alone. The sample identifier connects each raw output to its expected answer and to the matching output from another method.

Sanity and pilot seeds are separated where the protocol specifies them. The sanity set tests task feasibility before the larger run; the pilot estimates comparative behavior. A rejected sanity variant is not mixed with the accepted dataset after wording changes.

This design supports mechanism investigation while resisting outcome-driven editing. If a task fails its gate, a revised task belongs in a new frozen protocol with separate results. The existing failed diagnostics remain informative about the original setup and are preserved as such. [3]''')
add(43,'3.14 Attribution experiment design', '''The presentation's first experiment uses Qwen2.5-1.5B with an 8,192-token passage. One entity's assigned attribute is restated four times at scattered locations, with two distractor entities. The final question asks for one multiple-choice letter after passage compression, preventing direct use of the final question during cache selection.

The reported cache budgets are 10% and 15%. The scored comparisons include attention-only hard eviction, centroid merge without recency and full SR-KV. Full cache provides a reference, and each method-budget cell contains 50 questions in the attribution setting.

The protocol distinguishes its primary merging comparison from a secondary SR-KV comparison. The primary H3a comparison is centroid merge against attention-only hard eviction. A favourable SR-KV-versus-SnapKV result is therefore a secondary finding and must not be relabelled as primary mechanism confirmation.

The selected presentation snapshot provides a readable example of the scattered-evidence structure. Its inserted names and team labels demonstrate the task, rather than constituting a real personnel record. The answer requires attribution across several mentions rather than reproducing a long span of text.

The full-cache reference reaches 84%, which leaves substantial task error even without compression. This limits the interpretation of low compressed scores. The measured advantage at one tight budget remains worth reporting, but it is specific to this setup and does not establish a general advantage across other tasks or larger capacities. [2,3]''',figure='slide_11')
add(44,'3.15 Conversation and consensus design', '''The conversation pilot asks two questions per conversation: one about the current request and one about an earlier constraint. Fifty conversations provide 100 answers per method-budget cell. The analysis also reports whether both answers in a conversation are correct, preserving the distinction between answer accuracy and complete state retention.

The initial budgets are 10% and 20%; the isolated repeat uses 30% and 40%. Methods include full cache, structural streaming, attention-only selection, recency-only eviction and SR-KV. The repeat changes capacity while preserving the substantive task and meaningful baselines.

The consensus-update pilot asks whether repeated confirmations help the recency-plus-clustering mechanism. Its fixed arms contain one, three or five confirmations. The 30% and 40% experiment uses 4,096-token contexts, 50 pilot samples per arm, Qwen2.5-1.5B-Instruct in fp16 and greedy decoding.

The consensus criterion requires the predicted paired pattern rather than merely one high score. Full cache is evaluated as a solvability reference and does not compete in the compressed-method rank. Several methods reaching 100% produces ties, not a unique mechanism win.

These two task designs probe different kinds of state. Conversation questions require retaining an old constraint alongside a recent request. Consensus questions require identifying the current destination after confirmations. Reporting them separately makes the relationship between recency, redundancy and merging visible. [3]''')
add(45,'3.16 Incident stream and sanity gates', '''The incident-stream diagnostic feeds service events in time order and asks which service currently has an unresolved failure. Only an explicit recovery closes a failure. Four scenarios cover handoff, recovery, recurrence and persistence. The cache budget is fixed at 512 entries per layer and head rather than expressed as a fraction of the eventual stream length.

The sanity run contains four streams with three checkpoints each and six methods, giving 72 records. Full cache answers only six of its twelve questions correctly. It fails the predefined threshold of at least ten correct answers, so the main pilot does not proceed.

The presentation includes the diagnostic's memory and accuracy observations. In the report, they remain diagnostic observations. SR-KV reaches five of twelve, tying recency-only; it does not establish a uniquely best compressed application method. The small number of streams and failed full reference prevent a reliable production conclusion.

Daily-notes and semantic-corroboration tasks likewise fail their saved full-cache sanity gates at 60%. Those stopped runs help identify limits of the task-model setup. They do not support rankings of cache methods on a task the reference has not demonstrated it can solve adequately.

The stopping rule is a design strength. It avoids spending the main pilot budget on an ambiguous comparison and preserves the distinction between model/task difficulty and compression loss. Future experiments need a newly frozen setup that first passes solvability. [2,3]''')
add(46,'3.17 Record schema and reproducibility', '''The research record associates each answer with its method, model, task, context length, budget and sample identifier. Configuration fields capture scoring and compression choices. Metric fields capture task-specific correctness or overlap. Statistics record retained-state and resource information where the harness supplies them.

Incremental JSONL writing preserves completed work when a GPU session stops. A companion summary file can support convenient inspection, but the per-record output is the basis for validating counts and recomputing aggregates. Resume logic must distinguish a completed sample from an incomplete or failed record.

Remote execution introduces an additional identity problem. Source archives, configuration files and environment metadata must travel together. A frozen experiment executed from an archive missing its defaults is not necessarily the same experiment. Archive hashes and saved run-environment files help resolve this ambiguity.

The consensus-update repeat also demonstrates analysis provenance. An original remote analysis used stale budget constants for its verdict loop. The raw records were preserved; the local analysis was regenerated with the frozen 30% and 40% budgets; the original output and correction note were retained. This is a reporting correction, not a new GPU experiment.

Reproducibility therefore includes inputs, execution state and interpretation. The report's tables name their result paths so that a reviewer can trace them to the actual saved evidence instead of relying only on prose summaries. [3]''')
add(47,'3.18 Development stages and risk management', '''The project is organized into stages rather than an invented calendar of effort. Scaffolding and cache contracts establish the interfaces. Sanity and baseline phases check feasibility. The mechanism phases compare merging, recency and rotary position conventions. Follow-up tasks test whether the original retrieval findings transfer to other information structures.

The staged design reduces several risks. A common generation path limits execution drift. Shared scored conditions limit implementation drift. Frozen protocols limit outcome-driven changes. Sanity gates limit interpretation when the language model cannot solve the task. Quarantined diagnostics prevent known-invalid outputs from contaminating later summaries.

The remaining risks are substantive. Synthetic tasks may reward narrow patterns. Small samples can produce unstable rankings. Repeated exploration creates opportunities for selective emphasis. Clustering can add enough time to outweigh any memory benefit. Position conventions can be correct algebraically yet still lose useful relational information.

The mitigation is transparent scope rather than assuming those risks disappear. The report includes negative comparisons, failed gates, uncertainty intervals and runtime costs. It identifies hypotheses that were not supported and configurations that were selected for design reasons rather than measured superiority.

The development-stage diagram gives the logical dependency between activities. It is not a historical Gantt chart and does not assign unverified dates or person-hours to team members. The only dated artifacts used for provenance are the supplied publication, presentation and saved experiment records. [1-3]''',figure='stages')
add(48,'3.19 Design summary', '''The system design treats cache compression as a state transformation inside a controlled inference workflow. Keys, values and metadata move together. Scoring uses a defined observation boundary. Centroid formation respects the configured entry budget and aligns rotary frames before aggregation. Attention integration preserves the causal access pattern expected by the model.

The evaluation design treats a method comparison as a matched experiment. Contexts, checkpoints, generation settings and metrics remain aligned within each protocol. The shared two-switch cache isolates recency and clustering, while full and structural streaming provide separate reference conditions.

The report also establishes stopping and exclusion rules. Invalid attention-mask diagnostics are not valid benchmark evidence. A failed full-cache solvability gate prevents a main application pilot. A corrected analysis retains unchanged raw records and documents the correction. These rules are part of the system's scientific interface.

The design deliberately favours interpretability over collecting every possible optimization. Uniform cache lengths and fixed centroid counts simplify the attention path. Other families such as quantization and adaptive head budgets remain potential extensions whose interactions require separate evaluation.

Chapter 4 now connects these design decisions to the repository. It explains the main modules, includes selected source extracts, and presents the measured outcomes with their exact comparison boundaries. The central question remains whether the additional representation and computation improve useful answers at a matched retained capacity. [3]''')

add(50,'4.1 Implementation overview', '''The implementation is written primarily in Python and PyTorch. Cache classes extend the model library's dynamic-cache interface. A registered attention integration captures the query information required by the scored policies and triggers post-attention compression. Evaluation and analysis use a common set of result records.

The central source file is src/caches/sr_kv.py. Its two flags represent recency and clustering. The four combinations expose attention-only hard eviction, centroid merge, recency-only hard eviction and full SR-KV. The separate streaming class implements structural sink-plus-window retention.

Supporting files have focused responsibilities. src/scoring.py computes importance signals. src/clustering.py constructs fixed-count representatives. src/rope_positions.py handles centroid position modes and rotary transformations. src/attn_patch.py integrates compression with the attention implementation and mask registry.

The evaluation package supplies tasks and metrics; scripts package remote runs, check completeness and compute comparisons. Configuration defaults are stored in YAML, with explicit overrides available to the run interface. Records retain the effective values so that older phases are not accidentally described using later defaults.

The following pages present implementation details and selected source extracts. The extracts document the repository snapshot inspected for this study. Saved result files provide the experimental evidence, while source inspection explains how those results were produced. Each result retains its recorded model, configuration and protocol rather than being treated as a new independent replication. [3]''')
add(51,'4.2 Working environment', '''The project requirements specify PyTorch, Transformers, Accelerate, Datasets, NumPy and supporting packages for tokenization, configuration, plotting and testing. The cache integration targets the Transformers 5.x interface used by this repository. Optional experiment tracking is separate from the core evaluation path.

The later conversation and consensus pilots preserve Tesla T4 run metadata and Qwen2.5-1.5B-Instruct settings. The consensus repeat uses fp16 and greedy decoding. A 4-bit feasibility path exists for model loading, but it must be distinguished from the precision used by each reported experiment.

Local report preparation occurs on Windows, while remote GPU execution uses packaged Python code and configuration files. Archive paths and included defaults matter for cross-platform reproducibility. The saved experiment directories are the authority for the run actually analyzed.

The resource table records the experiment class rather than inventing a minimum hardware specification. A stronger model or larger context may require a different memory budget and execution strategy. The prototype's success on a small checkpoint does not establish compatibility or performance for every larger model. [3]''',table=('Software and experimental environment',['Item','Recorded role'],[['Python and PyTorch','Inference and tensor operations'],['Transformers 5.x interface','Cache and attention integration'],['Qwen2.5 1.5B Instruct','Principal later-pilot checkpoint'],['Tesla T4','Saved GPU pilot environment'],['JSON JSONL YAML','Results records and configuration'],['Pytest','Correctness and integration checks']]))
add(52,'4.3 Shared cache conditions', '''The condition mapping converts the two mechanism flags into stable method identifiers. This mapping is used by result files and analysis. The same scored class owns scoring, budget partitioning, gathering and metadata updates for every combination.

With both flags off, candidates are ranked by attention and unselected entries are removed. With clustering on and recency off, some exact capacity is exchanged for centroid representatives. With recency on and clustering off, the score changes but all retained entries remain individual states. With both flags on, the full SR-KV mechanism is active.

This structure makes the interpretation of differences more precise. SR-KV minus recency-only tests the addition of centroids under a temporal score. Centroid-only minus attention-only tests merging without the temporal prior. SR-KV minus centroid-only tests recency in the presence of summaries. A single comparison cannot answer all three questions.

The presentation explains the method through these switches. The figure below reproduces that explanation. The repository extends the comparison with the recency-only condition needed to isolate the role of merging within full SR-KV.

Shared code does not eliminate all experimental concerns. Configuration, random seeds, task boundaries and sample matching must still agree. It does remove a large class of incidental implementation differences and makes the ablation easier to review and reproduce. [2,3]''',figure='slide_6')
add(53,'4.4 Scoring and centroid workflow', '''The compression workflow begins by checking whether retained length exceeds capacity and whether observation queries are available. If compression is needed, the cache computes the region sizes. Protected sinks and the newest window remain outside the candidate competition.

Attention scores over the candidate region are pooled and normalized according to configuration. The recency score is evaluated from stored positions and current sequence progress. The combined score ranks entries for exact retention. When clustering is enabled, the remaining candidates are grouped into the configured centroid count.

The figure from the presentation illustrates the conceptual operation: some entries remain as individual slots, while several lower-ranked entries contribute to summary slots. The labels describe represented source entries, not extra physical cache capacity.

After aggregation, the implementation writes aligned keys, values, positions, weights and flags back into the cache. Retained shape is bounded; source mass and compression statistics are updated. Subsequent model steps use this compressed state through the same attention integration.

The workflow incurs extra computation even when the final tensors are smaller. Its value depends on whether the summaries improve downstream answers sufficiently for the target use case. The later latency and accuracy results therefore remain paired in the discussion rather than presenting retained length as the sole outcome. [2,3]''',figure='slide_9')
add(54,'4.5 Attention integration and correction', '''The attention patch registers a custom implementation name and delegates the actual attention operation to the selected backend. It captures projected query states and coordinates the post-attention cache hook. The cache can then score historical keys using queries from the current operation.

The integration must also register the associated causal-mask function. During the early Phase 8 diagnostic, this second registry entry was absent. Multi-token forwards against a populated cache then used an inappropriate non-square causal interpretation, causing the intended prefix to become inaccessible.

The repository documented a diagnostic ladder comparing one-pass inference, stock dynamic cache, an uncompressed custom cache and the attention-patched path. The discrepancy appeared when the custom attention registration was attached. Correcting the mask registration restored agreement in that diagnostic.

Known-invalid outputs are stored under diagnostic paths marked INVALID and are excluded from the report's result tables. This exclusion is based on a concrete integration fault, not on whether the scores were favourable. The corrected code and later experiment paths must be distinguished from the quarantined run.

The incident also limits what source inspection can prove. Seeing the corrected registry in code supports the explanation of the fix; it does not itself rerun or validate every GPU record. Experimental claims in the report are tied to the saved valid outputs and documented run state. [3]''')
add(55,'4.6 Configuration and phase provenance', '''The frozen defaults include an attention-weighted centroid position convention, a nonzero recency coefficient, a trailing observation window, a pooling kernel, sink entries and a centroid fraction. The defaults file also records why the configuration was chosen.

The position convention was not selected because it won a statistically distinguished comparison. Earliest and latest each achieved 76 correct out of 100 in the discriminating study, while attention-weighted achieved 77. The recorded Fisher comparison does not distinguish the modes. Weighted positioning is retained as a principled default consistent with the aggregation design.

The scoring defaults changed after the alpha-beta sweep. Earlier phases used alpha 1.0 and beta 0.3. The later default uses alpha 2.0 and beta 0.3. Reporting earlier results as though they used the later default would be incorrect, so the phase distinction is preserved.

The table lists the current default configuration recorded in the repository. It is a configuration reference rather than a claim that every experiment used exactly these values. [3]''',table=('Frozen default configuration',['Parameter','Value'],[['RoPE position','attention weighted'],['Alpha and beta','2.0 and 0.3'],['Lambda','0.001'],['Observation window','32'],['Pooling kernel','7'],['Sink entries','4'],['Centroid fraction','0.125'],['Clustering','k means']]))
add(56,'4.7 Correctness checks and evidence levels', '''Correctness checks target properties that task accuracy cannot reliably diagnose. Budget tests check retained entry counts. Metadata tests check that gathers and merges keep positions, weights and flags aligned. Rotation tests check the rotary delta identity. Comparison tests check that the shared attention-only condition retains the expected token set.

Integration checks address the attention path and multi-token continuation behavior. The mask-registry incident shows why a model can execute without a Python exception while still answering a different effective task. Cache conservation and zero execution errors are necessary but insufficient conditions for valid evaluation.

The saved pipeline logs contain completed correctness-test runs for later pilots. These logs document checks performed in their recorded execution environments. A separate audit verifies answer-record counts and recomputes the displayed pilot accuracies from available raw records. Source inspection, historical tests and record auditing provide complementary evidence with different scopes.

The evidence levels remain distinct. Source inspection explains implemented behavior. Saved test logs document checks run in their recorded environment. Raw answers and analysis support benchmark outcomes. Presentation snapshots communicate those outcomes but do not replace the underlying records.

This hierarchy is particularly important for the incident and daily-notes tasks. Their saved records can demonstrate execution and accounting while their failed solvability gates prevent a main performance claim. A final report should preserve both facts rather than selecting the stronger-sounding one. [3]''')

# Pages 57 through 64 are populated with exact source extracts by the builder.
for n,title,path,start,end,comment in [
 (57,'4.8 Source extract for condition selection','src/caches/sr_kv.py',38,82,'The mapping below gives the four local scored conditions. Both flags belong to one cache class, keeping shared operations consistent across the factorial comparison.'),
 (58,'4.9 Source extract for budget partitioning','src/caches/sr_kv.py',136,174,'Region counts depend on capacity and configuration. Fixed counts ensure that all layers and heads return compatible retained lengths after compression.'),
 (59,'4.10 Source extract for candidate scoring','src/caches/sr_kv.py',196,232,'Candidate scoring combines observation attention and age. Existing summaries can return to the merge pool, preserving a dedicated summary region.'),
 (60,'4.11 Source extract for scoring utilities','src/scoring.py',1,39,'The scoring configuration makes the observation window, pooling and relative signal weights explicit. Saved experiments must retain their effective values.'),
 (61,'4.12 Source extract for clustering','src/clustering.py',1,40,'The clustering module documents the exact-count requirement. Its output count is an interface invariant, while downstream usefulness remains an empirical question.'),
 (62,'4.13 Source extract for rotary positions','src/rope_positions.py',1,39,'The rotary helper defines representative-position conventions and the coordinate transformation needed before merging stored keys.'),
 (63,'4.14 Source extract for attention integration','src/attn_patch.py',1,39,'The attention integration explains why compression follows attention and why query availability matters. Full implementation details remain in the cited repository source.'),
 (64,'4.15 Source extract for record handling','eval/memory.py',1,39,'The common evaluation path centralizes generation and memory statistics. Sharing this path reduces method-specific execution differences in the experiment.')]:
 add(n,title,comment+'\n\nThe following extract is reproduced from '+path+'. Line numbers identify the source snapshot inspected for this report. [3]',source=(path,start,end))

add(65,'4.16 Published study and implementation stage', '''The published paper is a survey and proposed-framework article. It explicitly states that SR-KV had not been experimentally implemented or validated within that publication. Its contribution is the taxonomy, theoretical motivation and proposed design. The paper cannot be cited as measured proof of the later framework's benefits. [1]

The repository provides the later implementation stage. It contains the cache classes, attention integration, experiments and saved records. The October presentation describes selected implemented experiments. These artifacts extend the project beyond the publication without changing what the publication originally claimed. [2,3]

The report therefore uses the survey for related work and the proposed mechanism, and uses the repository for numerical outcomes. The distinction is especially important when discussing centroid positioning and claimed semantic preservation. A design objective is stated as an objective until a controlled comparison supplies supporting evidence.

The paper is reproduced in the appendix as an eight-page publication snapshot, retaining its title, authors, journal details and attribution. Its inclusion documents the team's published work. The main report adds implementation, comparisons and limitations that are not presented as retroactive changes to the survey.

This chronology also explains why the report contains mixed or negative findings. Testing a proposed framework can refine or limit its original motivation. A project does not need to preserve its initial expectation when the implementation produces different evidence; it needs to explain the difference clearly and retain the records that support the conclusion.''')
add(66,'4.17 Retrieval and position study', '''The earlier retrieval phases provide a demanding test of exact fact retention. At the recorded 20% budget, the 1.5B NIAH comparison reports attention-only and centroid-only at 1.000, with full SR-KV at approximately 0.733 in the phase summary. The nonzero recency prior disadvantages some early-position facts.

The depth pattern is informative. Later needles are more likely to survive a temporal preference, while uniformly placed earlier needles can be removed. This is a mechanism-task mismatch rather than evidence that all recency implementations are incorrect. A current-state task may have a different age distribution of useful evidence.

The rotary study separately compares earliest, latest and weighted positions. At a ceiling setting, all modes reach the same perfect score. At the tighter discriminating setting, the differences remain small and do not identify a statistically distinguished winner. The weighted mode is frozen for design consistency.

These results constrain the project's original expectations. Centroid merging does not demonstrate a general exact-retrieval improvement in these phases, and the position convention is not an empirically established advantage. Later tasks are motivated as tests of different information structures, not as replacements that erase the earlier negative evidence.

The phase-specific scoring parameters must be retained when interpreting these values. The later alpha adjustment is not applied retroactively to earlier records. The current defaults and phase notes provide the provenance needed for that distinction. [3]''')
add(67,'4.18 Attribution results at tight budgets', '''The saved attribution experiment matches the first highlighted presentation experiment. Each compressed method has 50 answers at each budget. Full cache answers 42 of 50 correctly. At 10%, SR-KV answers 14 correctly, compared with nine each for attention-only selection and centroid merge. At 15%, SR-KV answers 15 correctly, compared with eleven and nine respectively.

The chart below is regenerated from the saved per-question records rather than transcribed from the slide. It preserves the full-cache reference to show how much quality remains lost under tight compression.

At 10%, the secondary paired SR-KV comparison against attention-only selection is +10 percentage points with a recorded 95% interval of +2 to +20. At 15%, the +8-point interval is −2 to +20 and includes zero. The strongest defensible statement is a narrow secondary advantage at the 10% setting, with the highest observed SR-KV accuracy at both settings.

The primary preregistered comparison concerns centroid merge versus attention-only selection. These SR-KV observations do not turn that primary comparison into a success. Low absolute accuracy and the 84% full-cache reference further limit any broader conclusion. [2,3]''',figure='attribution')
add(68,'4.19 Attribution interpretation', '''The attribution task distributes several restatements of one fact across a long passage. This gives a merging policy an opportunity to preserve repeated evidence in aggregate form. The observed SR-KV advantage is consistent with that motivation, but the experiment does not uniquely prove which internal representation caused the correct answers.

The distinction between full SR-KV and centroid-only is revealing. Centroid-only does not improve over attention-only at 10% and is lower by observed accuracy at 15%. The favourable full-policy result therefore cannot be attributed to centroid merging in isolation. Recency, selection and their interaction remain part of the explanation.

The saved summary reports paired intervals against both alternatives. At 10%, the SR-KV-minus-centroid interval is +2 to +18 points. At 15%, it is +4 to +22 points. These support the stated comparisons on this task, while the SR-KV-minus-SnapKV interval at 15% includes zero.

The presentation's broad wording that SR-KV is strongest at tight budgets is narrowed here to the measured attribution cells. It should not be generalized to every tight-budget workload. Retrieval and conversation tasks in the same repository provide counterexamples to a universal ranking.

The appropriate conclusion is that the combined policy can outperform these local baselines under a specific scattered-attribution setup. Confirming a wider benefit requires fresh held-out tasks, adequate full-cache performance and explicit comparison criteria fixed before their answers are inspected. [2,3]''')
add(69,'4.20 Conversation results at 10 and 20 percent', '''The initial conversation pilot contains 50 conversations with two questions each. Across full cache and four compressed methods at two budgets, the saved pilot contains 900 answer records. The full reference achieves 100% answer accuracy.

At 10%, SR-KV achieves 45%, recency-only 46%, attention-only selection 68% and structural streaming 27%. At 20%, the respective scores are 73%, 62%, 85% and 40%. SR-KV improves over recency-only at 20%, but attention-only selection remains stronger at both capacities.

The paired conversation-level comparison at 20% gives SR-KV an 11-point advantage over recency-only, with the recorded interval from +3 to +19 points. This is evidence for that comparison under this pilot. It is not evidence that SR-KV is the best method overall.

The regenerated chart includes all four compressed methods and both budgets. Keeping the stronger attention-only baseline visible prevents a favourable ablation result from being mistaken for a broad method victory.

These results also explain the value of the two-question design. A recent window can preserve a current request while losing an older constraint. The aggregate answer score summarizes both, while the detailed analysis separates the question types and whether both answers in a conversation are correct. [3]''',figure='conversation_low')
add(70,'4.21 Conversation results at 30 and 40 percent', '''The isolated repeat preserves the conversation design while increasing the compressed budgets to 30% and 40%. It contains another 900 answer records across the corresponding method cells. Full cache again achieves 100%.

At 30%, SR-KV reaches 88%, recency-only 79%, attention-only selection 93% and structural streaming 52%. At 40%, the values are 97%, 91%, 98% and 62%. Increasing capacity improves every reported compressed method, but it does not establish a unique SR-KV advantage over attention-only selection.

The paired SR-KV-minus-recency differences are +9 points at 30% with an interval of +2 to +16, and +6 points at 40% with an interval of +1 to +11. Against attention-only selection, the 30% difference is −5 points with an interval of −9 to −1. At 40%, the −1-point interval of approximately −4.0 to +2.0 includes zero.

The chart shows the capacity trend without pooling the repeat into the original pilot's sample count. These runs use the same substantive design but remain separately saved experiments.

The defensible conclusion is a repeated advantage over recency-only in these higher-capacity conversation cells, with attention-only selection still highest by observed accuracy. At 40%, the SR-KV and attention-only scores are close, but closeness is not proof of equivalence. [3]''',figure='conversation_high')
add(71,'4.22 Conversation quality and runtime trade off', '''The repeat's detailed metrics show why overall accuracy is not the only useful number. At 30%, SR-KV answers both questions correctly in 76% of conversations, compared with 64% for recency-only and 86% for attention-only selection. At 40%, these values rise to 94%, 82% and 96% respectively.

The old-constraint metric is particularly informative. SR-KV reaches 94% at 30% capacity and 100% at 40%. Attention-only selection reaches 98% and 100%. The summaries improve retention relative to recency-only in this task, but they do not produce a clear advantage over attention selection.

The saved mean answer times are approximately 4.18 seconds for SR-KV at either budget, compared with about 3.25 to 3.27 seconds for recency-only and about 3.24 seconds for attention-only. The recorded mean compression component is approximately 1.33 seconds for SR-KV versus roughly 0.33 to 0.36 seconds for the two hard-eviction conditions.

These timings describe the recorded harness and hardware, not a deployment throughput benchmark. They nevertheless show a material cost for clustering. The gain over recency-only must be weighed against both the time overhead and the strong attention-only alternative.

Peak GPU memory in these cells is also not proportional to the retained token fraction. Model weights and transient allocations remain. The table therefore reports runtime quantities separately from answer quality. [3]''',table=('Conversation repeat runtime',['Method','30% mean seconds','40% mean seconds'],[['StreamingLLM','2.957','2.973'],['Attention hard eviction','3.242','3.244'],['Recency hard eviction','3.247','3.272'],['SR-KV','4.179','4.174']]))
add(72,'4.23 Consensus update results', '''The accepted 30% and 40% consensus pilot contains 1,650 answer records across 33 cells. Each cell has 50 samples. Full cache achieves 100% in the one-, three- and five-confirmation arms. The sanity stage passes before the pilot proceeds.

The table shows compressed-method accuracy for each arm and capacity. SR-KV is never uniquely first. It ties at the ceiling in the 30% five-confirmation cell and in the 40% three- and five-confirmation cells. Those ties do not show an advantage over the other methods.

The preregistered mechanism prediction is not supported. SR-KV does not beat recency-only in the three- and five-confirmation arms at both budgets. At 40% with one confirmation, SR-KV is 16 points below recency-only, with the recorded interval from −30 to −4 points.

The result is valuable because it directly tests a favourable-looking repetition mechanism. More confirmations improve many methods, leaving little room for a unique merging benefit. A ceiling shared by several policies is a property of the task and capacity, not evidence that the most elaborate policy caused the success. [3]''',table=('Consensus accuracy by confirmation arm',['Method','30 n1','30 n3','30 n5','40 n1','40 n3','40 n5'],[['Streaming','8','100','100','100','100','100'],['Attention','84','92','98','90','100','100'],['Recency','46','96','100','78','100','100'],['Centroid','84','98','100','90','100','100'],['SR-KV','40','94','100','62','100','100']]))
add(73,'4.24 Consensus integrity and corrected analysis', '''The consensus repeat's integrity record confirms that matched methods receive identical paired contexts, compressed caches remain within their budgets and the raw pilot contains the expected 1,650 answers. The sanity set contains 165 records across its method cells, with full cache correct on all fifteen reference answers.

The original remote analysis used earlier budget constants in its verdict loop. The pilot records themselves were not changed. A corrected local analysis uses the frozen 30% and 40% budgets, preserves the original remote output and documents the correction in analysis_correction.json.

This distinction is important. Recomputing a summary from unchanged records is not a new experiment and should not be reported as another independent replication. It corrects interpretation of the existing pilot while preserving its execution evidence.

The paired SR-KV-minus-recency differences at 30% are −6, −2 and 0 points for one, three and five confirmations. At 40%, they are −16, 0 and 0. The pattern does not match the required positive mechanism effect. Reporting only the 100% SR-KV cells would conceal that failure.

The final report uses the corrected analysis and checks the displayed cell accuracies against the available raw records. The accepted protocol, original analysis, correction note and final summary remain separate artifacts in the repository. This provenance makes the negative conclusion reviewable without discarding the experiment. [3]''')
add(74,'4.25 Incident stream diagnostic results', '''The incident sanity run produces 72 records: six methods, four streams and three checkpoints. Full cache achieves 6 of 12 correct answers, or 50%. SR-KV and recency-only each achieve 5 of 12, centroid-only 4 of 12, and attention-only and structural streaming each 3 of 12.

The full reference fails the predefined solvability gate. The main pilot is therefore stopped. The chart below is a diagnostic summary, not a validated ranking of methods for incident monitoring.

The tie between SR-KV and recency-only corrects an overbroad reading of the presentation. SR-KV is among the highest observed compressed scores in this small diagnostic, but it is not uniquely best. Only four independent streams are represented, and the model has substantial error even with complete retained context.

The task requires tracking unresolved failures, with explicit recoveries changing the state. Harmless later events can distract the model or be mistaken for closure. These observations motivate stronger task-solvability checks and a larger model in future work; they do not demonstrate that model size is the sole cause of every error.

The report retains the measured memory and runtime observations because they characterize the implementation. It keeps them separate from claims about reliable application performance. [2,3]''',figure='incident')
add(75,'4.26 Incident memory and latency', '''The saved incident diagnostic records a maximum retained KV size of approximately 166.88 MiB for full cache and 14 MiB for each 512-entry compressed condition. The ratio is about 11.9 to one, corresponding to an approximately 91.6% reduction in retained KV bytes for this run.

This reduction excludes model weights, allocator reservations and temporary computation. It should not be described as a 91.6% reduction in total GPU memory. The measured peak-device figures include additional components and must retain their own labels.

The diagnostic also records ingestion and probe times. Clustering adds operations for grouping, aggregation and rotary alignment. The presentation summarizes this as a time cost, but its chart should be read together with the underlying mean-time fields and the small failed-gate experiment.

The figure below reproduces the presentation snapshot as part of the project's communication record. Its qualitative message is valid: smaller retained state can coexist with slower execution. The report's numerical interpretation remains tied to the saved diagnostic rather than to the slide's broad performance wording.

A production choice would require sustained streams, adequate task solvability, controlled warmup and concurrency, and a meaningful error budget. Those stages were not completed by this diagnostic. The measured retained-state reduction is an implementation result; reliable operational incident detection remains unvalidated. [2,3]''',figure='slide_15')
add(76,'4.27 Stopped practical task pilots', '''The daily-notes assistant sanity stage asks for a project owner and next action from repeated notes embedded in a 4,096-token context. The saved gate records full-cache accuracy of 60%, below the required overall and question-type thresholds. The planned main workday pilot does not proceed.

The semantic-corroboration sanity stage similarly reports 60% full-cache accuracy, including 60% for both recorded variants. Its 90 records document the sanity stage, not a completed main benchmark. Compressed scores from that stage cannot establish an SR-KV ranking on a sufficiently solvable task.

The incident-stream stage fails at 50%, as described on the preceding pages. These three stopped tasks show a recurring evaluation constraint: the selected model and task formulation do not always provide a strong enough full-context reference.

The table distinguishes the saved stage and outcome. A stopped run can be complete as a sanity-stage artifact while the intended main pilot remains unexecuted. This wording avoids treating the existence of JSON files as proof that the planned experiment finished.

Future work should begin with a newly frozen task-model setup and a fresh sanity set. Adjusting wording or thresholds after seeing the same answers would weaken the interpretation. The original failed outputs remain preserved for diagnosis rather than being silently replaced. [3]''',table=('Practical task sanity outcomes',['Task','Full accuracy','Outcome'],[['Incident stream','50%','Gate failed; main pilot stopped'],['Daily notes','60%','Gate failed; main pilot stopped'],['Semantic corroboration','60%','Gate failed; main pilot stopped']]))
add(77,'4.28 Presentation snapshots and their role', '''The final-year presentation provides diagrams and concise explanations of the cache mechanism. The reproduced snapshots in this report preserve that visual narrative while the surrounding prose supplies the scope and qualifications needed for a written technical report.

The snapshot below introduces the retention alternatives: remove lower-priority entries or combine them into representatives. This is the conceptual decision studied by the framework. It is not itself a measurement of accuracy, memory or runtime.

Other snapshots show the switch-based comparison, the SR-KV score, the distributed attribution passage and the diagnostic trade-off. Regenerated charts use the available raw records so that the report does not depend solely on a slide transcription.

Where slide wording is broader than the saved evidence, the report uses the narrower conclusion. The attribution advantage remains task- and budget-specific. The incident stage remains a failed-gate diagnostic with a recency-only tie. The survey remains a proposed design rather than a publication of the later experiments.

The presentation supplies the visual narrative, while the experimental records determine the strength of each research claim. The comparison details allow a reader to reconstruct the evidence and understand what remains uncertain. [1-3]''',figure='slide_5')
add(78,'4.29 Cross experiment comparison', '''The experiments do not support a single ranking across every workload. Exact retrieval generally favours the attention-only conditions over full SR-KV in the earlier phases. The attribution task provides a narrow secondary SR-KV advantage at 10%. Conversation pilots show gains over recency-only at several capacities while attention-only selection remains stronger by observed accuracy.

The consensus-update pilot rejects its predicted pattern. Several methods reach the ceiling with more confirmations, leaving no unique SR-KV gain. The incident and other practical tasks stop at sanity gates and therefore cannot establish application superiority.

These differences are consistent with the trade-off built into the policy. Recency shifts exact capacity toward newer information. Centroids replace some exact states with aggregates. Repeated evidence may survive those aggregates, while exact old facts can be disadvantaged. The experiments support this conditional account more strongly than a universal benefit claim.

The comparison below summarizes conclusions rather than pooling incompatible metrics. Each row remains tied to its own protocol, capacity and reference model. [3]''',table=('Evidence across experiment families',['Experiment','Defensible conclusion'],[['Earlier exact retrieval','No general merging gain; recency can hurt'],['Gist attribution 10%','Narrow secondary SR-KV advantage'],['Gist attribution 15%','Highest observed SR-KV; SnapKV interval includes zero'],['Conversation pilots','Gains over recency; attention baseline strong'],['Consensus repeat','Mechanism prediction not supported'],['Practical sanity tasks','Failed solvability; no main ranking']]))
add(79,'4.30 Threats to validity', '''Internal validity depends on correct masks, consistent cache lengths and matched execution. The documented mask fault was a real threat, addressed by correction and quarantine. Shared scored code reduces implementation drift but does not remove the need to audit configuration and sample matching.

Construct validity concerns what the metrics measure. Exact match rewards exact fact retention. Overlap metrics reward surface similarity. Multiple-choice accuracy avoids some wording effects but introduces chance-level guessing and option-order considerations. No single metric fully represents useful long-context understanding.

External validity is limited by small checkpoints, synthetic inserted facts and the selected context lengths. A Tesla T4 prototype does not directly predict production behavior under batching, concurrency, longer streams or larger models. The failed practical sanity gates show that model-task suitability must be established before testing cache loss.

Statistical validity depends on the paired unit, sample size and number of explored settings. Descriptive first place is not automatically significant. A secondary positive comparison should retain that status. Multiple exploratory follow-ups increase the need for fresh held-out evaluation rather than stronger wording around an existing favourable result.

The report addresses these threats through explicit protocols, raw-record provenance, negative results, uncertainty intervals and scope limits. These measures do not eliminate uncertainty. They make it visible enough that later work can target the actual gaps rather than repeat an overstated conclusion. [3]''')
add(80,'4.31 Implementation and comparison summary', '''The implementation achieves the intended architectural structure: shared scored conditions, observation-window importance, optional recency, fixed-count centroids and explicit rotary alignment. Saved runs demonstrate that the framework can execute controlled comparisons and preserve auditable records.

The empirical result is mixed. SR-KV can improve over a recency-only control on conversation-state questions and can outperform the reported attention-only baseline in a narrow 10% attribution comparison. It does not consistently outperform attention-only selection, and the consensus experiment does not support the predicted merging mechanism.

The additional representation has a measurable cost. Conversation timing shows longer execution and compression time for SR-KV. Incident diagnostics show that a large retained-state reduction can coexist with slower processing and inadequate task solvability. Memory, time and answer quality must therefore be considered together.

The project also produces useful negative knowledge. The tested rotary conventions are not empirically distinguished. A temporal prior can damage uniformly positioned retrieval. Repeated confirmations can create ceiling ties instead of a unique merging advantage. Practical task formulations can fail before cache compression becomes the limiting issue.

Chapter 5 draws the final conclusion from those observations. The framework is a platform for controlled cache research with conditional benefits and explicit limitations. Its next stage should improve task solvability, test held-out settings and reduce clustering overhead while preserving the comparisons that make the current evidence interpretable. [3]''')

add(82,'5.1 Conclusions', '''This project implemented and evaluated SR-KV as a training-free cache-management framework. It combines a trailing observation-window attention score, an explicit recency prior and centroid representatives for selected lower-priority state. The design includes rotary position handling and a shared implementation for controlled mechanism comparisons.

The software contribution is stronger than the broad performance hypothesis. The repository provides a coherent implementation, configuration provenance, incremental result records and task-specific analysis. It also documents an attention-mask integration fault and preserves invalid outputs separately, improving the credibility of the later evidence.

The performance conclusion is conditional. A narrow 10% attribution comparison favours SR-KV over the reported scored alternatives. Conversation pilots favour it over recency-only at several budgets. Attention-only selection remains highly competitive and is often better. Consensus updates do not support the proposed repetition mechanism, and several practical tasks stop when the full-context reference fails its gate.

The project therefore does not establish universal superiority of merging or recency. It establishes that their usefulness depends on information structure, capacity, configuration and computational cost. Aggregating more source state is not equivalent to retaining more useful answer information.

The final contribution is a reproducible way to examine these trade-offs. Positive, negative and stopped outcomes remain visible in one report, allowing future work to build on the actual evidence rather than on the original expectation alone. [1-3]''')
add(83,'5.2 Issues and limitations', '''Centroid approximation loses distinctions between source states. Exact identifiers, conflicting facts and positional relations may not survive a weighted average. Rotary alignment removes one coordinate inconsistency but cannot restore every original vector and position after several entries become one.

The recency prior is task-dependent. It can support current requests while disadvantaging older evidence. Selecting a nonzero coefficient to preserve an interpretable ablation does not make that coefficient optimal for all tasks. The report retains phase-specific parameters to prevent that design choice from being misread.

Clustering adds runtime and temporary state. The current prototype demonstrates retained-capacity control rather than a universal latency advantage. More efficient kernels, less frequent regrouping or different summary allocation may change the trade-off, but each requires measurement.

The evaluation is limited by synthetic tasks, modest sample sizes and a small principal checkpoint. The failed practical sanity gates prevent strong incident-response or assistant claims. A full-cache reference is necessary to identify this limitation, yet even a passing reference does not establish real-world validity.

Finally, several favourable observations are exploratory or secondary. Their interpretation must remain narrower than a preregistered primary success. A stronger claim needs fresh data, a sufficiently capable model and a comparison criterion fixed before the new answers are observed. These limitations define the next research steps rather than being removed by the report's page count or presentation quality. [3]''')
add(84,'5.3 Advantages and lessons learned', '''The shared two-switch implementation makes the central comparison explainable. A reader can see which mechanism changes between conditions, and the same budget calculation constrains each. This is valuable even when the resulting difference is negative or close to zero.

The explicit centroid-position study turns an often implicit approximation into a configurable, testable choice. The study did not identify a clear winner, but it documented the alternatives and prevented a default from being presented as an empirical discovery.

The evaluation workflow preserves partial progress and separates sanity from pilot execution. This supports long remote runs without confusing incomplete checkpoints with complete evidence. The consensus analysis correction shows the benefit of retaining raw records and original outputs: interpretation can be repaired without fabricating a new experiment.

The experiments also teach a practical design lesson. The right baseline is often more informative than the most favourable comparison. SR-KV's gains over recency-only matter, but the stronger attention-only scores change the deployment implication. A cheaper policy can be preferable when it preserves more answers and avoids clustering overhead.

The final lesson is that bounded memory and useful memory are different objectives. The framework can prove that it respects a slot budget and preserves represented source mass. Only matched downstream tasks can show whether the retained representation is useful. Treating these objectives separately makes the project's conclusions more precise and its future improvements easier to evaluate. [3]''')
add(85,'5.4 Future scope', '''The first priority is a task-model setup that passes a strong full-cache solvability gate. Larger checkpoints are a plausible direction, but model size alone should not be assumed to solve every problem. Task wording, stream structure, answer extraction and context length should be validated under a newly frozen protocol.

The second priority is fresh held-out evaluation. The attribution result should be tested on new entities, distractors and passage structures. Conversation studies should preserve both recent and old-evidence questions. Primary and secondary comparisons should be fixed before running the new data, with the correct paired unit and sufficient sample size.

The third priority is lower clustering cost. Candidate directions include less frequent regrouping, incremental summary updates and more efficient tensor kernels. Each change should retain the current correctness invariants and compare end-to-end time as well as retained storage. A faster summary that loses substantially more answers may not improve the practical trade-off.

Further work can study adaptive centroid allocation, combinations with KV quantization and layer- or head-specific budgets. These extensions introduce new interactions and require factorial controls. Compatibility with additional checkpoints and inference backends likewise needs targeted mask and cache tests.

The project should retain its strongest methodological property: mechanisms are allowed to fail their predictions. Future reports should preserve meaningful baselines, stopped gates and negative outcomes. Progress means improving the measured accuracy-memory-time trade-off under a credible protocol, not merely finding another isolated first-place cell. [3]''')

REFERENCES = [
'[1] C. Samant, D. Panchal, K. Shah, V. Rohira and P. Chawan. To Evict or to Merge? A Survey of LLM KV Cache Management Strategies and the SR-KV Framework. International Journal of Computer Sciences and Engineering, 14(9), 64–71, September 2026. DOI 10.26438/ijcse.v14i9.7546. Supplied publication.',
'[2] C. Samant, K. Shah, D. Panchal and V. Rohira. SR-KV Cache Management in LLMs. Final-year project presentation under Prof. Pramila M. Chawan, 18 October 2026. Supplied sixteen-page presentation.',
'[3] SR-KV project repository. Source, configurations, protocols and saved experimental records inspected for this report, 20 October 2026. Repository address recorded in HANDOFF.md: https://github.com/Dhruvp18/FYP-SR_KV. Local evidence includes src/, eval/, configs/defaults.yaml, PREREGISTRATION.md and results/.',
'[4] G. Xiao et al. Efficient Streaming Language Models with Attention Sinks. ICLR, 2024. Bibliographic reference in [1].',
'[5] Z. Zhang et al. H2O Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models. NeurIPS 36, 2023. Bibliographic reference in [1].',
'[6] Y. Li et al. SnapKV LLM Knows What You Are Looking for Before Generation. NeurIPS 37, 2024. Bibliographic reference in [1].',
'[7] Z. Liu et al. Scissorhands Exploiting the Persistence of Importance Hypothesis for LLM KV Cache Compression at Test Time. NeurIPS 36, 2023. Bibliographic reference in [1].',
'[8] J. Hu et al. CentroidKV Efficient Long-Context LLM Inference via KV Cache Clustering. arXiv 2506.11418, 2025. Bibliographic reference in [1].',
'[9] Y. Zhang et al. CaM Cache Merging for Memory-Efficient LLMs Inference. ICML, 2024. Bibliographic reference in [1].',
'[10] Z. Wan et al. D2O Dynamic Discriminative Operations for Efficient Long-Context Inference of Large Language Models. ICLR, 2025. Bibliographic reference in [1].',
'[11] Z. Wan et al. LOOK-M Look-Once Optimization in KV Cache for Efficient Multimodal Long-Context Inference. Findings of EMNLP, 2024. Bibliographic reference in [1].',
'[12] A. Liu et al. MiniCache KV Cache Compression in Depth Dimension for Large Language Models. NeurIPS 37, 2024. Bibliographic reference in [1].',
'[13] Z. Liu et al. KIVI A Tuning-Free Asymmetric 2bit Quantization for KV Cache. ICML, 2024. Bibliographic reference in [1].',
'[14] H. Kang et al. GEAR An Efficient Error Reduction Framework for KV Cache Compression in LLM Inference. PMLR 262, 2024. Bibliographic reference in [1].',
'[15] C. Hooper et al. KVQuant Towards 10 Million Context Length LLM Inference with KV Cache Quantization. NeurIPS 37, 2024. Bibliographic reference in [1].',
'[16] J. Ainslie et al. GQA Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. EMNLP, 2023. Bibliographic reference in [1].',
'[17] A. Liu et al. DeepSeek-V2 A Strong Economical and Efficient Mixture-of-Experts Language Model. arXiv 2405.04434, 2024. Bibliographic reference in [1].',
'[18] Z. Cai et al. PyramidKV Dynamic KV Cache Compression Based on Pyramidal Information Funneling. COLM, 2025. Bibliographic reference in [1].',
'[19] D. Yang et al. PyramidInfer Pyramid KV Cache Compression for High-Throughput LLM Inference. Findings of ACL, 2024. Bibliographic reference in [1].',
'[20] Y. Feng et al. Ada-KV Optimizing KV Cache Eviction by Adaptive Budget Allocation for Efficient LLM Inference. NeurIPS, 2025. Bibliographic reference in [1].',
'[21] G. Xiao et al. DuoAttention Efficient Long-Context LLM Inference with Retrieval and Streaming Heads. ICLR, 2025. Bibliographic reference in [1].',
'[22] J. Su et al. RoFormer Enhanced Transformer with Rotary Position Embedding. Neurocomputing 568, article 127063, 2024. Bibliographic reference in [1].'
]
