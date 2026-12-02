// Every number the presentation shows, in one reviewable place.
//
// Sources (do not change a number here without re-checking its source):
//   EXP1, EXP1_*      final_report/main.tex  tab:attr, tab:boot; results_extra.tex tab:paired, tab:attr_cache, tab:attr_time
//   EXP2, EXP2_*      final_report/main.tex  tab:stream, tab:mem; results_extra.tex tab:stream_detail, tab:stream_scen
//   CONVERSATION      results/conversation_pilot_v1/pilot_analysis.json (10/20%)
//                     results/conversation_pilot_30_40_v1/pilot_analysis.json (30/40%)
//   CONSENSUS         results/consensus_update_v1/pilot_analysis.json + experiments/consensus_update_status.md
//   ROPE_PHASE4       configs/defaults.yaml rope_position_mode_evidence
//   ALPHA_BETA_SWEEP  configs/defaults.yaml (Phase 6 NIAH sweep)
//   QWEN_*            final_report/main.tex sec:kvmem

export type MethodId = "full" | "streaming_llm" | "snapkv_unified" | "recency_hard_evict" | "centroid_merge" | "sr_kv";

export const METHOD_LABEL: Record<MethodId, string> = {
  full: "Full cache",
  streaming_llm: "StreamingLLM",
  snapkv_unified: "SnapKV",
  recency_hard_evict: "Recency-only",
  centroid_merge: "Centroid merge",
  sr_kv: "SR-KV",
};

export const METHOD_COLOR: Record<MethodId, string> = {
  full: "var(--lane-full)",
  streaming_llm: "var(--lane-streaming)",
  snapkv_unified: "var(--lane-hard)",
  recency_hard_evict: "var(--lane-recency)",
  centroid_merge: "var(--lane-merge)",
  sr_kv: "var(--lane-srkv)",
};

// The unified class: which flags produce which method (README.md table).
export const METHOD_FLAGS: Partial<Record<MethodId, { use_recency: boolean; use_clustering: boolean }>> = {
  snapkv_unified: { use_recency: false, use_clustering: false },
  recency_hard_evict: { use_recency: true, use_clustering: false },
  centroid_merge: { use_recency: false, use_clustering: true },
  sr_kv: { use_recency: true, use_clustering: true },
};

// --- KV memory arithmetic (Qwen2.5-1.5B-Instruct) -------------------------
export const QWEN = { L: 28, H_kv: 2, d_kv: 128, P: 2 };
export const BYTES_PER_TOKEN = 2 * QWEN.L * QWEN.H_kv * QWEN.d_kv * QWEN.P; // 28,672 B = 28 KiB
export const MIB_PER_TOKEN = BYTES_PER_TOKEN / 1024 / 1024;

// --- Experiment 1: attribution retrieval, 8,192-token passage, 50 Q/budget --
export const EXP1 = {
  full: 84,
  chance: 25,
  rows: [
    { id: "snapkv_unified" as MethodId, b10: 18, b15: 22 },
    { id: "centroid_merge" as MethodId, b10: 18, b15: 18 },
    { id: "sr_kv" as MethodId, b10: 28, b15: 30 },
  ],
};

export const EXP1_BOOT = [
  { label: "SR-KV − SnapKV", budget: "10%", diff: 10, lo: 2, hi: 20 },
  { label: "SR-KV − Centroid", budget: "10%", diff: 10, lo: 2, hi: 18 },
  { label: "SR-KV − SnapKV", budget: "15%", diff: 8, lo: -2, hi: 20 },
  { label: "SR-KV − Centroid", budget: "15%", diff: 12, lo: 4, hi: 22 },
];

// both correct / SR-KV only / baseline only / both wrong (sums to 50)
export const EXP1_PAIRED = [
  { budget: "10%", baseline: "snapkv_unified" as MethodId, both: 9, srkvOnly: 5, baseOnly: 0, neither: 36 },
  { budget: "10%", baseline: "centroid_merge" as MethodId, both: 9, srkvOnly: 5, baseOnly: 0, neither: 36 },
  { budget: "15%", baseline: "snapkv_unified" as MethodId, both: 9, srkvOnly: 6, baseOnly: 2, neither: 33 },
  { budget: "15%", baseline: "centroid_merge" as MethodId, both: 9, srkvOnly: 6, baseOnly: 0, neither: 35 },
];

export const EXP1_CACHE = [
  { budget: "100%", method: "Full cache", slots: 8264, centroids: 0, mib: 226.0 },
  { budget: "15%", method: "SnapKV", slots: 1232, centroids: 0, mib: 33.7 },
  { budget: "15%", method: "SR-KV", slots: 1232, centroids: 154, mib: 33.7 },
  { budget: "10%", method: "SnapKV", slots: 822, centroids: 0, mib: 22.5 },
  { budget: "10%", method: "SR-KV", slots: 822, centroids: 103, mib: 22.5 },
];

export const EXP1_TIME = { snapkv10: 20.94, srkv10: 21.56, snapkv15: 21.12, srkv15: 21.65, full: 21.2 };

// --- Experiment 2: streaming service logs, 512-slot cap, 12 checkpoints ----
export const EXP2 = [
  { id: "full" as MethodId, correct: 6, f1: 0.373, missed: 0.6, mib: 166.88, ingest: 0.64, answer: 0.373 },
  { id: "streaming_llm" as MethodId, correct: 3, f1: 0.162, missed: 0.9, mib: 14.0, ingest: 0.574, answer: 0.361 },
  { id: "snapkv_unified" as MethodId, correct: 3, f1: 0.162, missed: 0.9, mib: 14.0, ingest: 0.708, answer: 0.485 },
  { id: "centroid_merge" as MethodId, correct: 4, f1: 0.3, missed: 0.8, mib: 14.0, ingest: 1.647, answer: 1.035 },
  { id: "recency_hard_evict" as MethodId, correct: 5, f1: 0.313, missed: 0.7, mib: 14.0, ingest: 0.733, answer: 0.466 },
  { id: "sr_kv" as MethodId, correct: 5, f1: 0.313, missed: 0.7, mib: 14.0, ingest: 1.659, answer: 0.953 },
];

export const EXP2_SCENARIOS = ["Persistent", "Recovery", "Recurrence", "Handoff"] as const;
export const EXP2_SCEN: { id: MethodId; v: [number, number, number, number] }[] = [
  { id: "full", v: [0.33, 0.33, 1.0, 0.33] },
  { id: "streaming_llm", v: [0.0, 0.33, 0.67, 0.0] },
  { id: "snapkv_unified", v: [0.0, 0.33, 0.67, 0.0] },
  { id: "centroid_merge", v: [0.0, 0.67, 0.67, 0.0] },
  { id: "recency_hard_evict", v: [0.33, 0.33, 1.0, 0.0] },
  { id: "sr_kv", v: [0.33, 0.33, 1.0, 0.0] },
];
export const EXP2_FULL_TOKENS = 6103;

// --- Application pilot: conversation state (support chat) -----------------
// accuracy = mean of the two question types; "current" = corrected destination,
// "old" = unchanged early constraint. Full cache = 1.00 everywhere.
export const CONV_BUDGETS = [10, 20, 30, 40] as const;
export const CONVERSATION: { id: MethodId; acc: number[]; current: number[]; old: number[]; compressS: number }[] = [
  { id: "streaming_llm", acc: [0.27, 0.4, 0.52, 0.62], current: [0.22, 0.48, 0.76, 1.0], old: [0.32, 0.32, 0.28, 0.24], compressS: 0.15 },
  { id: "snapkv_unified", acc: [0.68, 0.85, 0.93, 0.98], current: [0.6, 0.76, 0.88, 0.96], old: [0.76, 0.94, 0.98, 1.0], compressS: 0.36 },
  { id: "recency_hard_evict", acc: [0.46, 0.62, 0.79, 0.91], current: [0.52, 0.66, 0.82, 0.94], old: [0.4, 0.58, 0.76, 0.88], compressS: 0.36 },
  { id: "sr_kv", acc: [0.45, 0.73, 0.88, 0.97], current: [0.48, 0.68, 0.82, 0.94], old: [0.42, 0.78, 0.94, 1.0], compressS: 1.33 },
];

// --- Application pilot: consensus-reinforced correction --------------------
export const CONSENSUS_N = [1, 3, 5] as const;
export const CONSENSUS: Record<"0.1" | "0.2", { id: MethodId; v: [number, number, number] }[]> = {
  "0.1": [
    { id: "streaming_llm", v: [0.28, 0.28, 0.96] },
    { id: "snapkv_unified", v: [0.16, 0.34, 0.76] },
    { id: "recency_hard_evict", v: [0.22, 0.32, 0.76] },
    { id: "centroid_merge", v: [0.26, 0.28, 0.74] },
    { id: "sr_kv", v: [0.22, 0.36, 0.72] },
  ],
  "0.2": [
    { id: "streaming_llm", v: [0.04, 0.02, 1.0] },
    { id: "snapkv_unified", v: [0.38, 0.88, 0.98] },
    { id: "recency_hard_evict", v: [0.16, 0.68, 1.0] },
    { id: "centroid_merge", v: [0.4, 0.82, 1.0] },
    { id: "sr_kv", v: [0.32, 0.58, 1.0] },
  ],
};
export const CONSENSUS_DIFF = { "0.1": [0.0, 0.04, -0.04], "0.2": [0.16, -0.1, 0.0] };

// --- Development-phase findings ------------------------------------------
export const ROPE_PHASE4 = [
  { mode: "latest", acc: 76 },
  { mode: "earliest", acc: 76 },
  { mode: "attn_weighted", acc: 77 },
];

export const ALPHA_BETA_SWEEP = {
  alphas: [0.5, 1.0, 2.0],
  betas: [0.0, 0.3, 0.6],
  // rows = beta, cols = alpha, NIAH accuracy (both contexts)
  grid: [
    [1.0, 1.0, 1.0],
    [0.433, 0.5, 0.833],
    [0.367, 0.433, 0.5],
  ],
};

export const DEFAULTS = {
  alpha: 2.0,
  beta: 0.3,
  lambda: 0.001,
  obs_window: 32,
  pool_kernel: 7,
  n_sink: 4,
  centroid_frac: 0.125,
  rope_position_mode: "attn_weighted",
};
