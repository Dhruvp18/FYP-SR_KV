// A small, deterministic, in-browser re-enactment of the compression step in
// src/caches/sr_kv.py + src/scoring.py + src/clustering.py, for the
// presentation's "method playground". It exists to make the ALGORITHM
// visible on ~60 words; it is NOT the research code and its outputs are not
// results. The live demo (/demo) runs the real classes against a real model.
//
// Mirrors the real algorithm's structure exactly:
//   1. protect n_sink initial tokens and the obs_window most recent tokens
//   2. reserve C = round(centroid_frac * B) slots for centroids (if clustering)
//   3. score candidates: a_i = maxpool(attn)/max, r_i = exp(-lambda*(t_now-t_i))
//      I_i = alpha*a_i + beta*r_i    (beta*r only if use_recency)
//   4. keep the top (B - sink - window - C) candidates verbatim
//   5. rest -> spherical k-means (4 iters) into C centroids at an
//      attention-weighted RoPE position, or hard-evicted if !use_clustering
// Scaled for a 60-token toy: sink=2, window=6, lambda=0.08 (the real
// lambda=0.001 is tuned for 8k-token contexts).

export type SimMethod = "full" | "streaming_llm" | "snapkv_unified" | "recency_hard_evict" | "centroid_merge" | "sr_kv";

export type TokStatus = "sink" | "window" | "top" | "folded" | "evicted" | "kept";

export interface SimToken {
  id: number;
  text: string;
  attn: number; // raw synthetic observation-window attention
  angle: number; // un-rotated key direction (radians), for clustering
  topic: Topic;
}

export type Topic = "fact" | "weather" | "office" | "travel" | "filler" | "punct";

export interface Centroid {
  id: number;
  members: number[]; // token ids
  position: number; // assigned RoPE position
  weight: number; // = members.length
}

export interface SimResult {
  status: TokStatus[];
  score: number[]; // final importance I_i (0 for protected / non-candidates)
  attnNorm: number[]; // a_i
  recency: number[]; // r_i (only meaningful if use_recency)
  clusterOf: number[]; // centroid id or -1
  centroids: Centroid[];
  budget: number;
  nTop: number;
  nCentroidSlots: number;
  stats: { n_tokens_cached: number; n_tokens_evicted: number; n_centroids: number; budget_used_pct: number };
  seen: number;
}

export const SIM_PARAMS = { n_sink: 2, window: 6, alpha: 2.0, beta: 0.3, lambda: 0.08, centroid_frac: 0.125, pool: 3 };

// The passage: a hidden fact ("Mira -> red team") restated 3 times in
// different words, scattered among unrelated filler - the same structure as
// the attribution task (eval/gist_mcq.py), shrunk to fit a slide.
const PASSAGE: [string, Topic][] = [
  ["<s>", "punct"], ["Notes", "filler"], [":", "punct"],
  ["Mira", "fact"], ["joined", "fact"], ["the", "filler"], ["red", "fact"], ["team", "fact"], [".", "punct"],
  ["Spring", "weather"], ["was", "filler"], ["mild", "weather"], ["and", "filler"], ["rainy", "weather"], [".", "punct"],
  ["Lunch", "office"], ["ran", "office"], ["late", "office"], ["on", "filler"], ["Monday", "office"], [".", "punct"],
  ["Later", "filler"], [",", "punct"], ["Mira", "fact"], ["wore", "fact"], ["red", "fact"], ["badges", "fact"], [".", "punct"],
  ["Trains", "travel"], ["to", "filler"], ["Pune", "travel"], ["were", "filler"], ["delayed", "travel"], [".", "punct"],
  ["Clouds", "weather"], ["cleared", "weather"], ["by", "filler"], ["noon", "weather"], [".", "punct"],
  ["Records", "fact"], ["list", "fact"], ["Mira", "fact"], ["under", "fact"], ["red", "fact"], [".", "punct"],
  ["The", "filler"], ["printer", "office"], ["jammed", "office"], ["twice", "office"], [".", "punct"],
  ["Flights", "travel"], ["resumed", "travel"], ["on", "filler"], ["Friday", "travel"], [".", "punct"],
];

const TOPIC_ANGLE: Record<Topic, number> = {
  fact: 0.4,
  weather: 1.9,
  office: 3.3,
  travel: 4.5,
  filler: 5.6,
  punct: 5.9,
};

// Deterministic PRNG (mulberry32) so every presentation shows the same thing.
function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function buildTokens(): SimToken[] {
  const r = rng(1234);
  return PASSAGE.map(([text, topic], id) => {
    // Attention seen from the END of the passage (question not yet asked):
    // recent text and sentence boundaries draw attention; the fact's
    // restatements are individually unremarkable - the whole point.
    const base =
      topic === "punct" ? 0.45 : topic === "fact" ? 0.32 : topic === "filler" ? 0.12 : 0.28;
    const recencyBump = 0.35 * Math.exp(-(PASSAGE.length - 1 - id) / 10);
    const attn = Math.max(0.02, base + recencyBump + (r() - 0.5) * 0.3);
    const angle = TOPIC_ANGLE[topic] + (r() - 0.5) * 0.5;
    return { id, text, attn, angle, topic };
  });
}

export const TOKENS = buildTokens();

function maxpool(x: number[], k: number): number[] {
  const h = Math.floor(k / 2);
  return x.map((_, i) => {
    let m = -Infinity;
    for (let j = Math.max(0, i - h); j <= Math.min(x.length - 1, i + h); j++) m = Math.max(m, x[j]);
    return m;
  });
}

export function simulate(
  method: SimMethod,
  budgetFrac: number,
  ropeMode: "latest" | "earliest" | "attn_weighted" = "attn_weighted",
  tokens: SimToken[] = TOKENS,
): SimResult {
  const N = tokens.length;
  const P = SIM_PARAMS;
  const tNow = N - 1;
  const status: TokStatus[] = new Array(N).fill("kept");
  const score = new Array(N).fill(0);
  const clusterOf = new Array(N).fill(-1);
  const pooled = maxpool(tokens.map((t) => t.attn), P.pool);
  const mx = Math.max(...pooled) + 1e-6;
  const attnNorm = pooled.map((v) => v / mx);
  const recency = tokens.map((_, i) => Math.exp(-P.lambda * (tNow - i)));

  const finish = (centroids: Centroid[], B: number, nTop: number, C: number): SimResult => {
    const individual = status.filter((s) => s !== "folded" && s !== "evicted").length;
    const cached = individual + centroids.length;
    const evicted = status.filter((s) => s === "folded" || s === "evicted").length;
    return {
      status,
      score,
      attnNorm,
      recency,
      clusterOf,
      centroids,
      budget: B,
      nTop,
      nCentroidSlots: C,
      seen: N,
      stats: {
        n_tokens_cached: cached,
        n_tokens_evicted: evicted,
        n_centroids: centroids.length,
        budget_used_pct: Math.round((100 * cached) / B),
      },
    };
  };

  if (method === "full") return finish([], N, N, 0);

  const B = Math.max(P.n_sink + P.window + 2, Math.round(budgetFrac * N));

  if (method === "streaming_llm") {
    // sink + sliding window, purely positional - never looks at content.
    for (let i = 0; i < N; i++) {
      if (i < P.n_sink) status[i] = "sink";
      else if (i >= N - (B - P.n_sink)) status[i] = "window";
      else status[i] = "evicted";
    }
    return finish([], B, 0, 0);
  }

  const useRecency = method === "sr_kv" || method === "recency_hard_evict";
  const useClustering = method === "sr_kv" || method === "centroid_merge";

  const C = useClustering ? Math.max(2, Math.round(P.centroid_frac * B)) : 0;
  const nTop = Math.max(0, B - P.n_sink - P.window - C);

  const candidates: number[] = [];
  for (let i = 0; i < N; i++) {
    if (i < P.n_sink) status[i] = "sink";
    else if (i >= N - P.window) status[i] = "window";
    else candidates.push(i);
  }
  for (const i of candidates) {
    score[i] = P.alpha * attnNorm[i] + (useRecency ? P.beta * recency[i] : 0);
  }
  const ranked = [...candidates].sort((a, b) => score[b] - score[a] || a - b);
  const top = new Set(ranked.slice(0, nTop));
  const rest = candidates.filter((i) => !top.has(i));
  for (const i of top) status[i] = "top";

  if (!useClustering || rest.length === 0) {
    for (const i of rest) status[i] = "evicted";
    return finish([], B, nTop, 0);
  }

  // Spherical k-means on un-rotated key directions, fixed k, 4 iterations.
  const k = Math.min(C, rest.length);
  const vec = rest.map((i) => [Math.cos(tokens[i].angle), Math.sin(tokens[i].angle)]);
  // deterministic init: evenly spaced over the rest (by position)
  let mu = Array.from({ length: k }, (_, c) => vec[Math.floor(((c + 0.5) * rest.length) / k)].slice());
  let assign = new Array(rest.length).fill(0);
  for (let it = 0; it < 4; it++) {
    assign = vec.map((v) => {
      let best = 0;
      let bs = -Infinity;
      mu.forEach((m, c) => {
        const s = v[0] * m[0] + v[1] * m[1];
        if (s > bs) {
          bs = s;
          best = c;
        }
      });
      return best;
    });
    mu = mu.map((m, c) => {
      let x = 0;
      let y = 0;
      vec.forEach((v, j) => {
        if (assign[j] === c) {
          x += v[0];
          y += v[1];
        }
      });
      const n = Math.hypot(x, y);
      return n > 0 ? [x / n, y / n] : m;
    });
  }

  const centroids: Centroid[] = [];
  for (let c = 0; c < k; c++) {
    const members = rest.filter((_, j) => assign[j] === c);
    if (members.length === 0) continue;
    const w = members.map((i) => Math.max(0, attnNorm[i]));
    const ws = w.reduce((a, b) => a + b, 0);
    let position: number;
    if (ropeMode === "latest") position = Math.max(...members);
    else if (ropeMode === "earliest") position = Math.min(...members);
    else position = ws > 0 ? Math.round(members.reduce((a, i, j) => a + w[j] * i, 0) / ws) : Math.round((members[0] + members[members.length - 1]) / 2);
    const id = centroids.length;
    centroids.push({ id, members, position, weight: members.length });
    for (const i of members) {
      status[i] = "folded";
      clusterOf[i] = id;
    }
  }
  return finish(centroids, B, nTop, C);
}

// Where did the hidden fact end up? Used for the "fact survival" readout.
export function factSurvival(res: SimResult, tokens: SimToken[] = TOKENS) {
  const ids = tokens.filter((t) => t.topic === "fact").map((t) => t.id);
  let kept = 0;
  let folded = 0;
  let evicted = 0;
  for (const i of ids) {
    const s = res.status[i];
    if (s === "folded") folded++;
    else if (s === "evicted") evicted++;
    else kept++;
  }
  return { total: ids.length, kept, folded, evicted };
}

export const CLUSTER_COLORS = ["#a78bfa", "#f472b6", "#38bdf8", "#facc15", "#4ade80", "#fb923c"];
