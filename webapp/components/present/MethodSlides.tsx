"use client";

import { AnimatePresence, motion } from "framer-motion";
import { useEffect, useMemo, useState } from "react";
import { METHOD_COLOR, METHOD_FLAGS, METHOD_LABEL, MethodId } from "@/lib/results";
import { CLUSTER_COLORS, factSurvival, SIM_PARAMS, simulate, SimMethod, SimResult, TOKENS } from "@/lib/simulator";
import { Card, Pill, Segmented, SlideFrame, Switch } from "./ui";

const ALL: SimMethod[] = ["full", "streaming_llm", "snapkv_unified", "recency_hard_evict", "centroid_merge", "sr_kv"];

const MECH: Record<MethodId, { one: string; how: string; risk: string }> = {
  full: {
    one: "Keep everything.",
    how: "Every token's key and value stays in the cache, individually, forever.",
    risk: "Memory grows without bound — this is the reference, not a solution.",
  },
  streaming_llm: {
    one: "Sinks + sliding window.",
    how: "Pins the first few 'attention sink' tokens and keeps a window of the most recent ones. Purely positional — never looks at content.",
    risk: "Anything in the middle is gone, however important.",
  },
  snapkv_unified: {
    one: "Score by attention, drop the rest.",
    how: "Scores each token by the attention it receives from a short observation window of recent queries, keeps the top-k, hard-evicts the rest.",
    risk: "A fact that drew little attention before the question existed is dropped forever.",
  },
  recency_hard_evict: {
    one: "Attention + recency, drop the rest.",
    how: "Same as SnapKV but the importance score adds an exponential recency term β·e^(−λ·age). Still hard-evicts.",
    risk: "Recency helps for 'latest state' questions but pushes out early facts.",
  },
  centroid_merge: {
    one: "Score by attention, merge the rest.",
    how: "Keeps the top-k verbatim; instead of deleting the remainder, clusters it (spherical k-means) into a few centroid slots.",
    risk: "Averaging blurs exact detail — a centroid can't reproduce a verbatim token.",
  },
  sr_kv: {
    one: "Attention + recency, merge the rest.",
    how: "Our method: window attention + recency decides what stays verbatim; everything else is summarised into RoPE-exact centroids.",
    risk: "Clustering costs time (≈2× SnapKV in streaming); merged slots are still lossy.",
  },
};

/* --------------------------------------------------------- shared tokens */

type Phase = 0 | 1 | 2 | 3 | 4 | 5 | 6;

const PHASES: { title: string; text: (m: SimMethod) => string }[] = [
  { title: "Read", text: () => "The model reads the passage. Hidden inside: one fact (“Mira → red team”) restated three times in different words. The question has NOT been asked yet." },
  {
    title: "Protect",
    text: (m) =>
      m === "streaming_llm"
        ? "StreamingLLM pins the first tokens (attention sinks) and the most recent window — chosen by position only."
        : `Always kept: ${SIM_PARAMS.n_sink} sink tokens at the start and the ${SIM_PARAMS.window} most recent tokens (the observation window).`,
  },
  { title: "Attention", text: () => "Each candidate is scored by how much attention the observation-window queries pay it: a = maxpool(attn) / max. Only a [window × seq] matrix — never [seq × seq] like H2O." },
  {
    title: "Recency",
    text: (m) =>
      m === "sr_kv" || m === "recency_hard_evict"
        ? "use_recency=True → add β·e^(−λ·age). Score I = α·a + β·r. Newer tokens get a smooth boost."
        : "use_recency=False → β term is a constant offset, so ranking is attention-only (exactly SnapKV scoring).",
  },
  { title: "Select", text: () => "The highest-scoring candidates fill the remaining verbatim slots of the budget." },
  {
    title: "Merge / evict",
    text: (m) =>
      m === "sr_kv" || m === "centroid_merge"
        ? "use_clustering=True → the leftovers are un-rotated, grouped by spherical k-means (4 iters) and averaged into centroid slots — nothing vanishes entirely."
        : "use_clustering=False → the leftovers are hard-evicted. Gone for good.",
  },
  { title: "Cache", text: () => "The compressed cache — exactly B slots in every layer (HuggingFace builds one mask per forward pass, so lengths must match)." },
];

function tileStyle(res: SimResult, i: number, phase: Phase, method: SimMethod) {
  const s = res.status[i];
  const tok = TOKENS[i];
  const isFact = tok.topic === "fact";
  const base: React.CSSProperties = {};
  let cls = "border-border bg-panel-2 text-text";
  if (method === "full") return { cls: "border-border bg-panel-2 text-text", style: base };
  if (phase >= 1 && (s === "sink" || s === "window")) {
    cls = "text-text";
    base.borderColor = "var(--lane-streaming)";
    base.background = "color-mix(in srgb, var(--lane-streaming) 16%, var(--panel-2))";
  }
  if (method === "streaming_llm" && phase >= 5 && s === "evicted") {
    cls = "border-border-soft bg-transparent text-text-faint line-through opacity-35";
  }
  if (method !== "streaming_llm") {
    if (phase >= 4 && s === "top") {
      base.borderColor = METHOD_COLOR[method];
      base.background = `color-mix(in srgb, ${METHOD_COLOR[method]} 18%, var(--panel-2))`;
    }
    if (phase >= 5 && s === "evicted") cls = "border-border-soft bg-transparent text-text-faint line-through opacity-35";
    if (phase >= 5 && s === "folded") {
      const c = CLUSTER_COLORS[res.clusterOf[i] % CLUSTER_COLORS.length];
      base.borderColor = c;
      base.background = `color-mix(in srgb, ${c} 22%, transparent)`;
      base.borderStyle = "dashed";
    }
  }
  if (isFact) base.boxShadow = "0 0 0 1px var(--lane-full) inset";
  return { cls, style: base };
}

function TokenGrid({ res, phase, method, size = "md" }: { res: SimResult; phase: Phase; method: SimMethod; size?: "md" | "sm" }) {
  const maxScore = Math.max(...res.score, 1e-6);
  return (
    <div className="flex flex-wrap gap-1.5">
      {TOKENS.map((t, i) => {
        const { cls, style } = tileStyle(res, i, phase, method);
        const cand = res.status[i] !== "sink" && res.status[i] !== "window";
        const scored = method !== "full" && method !== "streaming_llm" && cand;
        const a = (SIM_PARAMS.alpha * res.attnNorm[i]) / maxScore;
        const total = res.score[i] / maxScore;
        return (
          <motion.div
            key={t.id}
            initial={{ opacity: 0, y: 10, scale: 0.9 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            transition={{ delay: phase === 0 ? i * 0.025 : 0, duration: 0.3 }}
            className={`relative flex flex-col items-center rounded-md border px-1.5 pb-1 pt-0.5 transition-all duration-500 ${cls}`}
            style={style}
            title={`pos ${i} · ${res.status[i]}`}
          >
            <span className={`font-mono ${size === "sm" ? "text-[11px]" : "text-[13px]"}`}>{t.text}</span>
            <div className="relative mt-0.5 h-1.5 w-full overflow-hidden rounded-full bg-bg/70">
              {scored && phase >= 2 && (
                <motion.div
                  className="absolute inset-y-0 left-0 rounded-full"
                  style={{ background: "var(--lane-hard)" }}
                  initial={{ width: 0 }}
                  animate={{ width: `${Math.min(100, 100 * a)}%` }}
                  transition={{ duration: 0.6, delay: phase === 2 ? i * 0.012 : 0 }}
                />
              )}
              {scored && phase >= 3 && total > a && (
                <motion.div
                  className="absolute inset-y-0 rounded-full"
                  style={{ background: "var(--lane-recency)", left: `${Math.min(100, 100 * a)}%` }}
                  initial={{ width: 0 }}
                  animate={{ width: `${Math.max(0, Math.min(100, 100 * (total - a)))}%` }}
                  transition={{ duration: 0.6, delay: phase === 3 ? i * 0.012 : 0 }}
                />
              )}
            </div>
          </motion.div>
        );
      })}
    </div>
  );
}

function CacheRow({ res, method }: { res: SimResult; method: SimMethod }) {
  type Slot = { key: string; pos: number; text: string; centroid?: { id: number; n: number; members: string[] } };
  const slots: Slot[] = [];
  TOKENS.forEach((t, i) => {
    const s = res.status[i];
    if (s !== "folded" && s !== "evicted") slots.push({ key: `t${i}`, pos: i, text: t.text });
  });
  res.centroids.forEach((c) =>
    slots.push({ key: `c${c.id}`, pos: c.position + 0.5, text: "", centroid: { id: c.id, n: c.weight, members: c.members.map((m) => TOKENS[m].text) } }),
  );
  slots.sort((a, b) => a.pos - b.pos);
  return (
    <div className="flex flex-wrap gap-1.5">
      {slots.map((s, i) =>
        s.centroid ? (
          <motion.div
            key={s.key}
            initial={{ opacity: 0, scale: 0.4, y: -30 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            transition={{ type: "spring", stiffness: 260, damping: 18, delay: 0.02 * i }}
            className="relative flex items-center gap-1 rounded-md border-2 px-1.5 py-0.5"
            style={{
              borderColor: CLUSTER_COLORS[s.centroid.id % CLUSTER_COLORS.length],
              background: `color-mix(in srgb, ${CLUSTER_COLORS[s.centroid.id % CLUSTER_COLORS.length]} 25%, transparent)`,
            }}
            title={`centroid of: ${s.centroid.members.join(" ")}`}
          >
            <span className="text-[13px]">◉</span>
            <span className="max-w-[140px] truncate font-mono text-[11px] text-text">{s.centroid.members.slice(0, 3).join("+")}…</span>
            <span className="rounded bg-bg/70 px-1 font-mono text-[10px] font-bold text-text">×{s.centroid.n}</span>
          </motion.div>
        ) : (
          <motion.div
            key={s.key}
            initial={{ opacity: 0, y: -20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.015 * i }}
            className="rounded-md border px-1.5 py-0.5 font-mono text-[12px] text-text"
            style={{
              borderColor: TOKENS[s.pos]?.topic === "fact" ? "var(--lane-full)" : `color-mix(in srgb, ${METHOD_COLOR[method]} 50%, var(--border))`,
            }}
          >
            {s.text}
          </motion.div>
        ),
      )}
    </div>
  );
}

function StatsBox({ res }: { res: SimResult }) {
  const s = res.stats;
  const lhs = res.seen;
  const rhs = s.n_tokens_evicted + (s.n_tokens_cached - s.n_centroids);
  return (
    <div className="rounded-xl border border-border bg-bg/60 p-3 font-mono text-[12px] leading-relaxed">
      <div className="text-text-faint">cache.get_stats()</div>
      {(
        [
          ["n_tokens_cached", s.n_tokens_cached],
          ["n_tokens_evicted", s.n_tokens_evicted],
          ["n_centroids", s.n_centroids],
          ["budget_used_pct", `${s.budget_used_pct}.0`],
        ] as const
      ).map(([k, v]) => (
        <div key={k} className="flex justify-between gap-4">
          <span className="text-text-dim">&quot;{k}&quot;</span>
          <motion.span key={String(v)} initial={{ color: "#5eead4", scale: 1.2 }} animate={{ color: "#ededef", scale: 1 }} className="text-text">
            {v}
          </motion.span>
        </div>
      ))}
      <div className="mt-2 border-t border-border pt-2 text-[11px] text-text-dim">
        conservation: seen {lhs} = evicted {s.n_tokens_evicted} + (cached {s.n_tokens_cached} − centroids {s.n_centroids})
        <span className="ml-1" style={{ color: lhs === rhs ? "var(--good)" : "var(--danger)" }}>
          {lhs === rhs ? "✓" : "✗"}
        </span>
      </div>
    </div>
  );
}

/* ---------------------------------------------------------- PLAYGROUND */

export function PlaygroundSlide() {
  const [method, setMethod] = useState<SimMethod>("sr_kv");
  const [budget, setBudget] = useState(0.35);
  const [phase, setPhase] = useState<Phase>(0);
  const [playing, setPlaying] = useState(true);
  const res = useMemo(() => simulate(method, budget), [method, budget]);
  const lastPhase: Phase = 6;

  useEffect(() => {
    if (!playing || phase >= lastPhase) return;
    const t = setTimeout(() => {
      setPhase((p) => (p + 1) as Phase);
      if (phase + 1 >= lastPhase) setPlaying(false);
    }, phase === 0 ? 2400 : 1900);
    return () => clearTimeout(t);
  }, [playing, phase]);

  function restart(m: SimMethod = method, b = budget) {
    setMethod(m);
    setBudget(b);
    setPhase(0);
    setPlaying(true);
  }

  const effPhase: Phase = method === "full" ? 0 : method === "streaming_llm" && phase >= 2 && phase < 5 ? 1 : phase;
  const fact = factSurvival(res);
  const color = METHOD_COLOR[method];

  return (
    <SlideFrame
      kicker="04 · Method playground"
      title={
        <>
          Watch <span style={{ color }}>{METHOD_LABEL[method]}</span> compress a passage, step by step
        </>
      }
      wide
    >
      <div className="grid h-full min-h-0 gap-4 xl:grid-cols-[1fr_300px]">
        <div className="flex min-h-0 flex-col gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <Segmented
              options={ALL.map((m) => ({ label: METHOD_LABEL[m], value: m }))}
              value={method}
              onChange={(m) => restart(m)}
              color={color}
            />
            <div className="flex items-center gap-2 text-[12.5px] text-text-dim">
              budget
              <input
                type="range"
                min={0.25}
                max={0.6}
                step={0.05}
                value={budget}
                disabled={method === "full"}
                onChange={(e) => restart(method, Number(e.target.value))}
                className="w-28 accent-[var(--lane-srkv)]"
              />
              <span className="w-36 whitespace-nowrap font-mono text-text">
                {method === "full" ? "100%" : `${Math.round(budget * 100)}% = ${res.budget} slots`}
              </span>
            </div>
          </div>

          {/* phase stepper */}
          <div className="flex flex-wrap items-center gap-1.5">
            {PHASES.map((p, i) => (
              <button
                key={p.title}
                onClick={() => {
                  setPlaying(false);
                  setPhase(i as Phase);
                }}
                className="relative rounded-lg border px-2.5 py-1 text-[12px] font-semibold transition-colors"
                style={{
                  borderColor: i <= phase ? color : "var(--border)",
                  color: i === phase ? "var(--bg)" : i < phase ? "var(--text)" : "var(--text-faint)",
                  background: i === phase ? color : "transparent",
                }}
              >
                {i + 1}. {p.title}
              </button>
            ))}
            <button
              onClick={() => (phase >= lastPhase ? restart() : setPlaying((p) => !p))}
              className="ml-auto rounded-lg bg-text px-3 py-1 text-[12px] font-bold text-bg"
            >
              {phase >= lastPhase ? "↺ replay" : playing ? "❚❚ pause" : "▶ play"}
            </button>
          </div>

          <AnimatePresence mode="wait">
            <motion.p
              key={`${method}-${phase}`}
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              className="min-h-[44px] rounded-xl border-l-4 bg-panel px-4 py-2 text-[14px] leading-snug text-text"
              style={{ borderColor: color }}
            >
              {method === "full" ? MECH.full.how + " Nothing to compress — this is the cost we are trying to cut." : PHASES[phase].text(method)}
            </motion.p>
          </AnimatePresence>

          <Card className="min-h-0 flex-1 overflow-auto">
            <div className="mb-2 flex items-center justify-between text-[11.5px] text-text-faint">
              <span>passage ({TOKENS.length} tokens) — orange outline = the hidden fact</span>
              <span className="flex gap-3">
                <span><span className="text-lane-hard">■</span> attention</span>
                <span><span className="text-lane-recency">■</span> recency</span>
                <span><span className="text-lane-streaming">■</span> protected</span>
              </span>
            </div>
            <TokenGrid key={method} res={res} phase={effPhase} method={method} />
            <AnimatePresence>
              {(phase >= 6 || method === "full") && (
                <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} className="mt-4 border-t border-border pt-3">
                  <div className="mb-2 flex items-center gap-2 text-[12px] font-semibold text-text">
                    ↓ compressed KV cache
                    <Pill color={color}>{res.stats.n_tokens_cached} slots</Pill>
                    {res.stats.n_centroids > 0 && <Pill color="var(--lane-merge)">{res.stats.n_centroids} centroids</Pill>}
                  </div>
                  <CacheRow res={res} method={method} />
                </motion.div>
              )}
            </AnimatePresence>
          </Card>
        </div>

        <div className="flex min-h-0 flex-col gap-3 overflow-auto">
          <Card accent={color}>
            <div className="text-[18px] font-bold" style={{ color }}>
              {METHOD_LABEL[method]}
            </div>
            <div className="text-[13px] font-semibold text-text">{MECH[method].one}</div>
            <p className="mt-1.5 text-[12.5px] leading-relaxed text-text-dim">{MECH[method].how}</p>
            <p className="mt-2 text-[12px] leading-relaxed text-danger/90">⚠ {MECH[method].risk}</p>
            {METHOD_FLAGS[method] && (
              <div className="mt-2 rounded-lg bg-bg/60 px-2.5 py-1.5 font-mono text-[11px] text-text-dim">
                SRKVCache(use_recency={String(METHOD_FLAGS[method]!.use_recency)}, use_clustering={String(METHOD_FLAGS[method]!.use_clustering)})
              </div>
            )}
          </Card>
          <Card>
            <div className="mb-2 text-[12.5px] font-semibold text-text">Where did the fact go?</div>
            <div className="flex h-5 overflow-hidden rounded-md">
              {(
                [
                  [fact.kept, "var(--good)", "verbatim"],
                  [phase >= 5 || method === "full" ? fact.folded : 0, "var(--lane-merge)", "in a centroid"],
                  [phase >= 5 && method !== "full" ? fact.evicted : 0, "var(--danger)", "evicted"],
                ] as const
              ).map(([n, c, l]) => (
                <motion.div key={l} animate={{ width: `${(100 * n) / fact.total}%` }} style={{ background: c }} title={l} />
              ))}
            </div>
            <div className="mt-1.5 flex justify-between text-[11px] text-text-dim">
              <span className="text-good">{fact.kept} verbatim</span>
              <span className="text-lane-merge">{phase >= 5 || method === "full" ? fact.folded : "?"} folded</span>
              <span className="text-danger">{phase >= 5 || method === "full" ? fact.evicted : "?"} evicted</span>
            </div>
          </Card>
          {phase >= 6 || method === "full" ? <StatsBox res={res} /> : null}
          <p className="text-[10.5px] leading-snug text-text-faint">
            Illustrative in-browser re-enactment of the algorithm (scaled: sink=2, window=6, λ=0.08). Real results come from
            src/caches/sr_kv.py — see the Live Demo.
          </p>
        </div>
      </div>
    </SlideFrame>
  );
}

/* ---------------------------------------------------- SIDE-BY-SIDE */

export function CompareSlide() {
  const [budget, setBudget] = useState(0.35);
  const results = useMemo(() => ALL.map((m) => ({ m, res: simulate(m, budget) })), [budget]);
  return (
    <SlideFrame
      kicker="05 · All methods, one passage"
      title="Same passage, same budget — six different memories"
      subtitle={`Each row is one method's final cache over the same ${TOKENS.length} tokens. Drag the budget and watch what each one is willing to forget.`}
      wide
    >
      <div className="flex h-full min-h-0 flex-col gap-3">
        <div className="flex flex-wrap items-center gap-4">
          <div className="flex items-center gap-2 text-[13px] text-text-dim">
            cache budget
            <input
              type="range"
              min={0.25}
              max={0.6}
              step={0.05}
              value={budget}
              onChange={(e) => setBudget(Number(e.target.value))}
              className="w-48 accent-[var(--lane-srkv)]"
            />
            <span className="font-mono text-[16px] font-bold text-text">{Math.round(budget * 100)}%</span>
          </div>
          <div className="flex flex-wrap gap-3 text-[11.5px] text-text-dim">
            <span><span className="mr-1 inline-block h-2.5 w-2.5 rounded-sm bg-good" />kept verbatim</span>
            <span><span className="mr-1 inline-block h-2.5 w-2.5 rounded-sm bg-lane-merge" />folded into centroid</span>
            <span><span className="mr-1 inline-block h-2.5 w-2.5 rounded-sm bg-panel-2" />evicted</span>
            <span><span className="mr-1 inline-block h-2.5 w-2.5 rounded-sm border-2 border-lane-full" />hidden fact</span>
          </div>
        </div>
        <div className="flex min-h-0 flex-1 flex-col gap-2 overflow-auto">
          {results.map(({ m, res }, row) => {
            const f = factSurvival(res);
            return (
              <motion.div
                key={m}
                initial={{ opacity: 0, x: -20 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: row * 0.07 }}
                className="grid grid-cols-[140px_1fr_150px] items-center gap-3 rounded-xl border border-border bg-panel/70 px-3 py-2"
              >
                <div>
                  <div className="text-[14px] font-bold" style={{ color: METHOD_COLOR[m] }}>
                    {METHOD_LABEL[m]}
                  </div>
                  <div className="text-[10.5px] text-text-faint">{MECH[m].one}</div>
                </div>
                <div className="flex gap-[3px]">
                  {TOKENS.map((t, i) => {
                    const s = res.status[i];
                    const bg =
                      s === "folded"
                        ? CLUSTER_COLORS[res.clusterOf[i] % CLUSTER_COLORS.length]
                        : s === "evicted"
                          ? "var(--panel-2)"
                          : s === "sink" || s === "window"
                            ? "var(--lane-streaming)"
                            : "var(--good)";
                    return (
                      <motion.div
                        key={i}
                        layout
                        className="h-8 flex-1 rounded-[3px]"
                        animate={{ background: bg, opacity: s === "evicted" ? 0.5 : 1, scaleY: s === "evicted" ? 0.5 : 1 }}
                        transition={{ duration: 0.45, delay: i * 0.004 }}
                        style={{ outline: t.topic === "fact" ? "2px solid var(--lane-full)" : undefined, outlineOffset: -2 }}
                        title={`${t.text} · ${s}`}
                      />
                    );
                  })}
                </div>
                <div className="text-right text-[11.5px] leading-tight text-text-dim">
                  <div className="font-mono text-text">{res.stats.n_tokens_cached} slots{res.stats.n_centroids ? ` · ${res.stats.n_centroids}◉` : ""}</div>
                  fact: <span className="text-good">{f.kept}</span>/<span className="text-lane-merge">{f.folded}</span>/
                  <span className="text-danger">{f.evicted}</span>
                </div>
              </motion.div>
            );
          })}
        </div>
        <p className="text-[11px] text-text-faint">
          fact = verbatim / folded / evicted (of {factSurvival(results[0].res).total} fact tokens). Blue = protected sinks + recent window. Illustrative simulation of the algorithm, not a measured result.
        </p>
      </div>
    </SlideFrame>
  );
}

/* ------------------------------------------------------- UNIFIED CLASS */

export function UnifiedSlide() {
  const [rec, setRec] = useState(true);
  const [clu, setClu] = useState(true);
  const id: MethodId = rec ? (clu ? "sr_kv" : "recency_hard_evict") : clu ? "centroid_merge" : "snapkv_unified";
  const color = METHOD_COLOR[id];
  return (
    <SlideFrame
      kicker="06 · Architecture"
      title="One class, two switches — so the ablation means something"
      subtitle="If SnapKV, centroid merge and SR-KV were three implementations, any accuracy gap would partly measure implementation drift. They are one SRKVCache class; only two booleans differ. StreamingLLM is structural (not scored), so it stays a separate class."
    >
      <div className="grid h-full min-h-0 gap-5 lg:grid-cols-[1fr_1.1fr]">
        <Card className="flex flex-col gap-4">
          <div className="text-[13px] font-semibold text-text">Flip the flags</div>
          <Switch on={rec} onChange={setRec} label="use_recency" color="var(--lane-recency)" />
          <Switch on={clu} onChange={setClu} label="use_clustering" color="var(--lane-merge)" />
          <div className="rounded-xl border bg-bg/60 p-4" style={{ borderColor: color }}>
            <div className="text-[11.5px] text-text-faint">this configuration is</div>
            <AnimatePresence mode="wait">
              <motion.div
                key={id}
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                className="text-[32px] font-extrabold"
                style={{ color }}
              >
                {METHOD_LABEL[id]}
              </motion.div>
            </AnimatePresence>
            <div className="text-[13px] text-text-dim">{MECH[id].how}</div>
          </div>
          <div className="grid grid-cols-[1fr_auto_auto] gap-x-4 gap-y-1 text-[12.5px]">
            <span className="text-text-faint">condition</span>
            <span className="text-text-faint">recency</span>
            <span className="text-text-faint">clustering</span>
            {(["snapkv_unified", "recency_hard_evict", "centroid_merge", "sr_kv"] as MethodId[]).map((m) => (
              <motion.div key={m} className="contents" animate={{ opacity: m === id ? 1 : 0.45 }}>
                <span className="font-semibold" style={{ color: METHOD_COLOR[m] }}>
                  {m === id ? "▶ " : ""}
                  {METHOD_LABEL[m]}
                </span>
                <span className="font-mono">{METHOD_FLAGS[m]!.use_recency ? "True" : "False"}</span>
                <span className="font-mono">{METHOD_FLAGS[m]!.use_clustering ? "True" : "False"}</span>
              </motion.div>
            ))}
          </div>
        </Card>
        <div className="flex min-h-0 flex-col gap-3">
          <Card delay={0.1}>
            <div className="mb-2 text-[13px] font-semibold text-text">Where SR-KV hooks into HuggingFace</div>
            <div className="flex flex-col gap-2">
              {[
                ["model.generate()", "eval code only attaches a cache and reads get_stats()", "var(--text-dim)"],
                ["cache.update(k, v, layer)", "growth + accounting (DynamicCache interface)", "var(--lane-streaming)"],
                ["SDPA attention", "fused kernel — no [seq×seq] matrix", "var(--text-dim)"],
                ["cache.post_attention(layer, q)", "patched hook: score with query window, then merge/evict", "var(--lane-srkv)"],
                ["layer i+1 runs on a compressed cache", "peak = (L−1)·B + seq, not L·seq", "var(--lane-merge)"],
              ].map(([a, b, c], i) => (
                <motion.div
                  key={a}
                  initial={{ opacity: 0, x: 20 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: 0.25 + i * 0.12 }}
                  className="flex items-center gap-3"
                >
                  <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-[11px] font-bold text-bg" style={{ background: c }}>
                    {i + 1}
                  </span>
                  <div>
                    <div className="font-mono text-[12.5px] text-text">{a}</div>
                    <div className="text-[11.5px] text-text-dim">{b}</div>
                  </div>
                </motion.div>
              ))}
            </div>
          </Card>
          <Card delay={0.2}>
            <div className="mb-1.5 text-[13px] font-semibold text-text">Invariants enforced by the test suite</div>
            <ul className="flex flex-col gap-1 text-[12.5px] text-text-dim">
              <li>✓ <b className="text-text">Uniform length</b>: every layer compresses to exactly B slots</li>
              <li>✓ <b className="text-text">Conservation</b>: seen = evicted + (cached − centroids)</li>
              <li>✓ use_clustering=False keeps the <b className="text-text">identical token set</b> as the independent SnapKV baseline</li>
              <li>✓ Eager attention only inside the [obs_window × seq] scoring window</li>
              <li>✓ CUDA OOM is raised (no silent CPU fallback) so runs resume cleanly</li>
            </ul>
          </Card>
        </div>
      </div>
    </SlideFrame>
  );
}
