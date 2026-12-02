"use client";

import { AnimatePresence, motion } from "framer-motion";
import { useEffect, useMemo, useState } from "react";
import { BYTES_PER_TOKEN, MIB_PER_TOKEN, QWEN } from "@/lib/results";
import { TOKENS } from "@/lib/simulator";
import { Card, CountUp, fadeUp, Formula, Pill, SlideFrame } from "./ui";

/* ------------------------------------------------------------------ TITLE */

export function TitleSlide() {
  const strip = useMemo(() => [...TOKENS, ...TOKENS].map((t) => t.text), []);
  return (
    <div className="relative flex h-full flex-col items-center justify-center overflow-hidden px-6 text-center">
      <div className="grid-dots pointer-events-none absolute inset-0 opacity-60" />
      <motion.div initial="hidden" animate="show" className="relative flex max-w-5xl flex-col items-center gap-5">
        <motion.img variants={fadeUp} custom={0} src="/vjti_logo.png" alt="VJTI" className="h-16 w-16 rounded-full bg-white/90 p-1" />
        <motion.div variants={fadeUp} custom={1} className="text-[12px] font-semibold uppercase tracking-[0.3em] text-text-dim">
          Final Year Project · B.Tech Computer Engineering · VJTI Mumbai
        </motion.div>
        <motion.h1 variants={fadeUp} custom={2} className="text-[64px] font-extrabold leading-[0.95] tracking-tight md:text-[92px]">
          <span className="glow-text">SR-KV</span>
        </motion.h1>
        <motion.p variants={fadeUp} custom={3} className="max-w-3xl text-[22px] font-semibold leading-snug text-text md:text-[26px]">
          Recency-Aware Centroid Merging for KV Cache Management in Small Language Models
        </motion.p>
        <motion.p variants={fadeUp} custom={4} className="max-w-2xl text-[15px] leading-relaxed text-text-dim">
          Instead of throwing away the tokens an LLM can&apos;t afford to remember, <b className="text-text">summarise</b> them
          into centroids and <b className="text-text">retain</b> a trace — under a fixed memory budget, on a single 16 GB T4.
        </motion.p>
        <motion.div variants={fadeUp} custom={5} className="mt-2 flex flex-wrap justify-center gap-x-6 gap-y-1 text-[14px] text-text">
          {["Chaitra Samant", "Dhruv Panchal", "Kevin Shah", "Vidhi Rohira"].map((n) => (
            <span key={n}>{n}</span>
          ))}
        </motion.div>
        <motion.div variants={fadeUp} custom={6} className="text-[13px] text-text-dim">
          Guide: <span className="text-text">Prof. Pramila M. Chawan</span>
        </motion.div>
        <motion.div variants={fadeUp} custom={7} className="flex flex-wrap justify-center gap-2">
          <Pill>IJCSE Vol. 14 Issue 9 — Survey</Pill>
          <Pill color="var(--lane-merge)">IJCSE Vol. 14 Issue 8 — Empirical evaluation</Pill>
        </motion.div>
      </motion.div>

      <div className="absolute bottom-16 left-0 w-full overflow-hidden opacity-70 [mask-image:linear-gradient(90deg,transparent,black_15%,black_85%,transparent)]">
        <div className="flow-x flex w-max gap-2">
          {strip.map((w, i) => (
            <span
              key={i}
              className="rounded-md border border-border bg-panel px-2 py-1 font-mono text-[12px]"
              style={{ color: i % 7 === 3 ? "var(--lane-srkv)" : i % 11 === 5 ? "var(--lane-merge)" : "var(--text-faint)" }}
            >
              {w}
            </span>
          ))}
        </div>
      </div>
      <div className="absolute bottom-6 text-[12px] text-text-faint">
        <kbd>→</kbd> / <kbd>Space</kbd> next · <kbd>←</kbd> back · <kbd>F</kbd> fullscreen · <kbd>M</kbd> menu
      </div>
    </div>
  );
}

/* ---------------------------------------------------------------- PROBLEM */

const STEPS_K = [1, 2, 4, 6.1, 8, 16, 32, 64, 128];

export function ProblemSlide() {
  const [idx, setIdx] = useState(3);
  const [playing, setPlaying] = useState(true);
  const tokens = Math.round(STEPS_K[idx] * 1024);
  const fullMiB = tokens * MIB_PER_TOKEN;
  const capMiB = 512 * MIB_PER_TOKEN;
  const T4_MIB = 16 * 1024;
  const weightsMiB = 3.1 * 1024; // approx. Qwen2.5-1.5B fp16 weights

  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => setIdx((i) => (i + 1) % STEPS_K.length), 1600);
    return () => clearInterval(t);
  }, [playing]);

  const pctFull = Math.min(100, (100 * (weightsMiB + fullMiB)) / T4_MIB);
  const pctW = (100 * weightsMiB) / T4_MIB;
  const pctCap = (100 * (weightsMiB + capMiB)) / T4_MIB;
  const overflow = weightsMiB + fullMiB > T4_MIB;

  return (
    <SlideFrame
      kicker="01 · The problem"
      title={<>The KV cache grows with every token. <span className="text-text-dim">The GPU doesn&apos;t.</span></>}
      subtitle="To avoid recomputing attention, a transformer stores the key and value vectors of every past token. That cache grows linearly with context length — and on a 16 GB T4 it becomes the memory bottleneck."
    >
      <div className="grid h-full min-h-0 gap-5 lg:grid-cols-[1.15fr_1fr]">
        <Card className="flex flex-col gap-4">
          <div className="flex items-center justify-between">
            <span className="text-[13px] font-semibold text-text">16 GB T4 memory · Qwen2.5-1.5B (fp16)</span>
            <button
              onClick={() => setPlaying((p) => !p)}
              className="rounded-lg border border-border px-2.5 py-1 text-[12px] text-text-dim hover:text-text"
            >
              {playing ? "❚❚ pause" : "▶ play"}
            </button>
          </div>

          {(["Full cache", "SR-KV (512 slots)"] as const).map((label, row) => {
            const pct = row === 0 ? pctFull : pctCap;
            const color = row === 0 ? (overflow ? "var(--danger)" : "var(--lane-full)") : "var(--lane-srkv)";
            return (
              <div key={label} className="flex flex-col gap-1.5">
                <div className="flex items-baseline justify-between text-[12.5px]">
                  <span className="font-semibold" style={{ color: row === 0 ? "var(--lane-full)" : "var(--lane-srkv)" }}>{label}</span>
                  <span className="font-mono text-text-dim">
                    KV = {(row === 0 ? fullMiB : capMiB).toLocaleString(undefined, { maximumFractionDigits: 1 })} MiB
                  </span>
                </div>
                <div className="relative h-9 overflow-hidden rounded-lg bg-panel-2">
                  <div className="absolute inset-y-0 left-0 bg-text-faint/40" style={{ width: `${pctW}%` }} />
                  <span className="absolute inset-y-0 left-2 flex items-center text-[10.5px] text-text-dim">weights</span>
                  <motion.div
                    className="absolute inset-y-0"
                    style={{ left: `${pctW}%`, background: `repeating-linear-gradient(90deg, ${color} 0 6px, color-mix(in srgb, ${color} 70%, black) 6px 7px)` }}
                    animate={{ width: `${Math.max(0.4, pct - pctW)}%` }}
                    transition={{ type: "spring", stiffness: 120, damping: 20 }}
                  />
                  {row === 0 && overflow && (
                    <motion.span
                      initial={{ opacity: 0, scale: 0.8 }}
                      animate={{ opacity: 1, scale: 1 }}
                      className="absolute inset-y-0 right-2 flex items-center text-[12px] font-bold text-white"
                    >
                      OUT OF MEMORY
                    </motion.span>
                  )}
                </div>
              </div>
            );
          })}

          <div className="mt-1 flex flex-col gap-2">
            <div className="flex items-baseline justify-between">
              <span className="text-[12.5px] text-text-dim">Context length</span>
              <span className="font-mono text-[22px] font-bold text-text">{tokens.toLocaleString()} tokens</span>
            </div>
            <input
              type="range"
              min={0}
              max={STEPS_K.length - 1}
              value={idx}
              onChange={(e) => {
                setPlaying(false);
                setIdx(Number(e.target.value));
              }}
              className="w-full accent-[var(--lane-srkv)]"
            />
            <div className="flex justify-between text-[10.5px] text-text-faint">
              {STEPS_K.map((k) => (
                <span key={k}>{k === 6.1 ? "6.1k*" : `${k}k`}</span>
              ))}
            </div>
            <p className="text-[11.5px] text-text-faint">
              *6,103 tokens is the measured streaming run: full cache 166.88 MiB vs SR-KV 14.00 MiB (−91.6%). Weights size is approximate.
            </p>
          </div>
        </Card>

        <div className="flex min-h-0 flex-col gap-4">
          <Card delay={0.1}>
            <div className="mb-2 text-[13px] font-semibold text-text">Memory per token</div>
            <Formula>
              m<sub>token</sub> = 2 × L × H<sub>kv</sub> × d<sub>kv</sub> × P
              <br />= 2 × {QWEN.L} × {QWEN.H_kv} × {QWEN.d_kv} × {QWEN.P} = <span className="text-lane-srkv">{BYTES_PER_TOKEN.toLocaleString()} B = 28 KiB</span>
            </Formula>
            <p className="mt-2 text-[12.5px] leading-relaxed text-text-dim">
              Qwen2.5 uses grouped-query attention (2 KV heads). The naive d<sub>model</sub> formula predicts 168 KiB — a 6× over-estimate.
            </p>
          </Card>
          <Card delay={0.2}>
            <div className="mb-2 text-[13px] font-semibold text-text">Four things make compression hard</div>
            <ul className="flex flex-col gap-2 text-[13px] text-text-dim">
              {[
                ["Eviction is irreversible", "a dropped token can't come back when a later question needs it"],
                ["Merging breaks RoPE", "averaging keys rotated at different positions mixes their angles"],
                ["Future relevance is unknown", "in chats and streams the question arrives after compression"],
                ["No controlled comparison", "methods were tested on different code, models and budgets"],
              ].map(([a, b], i) => (
                <motion.li key={a} initial={{ opacity: 0, x: 12 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: 0.3 + i * 0.1 }}>
                  <span className="font-semibold text-text">{a}</span> — {b}
                </motion.li>
              ))}
            </ul>
          </Card>
        </div>
      </div>
    </SlideFrame>
  );
}

/* -------------------------------------------------------------- LANDSCAPE */

const FAMILIES = [
  {
    name: "Hard eviction",
    eg: "StreamingLLM · H2O · Scissorhands · TOVA · SnapKV",
    pro: "cheap, bounded memory",
    con: "lost context is gone forever",
    color: "var(--lane-hard)",
    x: 18,
    y: 22,
  },
  {
    name: "Merging / semantic compression",
    eg: "CaM · D2O · CentroidKV · LOOK-M",
    pro: "keeps a trace of dropped tokens",
    con: "disturbs RoPE positions",
    color: "var(--lane-merge)",
    x: 66,
    y: 62,
  },
  {
    name: "Quantization / low-rank",
    eg: "KIVI · KVQuant · low-rank KV",
    pro: "every token stays, fewer bits",
    con: "orthogonal — stacks with the others",
    color: "var(--lane-streaming)",
    x: 78,
    y: 30,
  },
  {
    name: "Adaptive budget allocation",
    eg: "PyramidKV · Ada-KV",
    pro: "budget per layer / head",
    con: "still needs a keep/drop rule",
    color: "var(--lane-full)",
    x: 40,
    y: 40,
  },
];

const GAPS = [
  "Window scoring + merging + explicit RoPE handling — never combined",
  "Attention OR recency — rarely both, never ablated",
  "Questions visible before compression in most benchmarks",
  "No single-codebase eviction-vs-merge comparison",
  "Small models & 16 GB GPUs under-studied; merge runtime rarely reported",
];

export function LandscapeSlide() {
  const [hover, setHover] = useState<number | null>(null);
  return (
    <SlideFrame
      kicker="02 · Literature survey"
      title="Four families of KV cache management — and the gap between them"
      subtitle="Our survey paper organised training-free methods into four families. Eviction is cheap but forgetful; merging remembers but breaks positional encoding."
    >
      <div className="grid h-full min-h-0 gap-5 lg:grid-cols-[1fr_1fr]">
        <div className="grid grid-cols-2 gap-3">
          {FAMILIES.map((f, i) => (
            <Card key={f.name} accent={f.color} delay={0.05 * i}>
              <div
                onMouseEnter={() => setHover(i)}
                onMouseLeave={() => setHover(null)}
                className="flex h-full flex-col gap-1.5"
              >
                <span className="text-[15px] font-bold" style={{ color: f.color }}>
                  {f.name}
                </span>
                <span className="text-[11.5px] text-text-faint">{f.eg}</span>
                <span className="mt-auto text-[12.5px] text-good">+ {f.pro}</span>
                <span className="text-[12.5px] text-danger">− {f.con}</span>
              </div>
            </Card>
          ))}
        </div>

        <Card delay={0.2} className="flex flex-col gap-3">
          <div className="text-[13px] font-semibold text-text">Positioning: information retained vs. overhead</div>
          <div className="relative h-[230px] rounded-xl border border-border-soft bg-bg/50">
            <span className="absolute bottom-1 left-1/2 -translate-x-1/2 text-[10.5px] text-text-faint">overhead →</span>
            <span className="absolute left-1 top-1/2 -translate-y-1/2 -rotate-90 text-[10.5px] text-text-faint">retention →</span>
            {FAMILIES.map((f, i) => (
              <motion.div
                key={f.name}
                initial={{ scale: 0 }}
                animate={{ scale: hover === null || hover === i ? 1 : 0.7, opacity: hover === null || hover === i ? 1 : 0.35 }}
                transition={{ type: "spring", delay: 0.3 + i * 0.08 }}
                className="absolute flex -translate-x-1/2 translate-y-1/2 items-center gap-1.5"
                style={{ left: `${f.x}%`, bottom: `${f.y}%` }}
              >
                <span className="h-3.5 w-3.5 rounded-full" style={{ background: f.color }} />
                <span className="whitespace-nowrap text-[11px] text-text-dim">{f.name.split(" /")[0]}</span>
              </motion.div>
            ))}
            <motion.div
              initial={{ scale: 0, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              transition={{ type: "spring", delay: 0.9 }}
              className="absolute flex -translate-x-1/2 translate-y-1/2 items-center gap-1.5"
              style={{ left: "44%", bottom: "74%" }}
            >
              <span className="relative flex h-4 w-4">
                <span className="pulse-dot absolute h-4 w-4 rounded-full bg-lane-srkv" />
                <span className="h-4 w-4 rounded-full bg-lane-srkv" />
              </span>
              <span className="text-[12.5px] font-bold text-lane-srkv">SR-KV (target)</span>
            </motion.div>
          </div>
          <div className="text-[13px] font-semibold text-text">Gaps SR-KV is designed around</div>
          <ul className="flex flex-col gap-1.5">
            {GAPS.map((g, i) => (
              <motion.li
                key={g}
                initial={{ opacity: 0, x: -10 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: 0.5 + i * 0.08 }}
                className="flex gap-2 text-[12.5px] text-text-dim"
              >
                <span className="text-lane-srkv">◆</span>
                {g}
              </motion.li>
            ))}
          </ul>
        </Card>
      </div>
    </SlideFrame>
  );
}

export function AnimatedSwap({ k, children }: { k: string | number; children: React.ReactNode }) {
  return (
    <AnimatePresence mode="wait">
      <motion.div key={k} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -8 }} transition={{ duration: 0.25 }}>
        {children}
      </motion.div>
    </AnimatePresence>
  );
}

export { CountUp };
