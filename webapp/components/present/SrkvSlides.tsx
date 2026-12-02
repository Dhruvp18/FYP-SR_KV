"use client";

import { animate, AnimatePresence, motion, useMotionValue, useTransform } from "framer-motion";
import { useEffect, useState } from "react";
import { ALPHA_BETA_SWEEP, DEFAULTS, ROPE_PHASE4 } from "@/lib/results";
import { Card, Formula, HBars, Pill, Segmented, SlideFrame } from "./ui";

/* ---------------------------------------------------------- PIPELINE */

const STAGES = [
  {
    t: "Protect",
    icon: "🛡",
    color: "var(--lane-streaming)",
    formula: <>keep tokens [0, n_sink) ∪ [t_now − W, t_now]</>,
    text: `The first ${DEFAULTS.n_sink} tokens (attention sinks) and the most recent W = ${DEFAULTS.obs_window} tokens are never touched.`,
  },
  {
    t: "Window attention",
    icon: "👁",
    color: "var(--lane-hard)",
    formula: (
      <>
        attn<sub>i</sub> = (1/W) Σ<sub>t∈window</sub> Σ<sub>h∈G</sub> softmax(q<sub>t,h</sub>·k<sub>i</sub>/√d)
        <br />a<sub>i</sub> = MaxPool<sub>k={DEFAULTS.pool_kernel}</sub>(attn)<sub>i</sub> / max
      </>
    ),
    text: "Only the last W queries attend over the cache: a [W × seq] matrix, never [seq × seq]. This is what makes it fit on a T4, unlike H2O.",
  },
  {
    t: "Recency",
    icon: "⏱",
    color: "var(--lane-recency)",
    formula: (
      <>
        r<sub>i</sub> = exp(−λ · (t<sub>now</sub> − t<sub>i</sub>)), λ = {DEFAULTS.lambda}
      </>
    ),
    text: "A smooth, tunable preference for newer tokens — instead of a hard sliding window. Switched off by use_recency=False.",
  },
  {
    t: "Importance",
    icon: "⚖",
    color: "var(--lane-full)",
    formula: (
      <>
        I<sub>i</sub> = α·a<sub>i</sub> + β·r<sub>i</sub> &nbsp;&nbsp; (α = {DEFAULTS.alpha}, β = {DEFAULTS.beta})
      </>
    ),
    text: "The highest-I candidates fill the verbatim slots. α, β chosen from a 3×3 sweep (Phase 6) — the best cell that keeps recency switched on.",
  },
  {
    t: "Cluster",
    icon: "◉",
    color: "var(--lane-merge)",
    formula: <>C = ⌈{DEFAULTS.centroid_frac}·B⌉ centroids · spherical k-means on un-rotated keys, 4 iters</>,
    text: "Everything not kept verbatim is grouped by key-space cosine similarity. Fixed k, so every layer ends at exactly B slots.",
  },
  {
    t: "RoPE-exact merge",
    icon: "↻",
    color: "var(--lane-srkv)",
    formula: (
      <>
        k̄<sub>c</sub> = R(p<sub>c</sub>) · Σ w<sub>i</sub> R(−p<sub>i</sub>) k<sub>i</sub> / Σ w<sub>i</sub>, &nbsp; v̄<sub>c</sub> = Σ w<sub>i</sub> v<sub>i</sub> / Σ w<sub>i</sub>
      </>
    ),
    text: "Un-rotate each member to position 0, take the attention-weighted mean, re-rotate to the chosen position p_c. Exact because R(p′) = R(p′−p)·R(p).",
  },
];

export function PipelineSlide() {
  const [active, setActive] = useState(0);
  const [auto, setAuto] = useState(true);
  useEffect(() => {
    if (!auto) return;
    const t = setInterval(() => setActive((a) => (a + 1) % STAGES.length), 3200);
    return () => clearInterval(t);
  }, [auto]);
  const s = STAGES[active];
  return (
    <SlideFrame
      kicker="03 · Proposed method"
      title={
        <>
          SR-KV = <span className="text-lane-hard">window attention</span> + <span className="text-lane-recency">recency</span> +{" "}
          <span className="text-lane-merge">centroid merging</span> + <span className="text-lane-srkv">exact RoPE</span>
        </>
      }
      subtitle="Training-free and plug-in: it runs inside HuggingFace's cache after each layer's attention, once the cache exceeds its budget B."
    >
      <div className="flex h-full min-h-0 flex-col gap-5">
        <div className="relative">
          <div className="absolute left-[4%] right-[4%] top-[34px] h-[3px] rounded-full bg-border" />
          <motion.div
            className="absolute left-[4%] top-[34px] h-[3px] rounded-full"
            style={{ background: "linear-gradient(90deg, var(--lane-streaming), var(--lane-srkv))" }}
            animate={{ width: `${(92 * active) / (STAGES.length - 1)}%` }}
            transition={{ type: "spring", stiffness: 80, damping: 18 }}
          />
          <div className="relative grid grid-cols-6 gap-2">
            {STAGES.map((st, i) => (
              <button
                key={st.t}
                onClick={() => {
                  setAuto(false);
                  setActive(i);
                }}
                className="flex flex-col items-center gap-2"
              >
                <motion.span
                  animate={{
                    scale: i === active ? 1.18 : 1,
                    boxShadow: i === active ? `0 0 0 6px color-mix(in srgb, ${st.color} 25%, transparent)` : "0 0 0 0px transparent",
                  }}
                  className="flex h-[70px] w-[70px] items-center justify-center rounded-2xl border-2 text-[26px]"
                  style={{
                    borderColor: i <= active ? st.color : "var(--border)",
                    background: i === active ? `color-mix(in srgb, ${st.color} 25%, var(--panel))` : "var(--panel)",
                  }}
                >
                  {st.icon}
                </motion.span>
                <span className="text-center text-[12.5px] font-semibold" style={{ color: i === active ? st.color : "var(--text-dim)" }}>
                  {i + 1}. {st.t}
                </span>
              </button>
            ))}
          </div>
        </div>

        <AnimatePresence mode="wait">
          <motion.div
            key={active}
            initial={{ opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -10 }}
            transition={{ duration: 0.3 }}
            className="grid gap-4 lg:grid-cols-[1.2fr_1fr]"
          >
            <Card accent={s.color}>
              <div className="mb-2 text-[20px] font-bold" style={{ color: s.color }}>
                {s.icon} {s.t}
              </div>
              <Formula>{s.formula}</Formula>
              <p className="mt-3 text-[14.5px] leading-relaxed text-text-dim">{s.text}</p>
            </Card>
            <Card>
              <div className="mb-2 text-[13px] font-semibold text-text">Budget split (B slots per layer, per KV head)</div>
              <BudgetSplit />
              <p className="mt-3 text-[12px] text-text-dim">
                Compression always lands on an exact, deterministic count — HuggingFace builds a single causal mask per forward pass, so
                every layer must hold the same number of slots.
              </p>
            </Card>
          </motion.div>
        </AnimatePresence>
        <div className="flex justify-center">
          <button onClick={() => setAuto((a) => !a)} className="text-[12px] text-text-faint hover:text-text">
            {auto ? "❚❚ pause auto-advance" : "▶ resume auto-advance"}
          </button>
        </div>
      </div>
    </SlideFrame>
  );
}

function BudgetSplit() {
  const parts = [
    { l: "sinks", w: (100 * 4) / 256, c: "var(--lane-streaming)" },
    { l: "top-k verbatim (by I)", w: (100 * 188) / 256, c: "var(--lane-full)" },
    { l: "centroids", w: (100 * 32) / 256, c: "var(--lane-merge)" },
    { l: "recent", w: (100 * 32) / 256, c: "var(--lane-streaming)" },
  ];
  return (
    <div>
      <div className="flex h-10 overflow-hidden rounded-lg">
        {parts.map((p, i) => (
          <motion.div
            key={p.l}
            initial={{ width: 0 }}
            animate={{ width: `${p.w}%` }}
            transition={{ delay: 0.1 + i * 0.15, duration: 0.6 }}
            className="flex items-center justify-center border-r-2 border-bg text-[10.5px] font-semibold text-bg"
            style={{ background: p.c }}
          >
            {p.w > 10 ? p.l : ""}
          </motion.div>
        ))}
      </div>
      <div className="mt-1 flex justify-between text-[10.5px] text-text-faint">
        <span>oldest</span>
        <span>e.g. B = 256: 4 sinks · 32 recent · 32 centroids · 188 top-k</span>
        <span>newest</span>
      </div>
    </div>
  );
}

/* --------------------------------------------------------------- ROPE */

const MEMBERS = [
  { p: 5, base: 28, w: 0.2, c: "#f472b6" },
  { p: 18, base: 40, w: 0.5, c: "#facc15" },
  { p: 40, base: 34, w: 0.3, c: "#38bdf8" },
];
const THETA = 4.2; // degrees of rotation per position (toy, single frequency)

type RopeMode = "latest" | "earliest" | "attn_weighted";

function targetPos(mode: RopeMode) {
  if (mode === "latest") return Math.max(...MEMBERS.map((m) => m.p));
  if (mode === "earliest") return Math.min(...MEMBERS.map((m) => m.p));
  const ws = MEMBERS.reduce((a, m) => a + m.w, 0);
  return Math.round(MEMBERS.reduce((a, m) => a + m.w * m.p, 0) / ws);
}

function Arrow({ deg, len, color, width = 3, dashed }: { deg: number; len: number; color: string; width?: number; dashed?: boolean }) {
  const a = useMotionValue(deg);
  const l = useMotionValue(len);
  useEffect(() => {
    const c1 = animate(a, deg, { duration: 1.1, ease: [0.22, 1, 0.36, 1] });
    const c2 = animate(l, len, { duration: 1.1, ease: [0.22, 1, 0.36, 1] });
    return () => {
      c1.stop();
      c2.stop();
    };
  }, [deg, len, a, l]);
  const x2 = useTransform(() => 150 + l.get() * Math.cos((a.get() * Math.PI) / 180));
  const y2 = useTransform(() => 150 - l.get() * Math.sin((a.get() * Math.PI) / 180));
  return (
    <>
      <motion.line x1={150} y1={150} x2={x2} y2={y2} stroke={color} strokeWidth={width} strokeLinecap="round" strokeDasharray={dashed ? "6 5" : undefined} />
      <motion.circle cx={x2} cy={y2} r={width + 2} fill={color} />
    </>
  );
}

function meanVec(angles: number[], weights: number[]) {
  let x = 0;
  let y = 0;
  const ws = weights.reduce((a, b) => a + b, 0);
  angles.forEach((d, i) => {
    x += (weights[i] * Math.cos((d * Math.PI) / 180)) / ws;
    y += (weights[i] * Math.sin((d * Math.PI) / 180)) / ws;
  });
  return { deg: (Math.atan2(y, x) * 180) / Math.PI, len: Math.hypot(x, y) };
}

const ROPE_STEPS = [
  "Three similar keys sit at positions 5, 18 and 40. RoPE has rotated each by θ·p, so the same content points in very different directions.",
  "Naïve merge: average the rotated keys directly. The angles cancel — the centroid is short and points somewhere none of its members meant.",
  "SR-KV step 1 — un-rotate: apply R(−p_i) to every member, bringing each back to position 0. Now similar content lines up.",
  "Step 2 — average in un-rotated space (attention-weighted). The centroid keeps its length and meaning.",
  "Step 3 — re-rotate to the chosen position p_c with R(p_c). Exact for default / linear / llama3 RoPE; dynamic-NTK is rejected with an error.",
];

export function RopeSlide() {
  const [step, setStep] = useState(0);
  const [mode, setMode] = useState<RopeMode>("attn_weighted");
  const [auto, setAuto] = useState(true);
  useEffect(() => {
    if (!auto) return;
    const t = setTimeout(() => setStep((s) => (s + 1) % ROPE_STEPS.length), step === 4 ? 4200 : 2800);
    return () => clearTimeout(t);
  }, [step, auto]);

  const R = 115;
  const rotated = MEMBERS.map((m) => m.base + THETA * m.p);
  const naive = meanVec(rotated, [1, 1, 1]);
  const unrot = meanVec(
    MEMBERS.map((m) => m.base),
    MEMBERS.map((m) => m.w),
  );
  const pc = targetPos(mode);

  const memberDeg = (i: number) => (step >= 2 ? MEMBERS[i].base : rotated[i]);

  return (
    <SlideFrame
      kicker="07 · Position handling"
      title="Merging keys that RoPE has rotated: un-rotate → average → re-rotate"
      subtitle="Prior merging work treats a merged token's position as an afterthought. SR-KV makes it exact, and tests three conventions for where the centroid should live."
    >
      <div className="grid h-full min-h-0 gap-5 lg:grid-cols-[360px_1fr]">
        <Card className="flex flex-col items-center gap-3">
          <svg viewBox="0 0 300 300" className="w-full max-w-[320px]">
            <circle cx={150} cy={150} r={R + 10} fill="none" stroke="var(--border)" />
            <circle cx={150} cy={150} r={4} fill="var(--text-dim)" />
            {[0, 90, 180, 270].map((d) => (
              <line
                key={d}
                x1={150}
                y1={150}
                x2={150 + (R + 10) * Math.cos((d * Math.PI) / 180)}
                y2={150 - (R + 10) * Math.sin((d * Math.PI) / 180)}
                stroke="var(--border-soft)"
              />
            ))}
            {MEMBERS.map((m, i) => (
              <g key={i} opacity={step === 4 ? 0.25 : 1}>
                <Arrow deg={memberDeg(i)} len={R} color={m.c} />
              </g>
            ))}
            {step === 1 && <Arrow deg={naive.deg} len={R * naive.len} color="var(--danger)" width={5} />}
            {step === 3 && <Arrow deg={unrot.deg} len={R * unrot.len} color="var(--lane-srkv)" width={5} />}
            {step === 4 && <Arrow deg={unrot.deg + THETA * pc} len={R * unrot.len} color="var(--lane-srkv)" width={5} />}
          </svg>
          <div className="flex flex-wrap justify-center gap-3 text-[11.5px] text-text-dim">
            {MEMBERS.map((m) => (
              <span key={m.p} className="flex items-center gap-1">
                <span className="h-2.5 w-2.5 rounded-full" style={{ background: m.c }} /> key @ p={m.p} (w={m.w})
              </span>
            ))}
          </div>
          {step === 1 && <Pill color="var(--danger)">naïve centroid length {(naive.len * 100).toFixed(0)}%</Pill>}
          {step >= 3 && <Pill>SR-KV centroid length {(unrot.len * 100).toFixed(0)}% · p_c = {step === 4 ? pc : "?"}</Pill>}
        </Card>

        <div className="flex min-h-0 flex-col gap-3">
          <div className="flex flex-wrap gap-1.5">
            {["Rotated keys", "Naïve average ✗", "Un-rotate", "Average", "Re-rotate ✓"].map((l, i) => (
              <button
                key={l}
                onClick={() => {
                  setAuto(false);
                  setStep(i);
                }}
                className="rounded-lg border px-2.5 py-1 text-[12px] font-semibold"
                style={{
                  borderColor: i === step ? (i === 1 ? "var(--danger)" : "var(--lane-srkv)") : "var(--border)",
                  background: i === step ? (i === 1 ? "var(--danger)" : "var(--lane-srkv)") : "transparent",
                  color: i === step ? "var(--bg)" : "var(--text-dim)",
                }}
              >
                {i + 1}. {l}
              </button>
            ))}
          </div>
          <AnimatePresence mode="wait">
            <motion.p
              key={step}
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              className="min-h-[52px] rounded-xl border-l-4 border-lane-srkv bg-panel px-4 py-2.5 text-[14.5px] leading-snug text-text"
            >
              {ROPE_STEPS[step]}
            </motion.p>
          </AnimatePresence>

          <Card>
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <span className="text-[13px] font-semibold text-text">rope_position_mode — where should the centroid live?</span>
              <Segmented
                options={[
                  { label: "latest", value: "latest" as RopeMode },
                  { label: "earliest", value: "earliest" as RopeMode },
                  { label: "attn_weighted", value: "attn_weighted" as RopeMode },
                ]}
                value={mode}
                onChange={(m) => {
                  setMode(m);
                  setAuto(false);
                  setStep(4);
                }}
              />
            </div>
            <Formula>
              {mode === "latest" && <>p_c = max(p_i) = {pc}</>}
              {mode === "earliest" && <>p_c = min(p_i) = {pc}</>}
              {mode === "attn_weighted" && (
                <>
                  p_c = Σ w_i·p_i / Σ w_i = (0.2·5 + 0.5·18 + 0.3·40) / 1.0 ≈ {pc}
                </>
              )}
            </Formula>
          </Card>

          <Card>
            <div className="mb-2 text-[13px] font-semibold text-text">
              Phase 4 ablation — attribution accuracy by mode{" "}
              <span className="font-normal text-text-dim">(budget 20%, 8k context, n = 100 per mode)</span>
            </div>
            <HBars
              rows={ROPE_PHASE4.map((r) => ({
                label: r.mode,
                value: r.acc,
                color: r.mode === mode ? "var(--lane-srkv)" : "var(--text-faint)",
                bold: r.mode === mode,
              }))}
              height={22}
            />
            <p className="mt-2 text-[12.5px] text-text-dim">
              Fisher exact p = 1.000 — <b className="text-text">no measurable difference</b>. attn_weighted is kept as the principled default (consistent with
              attention-weighted averaging), not as an empirical winner.
            </p>
          </Card>
        </div>
      </div>
    </SlideFrame>
  );
}

/* ------------------------------------------------------- HYPERPARAMS */

export function SweepSlide() {
  const { alphas, betas, grid } = ALPHA_BETA_SWEEP;
  return (
    <SlideFrame
      kicker="08 · Tuning, honestly"
      title="Choosing α and β without deleting the mechanism under test"
      subtitle="Phase 6 swept α ∈ {0.5, 1, 2} × β ∈ {0, 0.3, 0.6} on needle-in-a-haystack (budget 20%, 4k + 8k context, 30 per cell)."
    >
      <div className="grid h-full min-h-0 gap-5 lg:grid-cols-[1fr_1fr]">
        <Card className="flex flex-col items-center justify-center gap-3">
          <div className="grid grid-cols-[60px_repeat(3,90px)] gap-2 text-center">
            <span />
            {alphas.map((a) => (
              <span key={a} className="text-[12.5px] font-semibold text-text-dim">
                α = {a}
              </span>
            ))}
            {betas.map((b, r) => (
              <div key={b} className="contents">
                <span className="flex items-center justify-end text-[12.5px] font-semibold text-text-dim">β = {b}</span>
                {grid[r].map((v, c) => {
                  const chosen = b === 0.3 && alphas[c] === 2.0;
                  return (
                    <motion.div
                      key={c}
                      initial={{ opacity: 0, scale: 0.6 }}
                      animate={{ opacity: 1, scale: chosen ? 1.08 : 1 }}
                      transition={{ delay: 0.1 + (r * 3 + c) * 0.06, type: "spring" }}
                      className="relative flex h-[70px] items-center justify-center rounded-xl font-mono text-[18px] font-bold"
                      style={{
                        background: `color-mix(in srgb, var(--lane-srkv) ${Math.round(v * 70)}%, var(--panel-2))`,
                        color: v > 0.6 ? "var(--bg)" : "var(--text)",
                        outline: chosen ? "3px solid var(--lane-full)" : b === 0 ? "1px dashed var(--danger)" : undefined,
                        outlineOffset: 2,
                      }}
                    >
                      {v.toFixed(2)}
                      {chosen && <span className="absolute -top-2.5 rounded bg-lane-full px-1.5 text-[10px] text-bg">chosen</span>}
                    </motion.div>
                  );
                })}
              </div>
            ))}
          </div>
        </Card>
        <div className="flex flex-col gap-3">
          <Card accent="var(--danger)" delay={0.1}>
            <div className="text-[14px] font-bold text-danger">Why not β = 0? It scored 1.00.</div>
            <p className="mt-1 text-[13px] leading-relaxed text-text-dim">
              With β = 0 the score is α·a alone — rank-identical to use_recency=False. SR-KV would collapse into centroid merge and the
              recency ablation would compare a method against itself. We recorded the reason instead of taking the number.
            </p>
          </Card>
          <Card accent="var(--lane-full)" delay={0.2}>
            <div className="text-[14px] font-bold text-lane-full">Chosen: α = 2.0, β = 0.3 → 0.83</div>
            <p className="mt-1 text-[13px] leading-relaxed text-text-dim">
              Best cell with a functioning recency term: +0.33 over the previous default (α=1, β=0.3).
            </p>
          </Card>
          <Card delay={0.3}>
            <div className="text-[14px] font-bold text-text">Why recency hurts NIAH at all</div>
            <p className="mt-1 text-[13px] leading-relaxed text-text-dim">
              NIAH puts the needle at a random depth; any recency prior evicts early needles. At β = 0.6, depth-25% accuracy drops to 0.00
              while depth-100% stays 1.00 — a mechanism, not a bug.
            </p>
          </Card>
        </div>
      </div>
    </SlideFrame>
  );
}
