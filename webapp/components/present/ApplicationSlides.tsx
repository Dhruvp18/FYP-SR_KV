"use client";

import { AnimatePresence, motion } from "framer-motion";
import { useEffect, useState } from "react";
import { CONSENSUS, CONSENSUS_DIFF, CONSENSUS_N, CONV_BUDGETS, CONVERSATION, METHOD_COLOR, METHOD_LABEL, MethodId } from "@/lib/results";
import { Card, Legend, Pill, Segmented, SlideFrame } from "./ui";

/* ----------------------------------------------------- USE-CASE MAP */

const USE_CASES = [
  {
    icon: "📄",
    title: "Long-document QA",
    sub: "Attribution retrieval · 8k tokens · question hidden",
    verdict: "SR-KV best compressed",
    vc: "var(--good)",
    detail: "28% / 30% vs 18–22% at 10% / 15% budget",
  },
  {
    icon: "📟",
    title: "Live log monitoring",
    sub: "Streaming service logs · 512-slot cap",
    verdict: "Joint best · diagnostic",
    vc: "var(--lane-full)",
    detail: "5/12 vs 6/12 full, at 12× less KV memory",
  },
  {
    icon: "💬",
    title: "Support-chat state",
    sub: "Corrected destination + early constraint · 4k tokens",
    verdict: "SnapKV wins",
    vc: "var(--danger)",
    detail: "SR-KV beats recency-only at 20% (+11pp), below SnapKV everywhere",
  },
  {
    icon: "🔁",
    title: "Reinforced corrections",
    sub: "Fact restated 1/3/5× vs a salient decoy",
    verdict: "Not supported",
    vc: "var(--danger)",
    detail: "No dose-response — built to favour SR-KV, still didn't",
  },
];

export function UseCasesSlide({ go }: { go?: (id: string) => void }) {
  const targets = ["exp1-task", "exp2", "conversation", "consensus"];
  return (
    <SlideFrame
      kicker="13 · Applications"
      title="Four real-world shapes of the problem — tested, with the results as they came out"
      subtitle="Each application is a controlled, synthetic task with a full-cache reference and a pre-written success criterion. Positive and negative outcomes are both reported."
    >
      <div className="grid h-full min-h-0 grid-cols-1 gap-4 md:grid-cols-2">
        {USE_CASES.map((u, i) => (
          <motion.button
            key={u.title}
            onClick={() => go?.(targets[i])}
            initial={{ opacity: 0, y: 24, rotateX: -12 }}
            animate={{ opacity: 1, y: 0, rotateX: 0 }}
            transition={{ delay: 0.1 + i * 0.12, type: "spring", stiffness: 120, damping: 16 }}
            whileHover={{ y: -4, scale: 1.015 }}
            className="flex flex-col gap-2 rounded-2xl border border-border bg-panel/80 p-5 text-left"
          >
            <div className="flex items-center gap-3">
              <span className="text-[34px]">{u.icon}</span>
              <div>
                <div className="text-[19px] font-bold text-text">{u.title}</div>
                <div className="text-[12.5px] text-text-faint">{u.sub}</div>
              </div>
            </div>
            <div className="mt-auto flex flex-wrap items-center gap-2">
              <Pill color={u.vc}>{u.verdict}</Pill>
              <span className="text-[12.5px] text-text-dim">{u.detail}</span>
            </div>
            <span className="text-[11px] text-text-faint">click to open →</span>
          </motion.button>
        ))}
      </div>
    </SlideFrame>
  );
}

/* --------------------------------------------- CONVERSATION PILOT */

const CHAT = [
  { who: "user", text: "Hi, I ordered a standing desk. Please deliver it to my Andheri office." },
  { who: "user", text: "Important: it must be delivered before 10 am — the building closes after.", tag: "early constraint" },
  { who: "agent", text: "Noted! Your desk will go to the Andheri office, before 10 am." },
  { who: "filler", text: "… ~3,500 tokens of order tracking, payment and warranty chat …" },
  { who: "user", text: "Change of plan — send it to my Powai flat instead.", tag: "correction" },
  { who: "agent", text: "Updated: delivering to Powai." },
  { who: "q", text: "Q1: Where should the desk be delivered?   Q2: What delivery-time requirement applies?" },
];

type ConvMetric = "acc" | "current" | "old";

export function ConversationSlide() {
  const [shown, setShown] = useState(0);
  const [metric, setMetric] = useState<ConvMetric>("acc");
  useEffect(() => {
    const t = setInterval(() => setShown((s) => (s >= CHAT.length + 3 ? 0 : s + 1)), 1100);
    return () => clearInterval(t);
  }, []);
  const W = 460;
  const H = 240;
  const x = (i: number) => 50 + (i / 3) * (W - 80);
  const y = (v: number) => H - 30 - v * (H - 50);

  return (
    <SlideFrame
      kicker="14 · Application — support chat"
      title="Can a compressed cache remember both the latest correction and the oldest constraint?"
      subtitle="50 synthetic support transcripts (~4,096 tokens). Each question is answered on a fresh cache after compressing the identical transcript without seeing the question. 900 answers at 10/20% + 900 at 30/40%."
      wide
    >
      <div className="grid h-full min-h-0 gap-4 xl:grid-cols-[0.9fr_1.1fr]">
        <Card className="flex min-h-0 flex-col gap-2 overflow-hidden">
          <span className="text-[12.5px] font-semibold text-text">example transcript (illustrative)</span>
          <div className="flex min-h-0 flex-1 flex-col gap-2 overflow-hidden">
            <AnimatePresence initial={false}>
              {CHAT.slice(0, shown).map((m, i) => (
                <motion.div
                  key={i}
                  layout
                  initial={{ opacity: 0, y: 14, scale: 0.96 }}
                  animate={{ opacity: 1, y: 0, scale: 1 }}
                  exit={{ opacity: 0 }}
                  className={`max-w-[88%] rounded-2xl px-3 py-2 text-[12.5px] ${
                    m.who === "user"
                      ? "self-end rounded-br-sm bg-lane-streaming/25 text-text"
                      : m.who === "agent"
                        ? "self-start rounded-bl-sm bg-panel-2 text-text-dim"
                        : m.who === "filler"
                          ? "self-center bg-transparent italic text-text-faint"
                          : "self-stretch border border-lane-srkv/50 bg-bg/70 font-mono text-[12px] text-lane-srkv"
                  }`}
                >
                  {m.text}
                  {m.tag && (
                    <span className="ml-2 align-middle">
                      <Pill color={m.tag === "correction" ? "var(--lane-recency)" : "var(--lane-full)"}>{m.tag}</Pill>
                    </span>
                  )}
                </motion.div>
              ))}
            </AnimatePresence>
          </div>
        </Card>

        <Card className="flex flex-col gap-3" delay={0.1}>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-[13px] font-semibold text-text">Accuracy vs cache budget</span>
            <Segmented
              options={[
                { label: "Both questions", value: "acc" as ConvMetric },
                { label: "Latest correction", value: "current" as ConvMetric },
                { label: "Old constraint", value: "old" as ConvMetric },
              ]}
              value={metric}
              onChange={setMetric}
            />
          </div>
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
            {[0, 0.25, 0.5, 0.75, 1].map((v) => (
              <g key={v}>
                <line x1={50} x2={W - 30} y1={y(v)} y2={y(v)} stroke="var(--border-soft)" />
                <text x={44} y={y(v) + 4} textAnchor="end" fontSize={10} fill="var(--text-faint)">
                  {Math.round(v * 100)}%
                </text>
              </g>
            ))}
            {CONV_BUDGETS.map((b, i) => (
              <text key={b} x={x(i)} y={H - 10} textAnchor="middle" fontSize={11} fill="var(--text-dim)">
                {b}%
              </text>
            ))}
            <line x1={50} x2={W - 30} y1={y(1)} y2={y(1)} stroke="var(--lane-full)" strokeDasharray="5 4" strokeWidth={2} />
            <text x={W - 32} y={y(1) - 5} textAnchor="end" fontSize={10} fill="var(--lane-full)">
              full cache 100%
            </text>
            {CONVERSATION.map((r, ri) => {
              const vals = r[metric];
              const d = vals.map((v, i) => `${i === 0 ? "M" : "L"}${x(i)},${y(v)}`).join(" ");
              return (
                <g key={r.id}>
                  <motion.path
                    key={`${metric}-${r.id}`}
                    d={d}
                    fill="none"
                    stroke={METHOD_COLOR[r.id]}
                    strokeWidth={r.id === "sr_kv" ? 4 : 2.5}
                    initial={{ pathLength: 0, opacity: 0 }}
                    animate={{ pathLength: 1, opacity: 1 }}
                    transition={{ duration: 1.1, delay: ri * 0.15 }}
                  />
                  {vals.map((v, i) => (
                    <motion.circle
                      key={`${metric}-${i}`}
                      cx={x(i)}
                      r={r.id === "sr_kv" ? 5 : 3.5}
                      fill={METHOD_COLOR[r.id]}
                      initial={{ cy: y(0), opacity: 0 }}
                      animate={{ cy: y(v), opacity: 1 }}
                      transition={{ delay: 0.3 + i * 0.1 + ri * 0.1 }}
                    />
                  ))}
                </g>
              );
            })}
          </svg>
          <Legend items={CONVERSATION.map((r) => ({ label: METHOD_LABEL[r.id], color: METHOD_COLOR[r.id] }))} />
          <div className="mt-auto grid gap-2 text-[12.5px] leading-relaxed text-text-dim md:grid-cols-2">
            <div className="rounded-xl bg-bg/60 p-2.5">
              <b className="text-good">Positive:</b> SR-KV beats recency-only eviction at 20% by +11 pp (95% CI +3 to +19) and holds the old constraint
              far better as budget grows (0.78 → 1.00).
            </div>
            <div className="rounded-xl bg-bg/60 p-2.5">
              <b className="text-danger">Negative:</b> attention-only SnapKV is best at every budget; StreamingLLM forgets the early constraint. The
              pre-set encouragement criterion was not met.
            </div>
          </div>
        </Card>
      </div>
    </SlideFrame>
  );
}

/* ---------------------------------------------- CONSENSUS PILOT */

export function ConsensusSlide() {
  const [budget, setBudget] = useState<"0.1" | "0.2">("0.2");
  const [nIdx, setNIdx] = useState(2);
  useEffect(() => {
    const t = setInterval(() => setNIdx((n) => (n + 1) % 3), 2600);
    return () => clearInterval(t);
  }, []);
  const n = CONSENSUS_N[nIdx];
  const rows = CONSENSUS[budget];
  const diff = CONSENSUS_DIFF[budget];

  return (
    <SlideFrame
      kicker="15 · Application — reinforced corrections"
      title="A pilot deliberately built to favour SR-KV"
      subtitle="The corrected value is restated n = 1, 3 or 5 times late in the passage, against one salient decoy of the old value. Hypothesis: SR-KV's advantage over recency-only eviction should GROW with n (redundant restatements are what clustering can average)."
      wide
    >
      <div className="grid h-full min-h-0 gap-4 xl:grid-cols-[0.8fr_1.2fr]">
        <div className="flex min-h-0 flex-col gap-3">
          <Card>
            <div className="mb-2 flex items-center justify-between">
              <span className="text-[13px] font-semibold text-text">n_reinforcements = {n}</span>
              <span className="text-[11px] text-text-faint">cycling 1 → 3 → 5</span>
            </div>
            <div className="relative flex h-14 items-center rounded-xl bg-bg/60 px-2">
              <motion.span
                className="absolute flex h-8 items-center rounded-md bg-danger/80 px-2 text-[11px] font-bold text-bg"
                style={{ left: "18%" }}
                animate={{ scale: [1, 1.08, 1] }}
                transition={{ repeat: Infinity, duration: 1.6 }}
              >
                decoy: old value
              </motion.span>
              <AnimatePresence>
                {Array.from({ length: n }).map((_, i) => (
                  <motion.span
                    key={`${n}-${i}`}
                    initial={{ opacity: 0, y: -16 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0 }}
                    transition={{ delay: i * 0.12 }}
                    className="absolute h-8 w-4 rounded-sm bg-lane-recency"
                    style={{ left: `${58 + i * 7}%` }}
                  />
                ))}
              </AnimatePresence>
            </div>
            <p className="mt-2 text-[12px] text-text-dim">green = restatements of the corrected value</p>
          </Card>
          <Card accent="var(--danger)" delay={0.1}>
            <div className="flex items-center gap-2">
              <motion.span
                initial={{ scale: 2, opacity: 0, rotate: -12 }}
                animate={{ scale: 1, opacity: 1, rotate: -6 }}
                transition={{ delay: 0.6, type: "spring", stiffness: 200 }}
                className="rounded-lg border-2 border-danger px-3 py-1 text-[18px] font-extrabold tracking-wide text-danger"
              >
                NOT SUPPORTED
              </motion.span>
              <span className="text-[12px] text-text-dim">at both budgets</span>
            </div>
            <div className="mt-3 text-[12.5px] font-semibold text-text">SR-KV − recency-only (accuracy)</div>
            <div className="mt-1 flex items-end gap-3">
              {diff.map((d, i) => (
                <div key={i} className="flex flex-1 flex-col items-center gap-1">
                  <div className="relative flex h-20 w-full items-center justify-center">
                    <div className="absolute top-1/2 w-full border-t border-text-faint" />
                    <motion.div
                      key={`${budget}-${i}`}
                      initial={{ height: 0 }}
                      animate={{ height: `${Math.abs(d) * 200}%` }}
                      transition={{ delay: 0.2 + i * 0.12 }}
                      className="absolute w-8 rounded-sm"
                      style={{
                        background: d >= 0 ? "var(--lane-srkv)" : "var(--danger)",
                        bottom: d >= 0 ? "50%" : undefined,
                        top: d < 0 ? "50%" : undefined,
                        maxHeight: "50%",
                      }}
                    />
                  </div>
                  <span className="font-mono text-[12px] text-text">
                    {d > 0 ? "+" : ""}
                    {d.toFixed(2)}
                  </span>
                  <span className="text-[11px] text-text-faint">n={CONSENSUS_N[i]}</span>
                </div>
              ))}
            </div>
            <p className="mt-2 text-[12px] text-text-dim">Needed: rising with n, CI excluding zero at n=3 and n=5. Neither budget is monotonic.</p>
          </Card>
        </div>

        <Card className="flex flex-col gap-3" delay={0.15}>
          <div className="flex items-center justify-between">
            <span className="text-[13px] font-semibold text-text">Accuracy by method and n (50 per cell, 1,650 answers)</span>
            <Segmented
              options={[
                { label: "10% budget", value: "0.1" as const },
                { label: "20% budget", value: "0.2" as const },
              ]}
              value={budget}
              onChange={setBudget}
            />
          </div>
          <div className="flex flex-1 items-end gap-5 px-2 pb-1">
            {CONSENSUS_N.map((nn, gi) => (
              <div key={nn} className="flex flex-1 flex-col items-center gap-2">
                <div className="flex h-[230px] w-full items-end justify-center gap-1.5">
                  {rows.map((r, ri) => (
                    <div key={r.id} className="flex h-full flex-1 flex-col items-center justify-end">
                      <span className="mb-0.5 font-mono text-[10px] text-text-dim">{Math.round(r.v[gi] * 100)}</span>
                      <motion.div
                        key={`${budget}-${r.id}-${gi}`}
                        initial={{ height: 0 }}
                        animate={{ height: `${r.v[gi] * 88}%`, opacity: nn === n ? 1 : 0.55 }}
                        transition={{ delay: gi * 0.15 + ri * 0.05, duration: 0.7, ease: [0.22, 1, 0.36, 1] }}
                        className="w-full rounded-t-md"
                        style={{ background: METHOD_COLOR[r.id as MethodId], boxShadow: r.id === "sr_kv" ? "0 0 12px var(--lane-srkv)" : undefined }}
                      />
                    </div>
                  ))}
                </div>
                <span className={`text-[13px] font-semibold ${nn === n ? "text-text" : "text-text-faint"}`}>n = {nn}</span>
              </div>
            ))}
          </div>
          <Legend items={rows.map((r) => ({ label: METHOD_LABEL[r.id], color: METHOD_COLOR[r.id] }))} />
          <p className="text-[12.5px] leading-relaxed text-text-dim">
            Redundancy helps <b className="text-text">every</b> method (StreamingLLM 4% → 100% at 20%), so it does not single out clustering. At 20%, n=3,
            SR-KV is significantly <b className="text-danger">worse</b> than SnapKV (−0.30). Full cache = 100% in every cell. Clustering costs ~4× a
            hard-eviction method&apos;s compression time here.
          </p>
        </Card>
      </div>
    </SlideFrame>
  );
}
