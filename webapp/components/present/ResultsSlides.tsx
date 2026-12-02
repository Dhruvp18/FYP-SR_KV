"use client";

import { AnimatePresence, motion } from "framer-motion";
import { useEffect, useMemo, useState } from "react";
import {
  EXP1,
  EXP1_BOOT,
  EXP1_CACHE,
  EXP1_PAIRED,
  EXP1_TIME,
  EXP2,
  EXP2_FULL_TOKENS,
  EXP2_SCEN,
  EXP2_SCENARIOS,
  METHOD_COLOR,
  METHOD_LABEL,
  MIB_PER_TOKEN,
} from "@/lib/results";
import { Card, CountUp, HBars, Pill, Segmented, SlideFrame } from "./ui";

/* ---------------------------------------------------- EXP 1: ATTRIBUTION */

export function Exp1TaskSlide() {
  const [stage, setStage] = useState(0);
  useEffect(() => {
    const t = setInterval(() => setStage((s) => (s + 1) % 4), 2600);
    return () => clearInterval(t);
  }, []);
  const marks = [
    { d: 8, kind: "fact", text: "Mira is on the red team." },
    { d: 20, kind: "decoy", text: "Arun is on the blue team." },
    { d: 32, kind: "fact", text: "Mira wears the red badge." },
    { d: 58, kind: "fact", text: "Records list Mira under red." },
    { d: 68, kind: "decoy", text: "Lena is on the green team." },
    { d: 84, kind: "fact", text: "Mira's team colour: red." },
  ];
  return (
    <SlideFrame
      kicker="09 · Experiment 1 — the task"
      title="Attribution retrieval with the question hidden during compression"
      subtitle="~8,192 tokens of Paul Graham essays with one entity→attribute fact restated four ways, plus two decoys. 50 passages (seed 1234), identical across methods and budgets."
    >
      <div className="grid h-full min-h-0 gap-5 lg:grid-cols-[1.2fr_1fr]">
        <Card className="flex flex-col gap-4">
          <div className="flex items-center gap-2 text-[13px] font-semibold text-text">Two-pass protocol</div>
          <div className="relative h-14 rounded-xl border border-border bg-panel-2">
            <motion.div
              className="absolute inset-y-0 left-0 rounded-xl"
              style={{ background: "color-mix(in srgb, var(--text-faint) 30%, transparent)" }}
              animate={{ width: stage >= 1 ? "100%" : "0%" }}
              transition={{ duration: stage >= 1 ? 1.6 : 0 }}
            />
            {marks.map((m) => (
              <motion.div
                key={m.d}
                className="absolute top-1/2 h-8 w-2 -translate-y-1/2 rounded-sm"
                style={{ left: `${m.d}%`, background: m.kind === "fact" ? "var(--lane-full)" : "var(--danger)" }}
                animate={{ opacity: stage >= 2 ? (m.kind === "fact" ? 0.5 : 0.35) : 1, scaleY: stage >= 2 ? 0.6 : 1 }}
                title={m.text}
              />
            ))}
            <span className="absolute -bottom-5 left-0 text-[10.5px] text-text-faint">0%</span>
            <span className="absolute -bottom-5 right-0 text-[10.5px] text-text-faint">100% depth</span>
          </div>
          <div className="mt-3 grid grid-cols-3 gap-2 text-center text-[12px]">
            {["① read passage", "② compress to 10% / 15%", "③ append question, answer"].map((t, i) => (
              <motion.div
                key={t}
                animate={{
                  borderColor: stage === i + 1 ? "var(--lane-srkv)" : "var(--border)",
                  color: stage === i + 1 ? "var(--text)" : "var(--text-faint)",
                }}
                className="rounded-lg border px-2 py-2 font-semibold"
              >
                {t}
              </motion.div>
            ))}
          </div>
          <AnimatePresence>
            {stage === 3 && (
              <motion.div
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0 }}
                className="rounded-xl border border-lane-srkv/40 bg-bg/60 p-3 font-mono text-[12.5px] text-text"
              >
                Q: Which team is Mira on?
                <br />
                A) blue &nbsp; B) <span className="text-lane-full">red</span> &nbsp; C) green &nbsp; D) yellow
              </motion.div>
            )}
          </AnimatePresence>
          <p className="text-[12.5px] leading-relaxed text-text-dim">
            The question arrives <b className="text-text">after</b> compression, at its true positions — so no method can &quot;cheat&quot; by
            attending to it. No single restatement looks important on its own.
          </p>
        </Card>
        <div className="flex flex-col gap-3">
          {marks.map((m, i) => (
            <motion.div
              key={m.d}
              initial={{ opacity: 0, x: 20 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: 0.15 * i }}
              className="flex items-center gap-3 rounded-xl border border-border bg-panel/80 px-3 py-2"
            >
              <span className="w-12 font-mono text-[12px] text-text-faint">{m.d}%</span>
              <Pill color={m.kind === "fact" ? "var(--lane-full)" : "var(--danger)"}>{m.kind === "fact" ? "fact" : "decoy"}</Pill>
              <span className="text-[13px] text-text">{m.text}</span>
            </motion.div>
          ))}
          <p className="text-[11.5px] text-text-faint">Illustrative wording; the real templates are in eval/gist_mcq.py (appendix A).</p>
        </div>
      </div>
    </SlideFrame>
  );
}

function Waffle({ both, srkvOnly, baseOnly, neither }: { both: number; srkvOnly: number; baseOnly: number; neither: number }) {
  const cells = [
    ...Array(both).fill("both"),
    ...Array(srkvOnly).fill("srkv"),
    ...Array(baseOnly).fill("base"),
    ...Array(neither).fill("none"),
  ];
  const color: Record<string, string> = {
    both: "var(--good)",
    srkv: "var(--lane-srkv)",
    base: "var(--danger)",
    none: "var(--panel-2)",
  };
  return (
    <div className="grid grid-cols-10 gap-1.5">
      {cells.map((c, i) => (
        <motion.div
          key={`${i}-${c}`}
          initial={{ scale: 0, rotate: -30 }}
          animate={{ scale: 1, rotate: 0, background: color[c] }}
          transition={{ delay: i * 0.012, type: "spring", stiffness: 300, damping: 18 }}
          className="aspect-square rounded-[4px]"
          style={{ boxShadow: c === "srkv" ? "0 0 10px var(--lane-srkv)" : undefined }}
        />
      ))}
    </div>
  );
}

export function Exp1ResultsSlide() {
  const [budget, setBudget] = useState<"b10" | "b15">("b10");
  const [pairIdx, setPairIdx] = useState(0);
  const pairs = EXP1_PAIRED.filter((p) => p.budget === (budget === "b10" ? "10%" : "15%"));
  const pair = pairs[pairIdx] ?? pairs[0];
  return (
    <SlideFrame
      kicker="10 · Experiment 1 — results"
      title={
        <>
          SR-KV is the best compressed method at both budgets: <span className="text-lane-srkv">28%</span> and{" "}
          <span className="text-lane-srkv">30%</span>
        </>
      }
      wide
    >
      <div className="grid h-full min-h-0 gap-4 xl:grid-cols-[1.1fr_1fr_0.9fr]">
        <Card className="flex flex-col gap-3">
          <div className="flex items-center justify-between">
            <span className="text-[13px] font-semibold text-text">Accuracy (50 questions)</span>
            <Segmented
              options={[
                { label: "10% budget", value: "b10" as const },
                { label: "15% budget", value: "b15" as const },
              ]}
              value={budget}
              onChange={(b) => {
                setBudget(b);
                setPairIdx(0);
              }}
            />
          </div>
          <HBars
            key={budget}
            rows={[
              ...EXP1.rows.map((r) => ({ label: METHOD_LABEL[r.id], value: r[budget], color: METHOD_COLOR[r.id], bold: r.id === "sr_kv" })),
              { label: "Full cache", value: EXP1.full, color: "var(--lane-full)" },
            ]}
            refLines={[{ value: 25, label: "chance 25%", color: "var(--text-faint)" }]}
            height={34}
          />
          <div className="mt-auto grid grid-cols-3 gap-2 text-center">
            {[
              { v: budget === "b10" ? 55.6 : 36.4, l: "more correct than SnapKV" },
              { v: budget === "b10" ? 55.6 : 66.7, l: "more than centroid merge" },
              { v: budget === "b10" ? 90.1 : 85.1, l: "less KV memory than full" },
            ].map((x) => (
              <div key={x.l} className="rounded-xl bg-bg/60 p-2">
                <div className="text-[22px] font-bold text-lane-srkv">
                  <CountUp key={`${budget}${x.l}`} to={x.v} decimals={1} suffix="%" prefix={x.l.startsWith("less") ? "−" : "+"} />
                </div>
                <div className="text-[10.5px] text-text-dim">{x.l}</div>
              </div>
            ))}
          </div>
        </Card>

        <Card className="flex flex-col gap-3" delay={0.1}>
          <div className="flex items-center justify-between gap-2">
            <span className="text-[13px] font-semibold text-text">Question by question</span>
            <Segmented
              options={pairs.map((p, i) => ({ label: `vs ${METHOD_LABEL[p.baseline]}`, value: i }))}
              value={pairIdx}
              onChange={setPairIdx}
              color="var(--lane-merge)"
            />
          </div>
          <Waffle key={`${budget}-${pairIdx}`} {...pair} />
          <div className="grid grid-cols-2 gap-1 text-[11.5px] text-text-dim">
            <span><span className="text-good">■</span> both correct ({pair.both})</span>
            <span><span className="text-lane-srkv">■</span> only SR-KV ({pair.srkvOnly})</span>
            <span><span className="text-danger">■</span> only baseline ({pair.baseOnly})</span>
            <span><span className="text-text-faint">■</span> both wrong ({pair.neither})</span>
          </div>
          <p className="text-[12px] text-text-dim">
            At 10%, <b className="text-text">every</b> question a baseline got right, SR-KV also got right — plus 5 more.
          </p>
        </Card>

        <div className="flex min-h-0 flex-col gap-3">
          <Card delay={0.2}>
            <div className="mb-2 text-[13px] font-semibold text-text">Paired bootstrap 95% CI (pp)</div>
            <div className="relative flex flex-col gap-2.5">
              <div className="absolute bottom-0 top-0 border-l border-dashed border-text-faint" style={{ left: `calc(40% + ${(0 + 5) * (60 / 30)}%)` }} />
              {EXP1_BOOT.map((b, i) => {
                const pos = (v: number) => `${((v + 5) / 30) * 100}%`;
                const sig = b.lo > 0;
                return (
                  <div key={i} className="grid grid-cols-[40%_60%] items-center">
                    <span className="text-[11px] text-text-dim">
                      {b.label} <span className="text-text-faint">@{b.budget}</span>
                    </span>
                    <div className="relative h-4">
                      <motion.div
                        initial={{ scaleX: 0 }}
                        animate={{ scaleX: 1 }}
                        transition={{ delay: 0.3 + i * 0.15 }}
                        className="absolute top-1/2 h-[3px] -translate-y-1/2 rounded"
                        style={{ left: pos(b.lo), width: `calc(${pos(b.hi)} - ${pos(b.lo)})`, background: sig ? "var(--lane-srkv)" : "var(--text-faint)" }}
                      />
                      <motion.div
                        initial={{ scale: 0 }}
                        animate={{ scale: 1 }}
                        transition={{ delay: 0.5 + i * 0.15 }}
                        className="absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full"
                        style={{ left: pos(b.diff), background: sig ? "var(--lane-srkv)" : "var(--text-faint)" }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
            <p className="mt-2 text-[11.5px] text-text-dim">3 of 4 intervals exclude zero; 15% vs SnapKV is inconclusive [−2, +20].</p>
          </Card>
          <Card delay={0.3}>
            <div className="mb-1 text-[13px] font-semibold text-text">Cost of merging here</div>
            <div className="text-[12.5px] text-text-dim">
              End-to-end per question: SnapKV {EXP1_TIME.snapkv10}s → SR-KV {EXP1_TIME.srkv10}s{" "}
              <b className="text-text">(+3%)</b> — compression runs once, amortised over an 8k prefill.
            </div>
            <div className="mt-2 text-[12px] text-text-dim">
              10% cache: {EXP1_CACHE[3].slots} slots = {EXP1_CACHE[3].mib} MiB vs {EXP1_CACHE[0].mib} MiB full; SR-KV spends{" "}
              {EXP1_CACHE[4].centroids} of them on centroids.
            </div>
          </Card>
          <Card delay={0.4} accent="var(--lane-full)">
            <p className="text-[12px] leading-relaxed text-text-dim">
              <b className="text-lane-full">Honest reading:</b> the pre-registered primary test (merge vs evict) did <b className="text-text">not</b> show
              a gain — centroid merge alone ≤ SnapKV. SR-KV&apos;s lead is a secondary finding, and far below the full cache&apos;s 84%.
            </p>
          </Card>
        </div>
      </div>
    </SlideFrame>
  );
}

/* ------------------------------------------------- EXP 2: STREAMING LOGS */

const LOG_LINES: { lvl: "INFO" | "ERROR" | "RECOVERY"; svc: string; msg: string }[] = [
  { lvl: "INFO", svc: "database", msg: "routine trace batch written" },
  { lvl: "INFO", svc: "queue", msg: "maintenance check scheduled" },
  { lvl: "INFO", svc: "payments", msg: "configuration snapshot unchanged" },
  { lvl: "ERROR", svc: "database", msg: "connection refused by database endpoint" },
  { lvl: "INFO", svc: "auth", msg: "routine trace batch written" },
  { lvl: "INFO", svc: "database", msg: "request completed successfully" },
  { lvl: "INFO", svc: "queue", msg: "consumer lag nominal" },
  { lvl: "RECOVERY", svc: "database", msg: "incident closed after verified restoration" },
  { lvl: "INFO", svc: "payments", msg: "settlement batch posted" },
  { lvl: "ERROR", svc: "auth", msg: "token signer unavailable" },
  { lvl: "INFO", svc: "queue", msg: "maintenance check scheduled" },
  { lvl: "INFO", svc: "auth", msg: "request completed successfully" },
];

export function Exp2Slide() {
  const [n, setN] = useState(0);
  useEffect(() => {
    const t = setInterval(() => setN((x) => (x + 1) % (LOG_LINES.length + 4)), 900);
    return () => clearInterval(t);
  }, []);
  const visible = LOG_LINES.slice(0, Math.min(n, LOG_LINES.length));
  const open = useMemo(() => {
    const s = new Set<string>();
    visible.forEach((l) => {
      if (l.lvl === "ERROR") s.add(l.svc);
      if (l.lvl === "RECOVERY") s.delete(l.svc);
    });
    return [...s];
  }, [visible]);
  const [view, setView] = useState<"acc" | "scen">("acc");

  return (
    <SlideFrame
      kicker="11 · Experiment 2 — streaming application"
      title="Incident monitoring over a growing service-log stream"
      subtitle="Logs arrive in 256-token chunks; compressed caches are capped at 512 slots. At 3 checkpoints per stream we ask: which service has an unresolved failure? (only an explicit RECOVERY closes one)."
      wide
    >
      <div className="grid h-full min-h-0 gap-4 xl:grid-cols-[1fr_1.15fr]">
        <Card className="flex min-h-0 flex-col gap-2">
          <div className="flex items-center justify-between text-[12.5px]">
            <span className="font-semibold text-text">live stream (illustrative)</span>
            <span className="text-text-dim">
              open incident:{" "}
              <AnimatePresence mode="wait">
                <motion.b
                  key={open.join(",") || "none"}
                  initial={{ opacity: 0, y: 4 }}
                  animate={{ opacity: 1, y: 0 }}
                  className={open.length ? "text-danger" : "text-good"}
                >
                  {open.length ? open.join(", ") : "NONE"}
                </motion.b>
              </AnimatePresence>
            </span>
          </div>
          <div className="flex min-h-0 flex-1 flex-col justify-end gap-1 overflow-hidden rounded-xl bg-bg/70 p-3 font-mono text-[12px]">
            <AnimatePresence initial={false}>
              {visible.map((l, i) => (
                <motion.div
                  key={i}
                  layout
                  initial={{ opacity: 0, x: -20 }}
                  animate={{ opacity: 1, x: 0 }}
                  exit={{ opacity: 0 }}
                  className="truncate"
                >
                  <span className="text-text-faint">[00:{String(i).padStart(2, "0")}:00]</span>{" "}
                  <span
                    className="font-bold"
                    style={{ color: l.lvl === "ERROR" ? "var(--danger)" : l.lvl === "RECOVERY" ? "var(--good)" : "var(--text-dim)" }}
                  >
                    {l.lvl}
                  </span>{" "}
                  <span className="text-lane-streaming">service={l.svc}</span> <span className="text-text-dim">{l.msg}</span>
                </motion.div>
              ))}
            </AnimatePresence>
          </div>
          <div className="flex items-center gap-2 text-[11.5px] text-text-dim">
            KV cache
            <div className="relative h-3 flex-1 overflow-hidden rounded-full bg-panel-2">
              <motion.div className="h-full rounded-full bg-lane-full" animate={{ width: `${Math.min(100, (visible.length / LOG_LINES.length) * 100)}%` }} />
              <div className="absolute inset-y-0 border-l-2 border-lane-srkv" style={{ left: "40%" }} />
            </div>
            <span className="text-lane-srkv">512-slot cap</span>
          </div>
          <div className="grid grid-cols-4 gap-1.5 text-center text-[11px]">
            {["persistent", "recovery", "recurrence", "handoff"].map((s) => (
              <span key={s} className="rounded-md border border-border px-1 py-1 text-text-dim">
                {s}
              </span>
            ))}
          </div>
        </Card>

        <Card className="flex min-h-0 flex-col gap-3" delay={0.1}>
          <div className="flex items-center justify-between">
            <span className="text-[13px] font-semibold text-text">12 checkpoints per method</span>
            <Segmented
              options={[
                { label: "Accuracy", value: "acc" as const },
                { label: "By scenario", value: "scen" as const },
              ]}
              value={view}
              onChange={setView}
            />
          </div>
          {view === "acc" ? (
            <>
              <HBars
                rows={EXP2.map((r) => ({
                  label: METHOD_LABEL[r.id],
                  value: r.correct,
                  color: METHOD_COLOR[r.id],
                  bold: r.id === "sr_kv",
                  note: `missed alerts ${Math.round(r.missed * 100)}%`,
                }))}
                max={12}
                suffix="/12"
                height={28}
              />
              <p className="text-[12.5px] text-text-dim">
                SR-KV ties recency-only for best compressed (5/12), one behind the full cache, and cuts missed alerts from 90% (SnapKV) to 70%. No
                method ever raised a false alert.
              </p>
            </>
          ) : (
            <div className="grid grid-cols-[120px_repeat(4,1fr)] gap-1.5 text-center">
              <span />
              {EXP2_SCENARIOS.map((s) => (
                <span key={s} className="text-[11.5px] font-semibold text-text-dim">
                  {s}
                </span>
              ))}
              {EXP2_SCEN.map((r, ri) => (
                <div key={r.id} className="contents">
                  <span className="text-left text-[12.5px] font-semibold" style={{ color: METHOD_COLOR[r.id] }}>
                    {METHOD_LABEL[r.id]}
                  </span>
                  {r.v.map((v, ci) => (
                    <motion.div
                      key={ci}
                      initial={{ opacity: 0, scale: 0.6 }}
                      animate={{ opacity: 1, scale: 1 }}
                      transition={{ delay: (ri * 4 + ci) * 0.025 }}
                      className="rounded-md py-1.5 font-mono text-[12.5px]"
                      style={{
                        background: `color-mix(in srgb, var(--lane-srkv) ${Math.round(v * 80)}%, var(--panel-2))`,
                        color: v > 0.5 ? "var(--bg)" : "var(--text)",
                      }}
                    >
                      {v.toFixed(2)}
                    </motion.div>
                  ))}
                </div>
              ))}
            </div>
          )}
          <div className="mt-auto rounded-xl border border-lane-full/40 bg-bg/50 p-3 text-[12px] leading-relaxed text-text-dim">
            <b className="text-lane-full">Caveat:</b> the full cache only scored 6/12 and failed the pre-set solvability gate (≥10/12), so this is a
            diagnostic, not a ranking. SR-KV = recency-only on every answer → here the <b className="text-text">recency term</b>, not merging, does the
            work.
          </div>
        </Card>
      </div>
    </SlideFrame>
  );
}

/* --------------------------------------------------------- COST SLIDE */

export function CostSlide() {
  const [len, setLen] = useState(EXP2_FULL_TOKENS);
  const full = len * MIB_PER_TOKEN;
  const cap = Math.min(len, 512) * MIB_PER_TOKEN;
  const maxX = 131072;
  const W = 520;
  const H = 220;
  const x = (t: number) => 40 + (t / maxX) * (W - 60);
  const y = (m: number) => H - 30 - (m / 3584) * (H - 50);
  return (
    <SlideFrame
      kicker="12 · Memory vs time"
      title={
        <>
          <span className="text-lane-srkv">91.6% less</span> retained KV memory — paid for in time
        </>
      }
      subtitle="Every compressed method shares the same bound; what differs is accuracy and runtime. Merging methods re-cluster after every 256-token chunk in streaming."
      wide
    >
      <div className="grid h-full min-h-0 gap-4 xl:grid-cols-[1.2fr_1fr]">
        <Card className="flex flex-col gap-3">
          <div className="flex items-baseline justify-between">
            <span className="text-[13px] font-semibold text-text">Retained KV vs stream length (Qwen2.5-1.5B, fp16)</span>
            <span className="font-mono text-[13px] text-text-dim">{len.toLocaleString()} tokens</span>
          </div>
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
            {[0, 1024, 2048, 3072].map((m) => (
              <g key={m}>
                <line x1={40} x2={W - 20} y1={y(m)} y2={y(m)} stroke="var(--border-soft)" />
                <text x={34} y={y(m) + 4} textAnchor="end" fontSize={10} fill="var(--text-faint)">
                  {m >= 1024 ? `${m / 1024} GiB` : "0"}
                </text>
              </g>
            ))}
            {[0, 32768, 65536, 98304, 131072].map((t) => (
              <text key={t} x={x(t)} y={H - 12} textAnchor="middle" fontSize={10} fill="var(--text-faint)">
                {t / 1024}k
              </text>
            ))}
            <motion.line
              x1={x(0)}
              y1={y(0)}
              x2={x(maxX)}
              y2={y(maxX * MIB_PER_TOKEN)}
              stroke="var(--lane-full)"
              strokeWidth={3}
              initial={{ pathLength: 0 }}
              animate={{ pathLength: 1 }}
              transition={{ duration: 1.4 }}
            />
            <motion.line
              x1={x(0)}
              y1={y(cap)}
              x2={x(maxX)}
              y2={y(512 * MIB_PER_TOKEN)}
              stroke="var(--lane-srkv)"
              strokeWidth={3}
              initial={{ pathLength: 0 }}
              animate={{ pathLength: 1 }}
              transition={{ duration: 1.4, delay: 0.3 }}
            />
            <circle cx={x(EXP2_FULL_TOKENS)} cy={y(166.88)} r={4} fill="var(--text)" />
            <line x1={x(len)} x2={x(len)} y1={y(0)} y2={y(full)} stroke="var(--text-dim)" strokeDasharray="4 4" />
            <circle cx={x(len)} cy={y(full)} r={6} fill="var(--lane-full)" />
            <circle cx={x(len)} cy={y(cap)} r={6} fill="var(--lane-srkv)" />
          </svg>
          <input
            type="range"
            min={1024}
            max={131072}
            step={1024}
            value={len}
            onChange={(e) => setLen(Number(e.target.value))}
            className="w-full accent-[var(--lane-srkv)]"
          />
          <div className="grid grid-cols-3 gap-2 text-center">
            <div className="rounded-xl bg-bg/60 p-2">
              <div className="font-mono text-[20px] font-bold text-lane-full">{full.toFixed(1)} MiB</div>
              <div className="text-[11px] text-text-dim">full cache</div>
            </div>
            <div className="rounded-xl bg-bg/60 p-2">
              <div className="font-mono text-[20px] font-bold text-lane-srkv">{cap.toFixed(1)} MiB</div>
              <div className="text-[11px] text-text-dim">SR-KV, 512 slots</div>
            </div>
            <div className="rounded-xl bg-bg/60 p-2">
              <div className="font-mono text-[20px] font-bold text-text">{(full / cap).toFixed(1)}×</div>
              <div className="text-[11px] text-text-dim">smaller</div>
            </div>
          </div>
          <p className="text-[11px] text-text-faint">6,103-token point (●) is measured: 166.88 vs 14.00 MiB. Other lengths are computed from the measured 28 KiB/token.</p>
        </Card>
        <Card className="flex flex-col gap-3" delay={0.1}>
          <div className="text-[13px] font-semibold text-text">Mean ingestion time per 256-token chunk (s)</div>
          <HBars
            rows={[...EXP2]
              .sort((a, b) => a.ingest - b.ingest)
              .map((r) => ({ label: METHOD_LABEL[r.id], value: r.ingest, color: METHOD_COLOR[r.id], bold: r.id === "sr_kv" }))}
            max={1.8}
            suffix="s"
            decimals={2}
            height={24}
          />
          <div className="text-[13px] font-semibold text-text">Mean answering time (s)</div>
          <HBars
            rows={[...EXP2]
              .sort((a, b) => a.answer - b.answer)
              .map((r) => ({ label: METHOD_LABEL[r.id], value: r.answer, color: METHOD_COLOR[r.id], bold: r.id === "sr_kv" }))}
            max={1.1}
            suffix="s"
            decimals={2}
            height={20}
          />
          <p className="mt-auto text-[12.5px] leading-relaxed text-text-dim">
            Merging is ≈<b className="text-text">2.3×</b> SnapKV in streaming (spherical k-means after every chunk) but only{" "}
            <b className="text-text">+3%</b> end-to-end when compression runs once per document (Exp. 1). Peak GPU: 3.34 → 2.96 GiB at ~6k tokens.
          </p>
        </Card>
      </div>
    </SlideFrame>
  );
}
