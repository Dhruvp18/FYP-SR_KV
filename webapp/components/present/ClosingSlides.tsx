"use client";

import { motion } from "framer-motion";
import Link from "next/link";
import { useEffect, useState } from "react";
import { Card, CountUp, Pill, SlideFrame } from "./ui";

const WS_URL = process.env.NEXT_PUBLIC_WS_URL ?? "ws://localhost:8000/ws/generate";
const HEALTH_URL = WS_URL.replace(/^ws/, "http").replace(/\/ws\/generate$/, "/health");

type Health = "checking" | "ready" | "loading" | "offline";

function useBackendHealth(): Health {
  const [h, setH] = useState<Health>("checking");
  useEffect(() => {
    let alive = true;
    async function poll() {
      try {
        const r = await fetch(HEALTH_URL, { cache: "no-store" });
        const j = await r.json();
        if (alive) setH(j.model_loaded ? "ready" : "loading");
      } catch {
        if (alive) setH("offline");
      }
    }
    poll();
    const t = setInterval(poll, 3000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, []);
  return h;
}

/* --------------------------------------------------------- LIVE DEMO */

export function LiveDemoSlide() {
  const health = useBackendHealth();
  const hc = { checking: "var(--text-faint)", ready: "var(--good)", loading: "var(--lane-full)", offline: "var(--danger)" }[health];
  const label = {
    checking: "checking backend…",
    ready: "backend online · model loaded",
    loading: "backend online · model still loading",
    offline: "backend offline",
  }[health];
  return (
    <SlideFrame
      kicker="16 · Live demo"
      title="Cache Lens: the real cache classes, a real model, live"
      subtitle="Not a simulation. The demo imports src/caches/* directly, runs Qwen2.5-0.5B-Instruct on CPU, and drives all five methods token-by-token on a real attribution question — passage compressed first, question appended after."
    >
      <div className="grid h-full min-h-0 gap-5 lg:grid-cols-[1fr_1fr]">
        <div className="flex flex-col gap-4">
          <Card accent={hc}>
            <div className="flex items-center gap-3">
              <span className="relative flex h-3.5 w-3.5">
                {health === "ready" && <span className="pulse-dot absolute h-3.5 w-3.5 rounded-full" style={{ background: hc }} />}
                <span className="h-3.5 w-3.5 rounded-full" style={{ background: hc }} />
              </span>
              <span className="text-[15px] font-semibold text-text">{label}</span>
              <span className="ml-auto font-mono text-[11px] text-text-faint">{HEALTH_URL}</span>
            </div>
            {health === "offline" && (
              <div className="mt-3 rounded-lg bg-bg/70 p-3 font-mono text-[12px] leading-relaxed text-text-dim">
                # terminal 1 — repo root, venv active
                <br />
                <span className="text-text">make demo-backend</span>
                <br /># (or) python -m uvicorn server.app:app --port 8000
              </div>
            )}
          </Card>
          <Link href="/demo" className="block">
            <motion.div
              whileHover={{ scale: 1.02 }}
              whileTap={{ scale: 0.98 }}
              className="flex items-center justify-between rounded-2xl p-6 text-bg"
              style={{ background: "linear-gradient(120deg, var(--lane-srkv), #5eead4 60%, var(--lane-merge))" }}
            >
              <div>
                <div className="text-[26px] font-extrabold">Open the live demo →</div>
                <div className="text-[13px] font-semibold opacity-80">single question · or benchmark mode (10 questions × 2 variants)</div>
              </div>
              <motion.span animate={{ x: [0, 8, 0] }} transition={{ repeat: Infinity, duration: 1.4 }} className="text-[40px]">
                ▶
              </motion.span>
            </motion.div>
          </Link>
          <p className="text-[12px] text-text-faint">Press Esc or use the “Presentation” button in the demo to come back to this slide.</p>
        </div>
        <Card delay={0.1} className="flex flex-col gap-3">
          <div className="text-[13px] font-semibold text-text">What the examiner will see</div>
          {[
            ["1", "Five lanes run in lock-step", "Full · StreamingLLM · SnapKV · Centroid-merge · SR-KV, interleaved one token at a time"],
            ["2", "Every word coloured by fate", "kept · folded into a centroid · evicted — read straight off each cache's bookkeeping"],
            ["3", "Real get_stats() every step", "cache sizes race in a live bar chart; conservation law checked at every step"],
            ["4", "Then the question", "each method answers A/B/C/D; correct ✓ / ✗ and a per-method walkthrough"],
          ].map(([n, a, b], i) => (
            <motion.div
              key={n}
              initial={{ opacity: 0, x: 16 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: 0.2 + i * 0.12 }}
              className="flex gap-3"
            >
              <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-lane-srkv text-[13px] font-bold text-bg">{n}</span>
              <div>
                <div className="text-[14px] font-semibold text-text">{a}</div>
                <div className="text-[12.5px] text-text-dim">{b}</div>
              </div>
            </motion.div>
          ))}
          <div className="mt-auto flex flex-wrap gap-2">
            <Pill>FastAPI + WebSocket</Pill>
            <Pill color="var(--lane-merge)">Next.js + Framer Motion</Pill>
            <Pill color="var(--lane-full)">same code as the experiments</Pill>
          </div>
        </Card>
      </div>
    </SlideFrame>
  );
}

/* ---------------------------------------------------------- FINDINGS */

const RQS = [
  {
    q: "RQ1 · Tight-budget retrieval",
    a: "SR-KV best compressed at 10% (28%) and 15% (30%); CIs support it over both baselines at 10%.",
    tone: "good",
  },
  { q: "RQ2 · Streaming", a: "Joint-best compressed (5/12), one behind full — diagnostic only (full failed the solvability gate).", tone: "mid" },
  { q: "RQ3 · Cost", a: "14.00 vs 166.88 MiB retained KV (−91.6%, 11.9×); ≈2× SnapKV runtime in streaming, +3% in single-pass QA.", tone: "good" },
  {
    q: "RQ4 · Which part helps?",
    a: "Merging alone never reproduced SR-KV's gain; in streaming recency-only = SR-KV. The recency term carries most of the effect.",
    tone: "mid",
  },
];

const NEGATIVES = [
  "Centroid merging was worse than hard eviction on perplexity at all 6 tested settings (Phase 8).",
  "Support-chat pilot: attention-only SnapKV beat SR-KV at every budget.",
  "Reinforced-correction pilot — designed to favour SR-KV — showed no dose-response: NOT SUPPORTED.",
  "RoPE position convention made no measurable difference (76 / 76 / 77%).",
];

export function FindingsSlide() {
  return (
    <SlideFrame
      kicker="17 · What we found"
      title="Promising under hidden-question compression — and honest about where it isn't"
      wide
    >
      <div className="grid h-full min-h-0 gap-4 xl:grid-cols-[1.2fr_1fr]">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {RQS.map((r, i) => (
            <Card key={r.q} delay={0.08 * i} accent={r.tone === "good" ? "var(--good)" : "var(--lane-full)"}>
              <div className="text-[13px] font-bold" style={{ color: r.tone === "good" ? "var(--good)" : "var(--lane-full)" }}>
                {r.q}
              </div>
              <p className="mt-1.5 text-[13px] leading-relaxed text-text-dim">{r.a}</p>
            </Card>
          ))}
          <Card delay={0.35} className="md:col-span-2">
            <div className="grid grid-cols-3 gap-3 text-center">
              <div>
                <div className="text-[34px] font-extrabold text-lane-srkv">
                  <CountUp to={91.6} decimals={1} suffix="%" />
                </div>
                <div className="text-[11.5px] text-text-dim">less retained KV memory</div>
              </div>
              <div>
                <div className="text-[34px] font-extrabold text-lane-srkv">
                  +<CountUp to={55.6} decimals={1} suffix="%" />
                </div>
                <div className="text-[11.5px] text-text-dim">more correct than SnapKV @10%</div>
              </div>
              <div>
                <div className="text-[34px] font-extrabold text-lane-full">
                  <CountUp to={2.3} decimals={1} suffix="×" />
                </div>
                <div className="text-[11.5px] text-text-dim">streaming ingestion time vs SnapKV</div>
              </div>
            </div>
          </Card>
        </div>
        <div className="flex min-h-0 flex-col gap-3">
          <Card accent="var(--danger)" delay={0.2}>
            <div className="text-[13px] font-bold text-danger">Negative results we report, not hide</div>
            <ul className="mt-2 flex flex-col gap-2">
              {NEGATIVES.map((n, i) => (
                <motion.li
                  key={n}
                  initial={{ opacity: 0, x: 12 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: 0.4 + i * 0.1 }}
                  className="flex gap-2 text-[12.5px] leading-snug text-text-dim"
                >
                  <span className="text-danger">✗</span>
                  {n}
                </motion.li>
              ))}
            </ul>
          </Card>
          <Card delay={0.3}>
            <div className="text-[13px] font-bold text-text">Future scope</div>
            <ul className="mt-2 grid grid-cols-1 gap-1.5 text-[12.5px] text-text-dim">
              <li>⚡ Faster clustering / fused kernels to close the 2× gap</li>
              <li>🎚 Adaptive β per task or per head</li>
              <li>🧪 More seeds, a recency-only attribution ablation, bigger models</li>
              <li>🧱 Stack with KV quantization (KIVI) and per-layer budgets (PyramidKV)</li>
              <li>🔍 Trace answers to the retained / merged slots that produced them</li>
            </ul>
          </Card>
        </div>
      </div>
    </SlideFrame>
  );
}

export function ThanksSlide() {
  return (
    <div className="relative flex h-full flex-col items-center justify-center gap-5 overflow-hidden text-center">
      <div className="grid-dots pointer-events-none absolute inset-0 opacity-60" />
      <motion.h1
        initial={{ opacity: 0, scale: 0.9 }}
        animate={{ opacity: 1, scale: 1 }}
        transition={{ type: "spring", stiffness: 90 }}
        className="text-[72px] font-extrabold tracking-tight"
      >
        <span className="glow-text">Thank you</span>
      </motion.h1>
      <motion.p initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.4 }} className="text-[18px] text-text-dim">
        Questions?
      </motion.p>
      <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.6 }} className="flex flex-col gap-1 text-[13px] text-text-dim">
        <span className="font-mono text-text">github.com/Dhruvp18/FYP-SR_KV</span>
        <span>Code · configs · every result file — every number in this deck is reproducible.</span>
      </motion.div>
    </div>
  );
}
