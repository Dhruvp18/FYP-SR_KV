"use client";

import { AnimatePresence, motion } from "framer-motion";
import Link from "next/link";
import { ComponentType, useCallback, useEffect, useState } from "react";
import { ConsensusSlide, ConversationSlide, UseCasesSlide } from "./ApplicationSlides";
import { FindingsSlide, LiveDemoSlide, ThanksSlide } from "./ClosingSlides";
import { LandscapeSlide, ProblemSlide, TitleSlide } from "./IntroSlides";
import { CompareSlide, PlaygroundSlide, UnifiedSlide } from "./MethodSlides";
import { CostSlide, Exp1ResultsSlide, Exp1TaskSlide, Exp2Slide } from "./ResultsSlides";
import { PipelineSlide, RopeSlide, SweepSlide } from "./SrkvSlides";

type SlideProps = { go: (id: string) => void };

const SLIDES: { id: string; chapter: string; title: string; C: ComponentType<SlideProps> }[] = [
  { id: "title", chapter: "Intro", title: "SR-KV", C: TitleSlide },
  { id: "problem", chapter: "Intro", title: "The KV cache problem", C: ProblemSlide },
  { id: "landscape", chapter: "Intro", title: "Survey & gaps", C: LandscapeSlide },
  { id: "pipeline", chapter: "Method", title: "SR-KV pipeline", C: PipelineSlide },
  { id: "playground", chapter: "Method", title: "Method playground", C: PlaygroundSlide },
  { id: "compare", chapter: "Method", title: "All methods side by side", C: CompareSlide },
  { id: "unified", chapter: "Method", title: "One class, two switches", C: UnifiedSlide },
  { id: "rope", chapter: "Method", title: "RoPE-exact merging", C: RopeSlide },
  { id: "sweep", chapter: "Method", title: "Choosing α, β", C: SweepSlide },
  { id: "exp1-task", chapter: "Experiments", title: "Exp 1 · task", C: Exp1TaskSlide },
  { id: "exp1", chapter: "Experiments", title: "Exp 1 · results", C: Exp1ResultsSlide },
  { id: "exp2", chapter: "Experiments", title: "Exp 2 · streaming logs", C: Exp2Slide },
  { id: "cost", chapter: "Experiments", title: "Memory & runtime", C: CostSlide },
  { id: "usecases", chapter: "Applications", title: "Applications overview", C: UseCasesSlide },
  { id: "conversation", chapter: "Applications", title: "Support-chat state", C: ConversationSlide },
  { id: "consensus", chapter: "Applications", title: "Reinforced corrections", C: ConsensusSlide },
  { id: "live-demo", chapter: "Demo", title: "Live demo", C: LiveDemoSlide },
  { id: "findings", chapter: "Conclusion", title: "Findings & future scope", C: FindingsSlide },
  { id: "thanks", chapter: "Conclusion", title: "Thank you", C: ThanksSlide },
];

const CHAPTERS = [...new Set(SLIDES.map((s) => s.chapter))];

function indexFromHash() {
  if (typeof window === "undefined") return 0;
  const i = SLIDES.findIndex((s) => `#${s.id}` === window.location.hash);
  return i >= 0 ? i : 0;
}

export function Deck() {
  const [[idx, dir], setState] = useState<[number, number]>([0, 0]);
  const [menu, setMenu] = useState(false);

  useEffect(() => {
    const init = setTimeout(() => setState([indexFromHash(), 0]), 0);
    const onHash = () => setState(([cur]) => [indexFromHash(), indexFromHash() >= cur ? 1 : -1]);
    window.addEventListener("hashchange", onHash);
    return () => {
      clearTimeout(init);
      window.removeEventListener("hashchange", onHash);
    };
  }, []);

  const goIndex = useCallback((i: number) => {
    const n = Math.max(0, Math.min(SLIDES.length - 1, i));
    setState(([cur]) => [n, n >= cur ? 1 : -1]);
    history.replaceState(null, "", `#${SLIDES[n].id}`);
  }, []);
  const go = useCallback((id: string) => goIndex(SLIDES.findIndex((s) => s.id === id)), [goIndex]);

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA") return;
      if (["ArrowRight", "PageDown", " "].includes(e.key)) {
        e.preventDefault();
        goIndex(idx + 1);
      } else if (["ArrowLeft", "PageUp"].includes(e.key)) {
        e.preventDefault();
        goIndex(idx - 1);
      } else if (e.key === "Home") goIndex(0);
      else if (e.key === "End") goIndex(SLIDES.length - 1);
      else if (e.key.toLowerCase() === "m") setMenu((m) => !m);
      else if (e.key === "Escape") setMenu(false);
      else if (e.key.toLowerCase() === "f") {
        if (document.fullscreenElement) document.exitFullscreen();
        else document.documentElement.requestFullscreen?.();
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [idx, goIndex]);

  const slide = SLIDES[idx];
  const S = slide.C;

  return (
    <div className="deck-bg relative flex h-full min-h-0 flex-col">
      {/* progress */}
      <div className="absolute left-0 right-0 top-0 z-30 h-[3px] bg-border-soft">
        <motion.div
          className="h-full"
          style={{ background: "linear-gradient(90deg, var(--lane-srkv), var(--lane-merge))" }}
          animate={{ width: `${(100 * (idx + 1)) / SLIDES.length}%` }}
          transition={{ type: "spring", stiffness: 120, damping: 24 }}
        />
      </div>

      {/* top bar */}
      <div className="z-20 flex shrink-0 items-center gap-3 px-5 pt-3">
        <button
          onClick={() => setMenu((m) => !m)}
          className="flex items-center gap-2 rounded-lg border border-border bg-panel/70 px-2.5 py-1.5 text-[12px] font-semibold text-text-dim hover:text-text"
        >
          ☰ <span className="hidden sm:inline">Contents</span>
        </button>
        <div className="hidden items-center gap-1 md:flex">
          {CHAPTERS.map((c) => {
            const first = SLIDES.findIndex((s) => s.chapter === c);
            const active = slide.chapter === c;
            return (
              <button
                key={c}
                onClick={() => goIndex(first)}
                className="relative rounded-md px-2.5 py-1 text-[12px] font-semibold"
                style={{ color: active ? "var(--text)" : "var(--text-faint)" }}
              >
                {active && <motion.span layoutId="chapter-pill" className="absolute inset-0 rounded-md bg-panel-2" />}
                <span className="relative">{c}</span>
              </button>
            );
          })}
        </div>
        <div className="ml-auto flex items-center gap-2">
          <Link
            href="/demo"
            className="rounded-lg bg-lane-srkv px-3 py-1.5 text-[12px] font-bold text-bg hover:brightness-110"
          >
            ▶ Live demo
          </Link>
          <span className="font-mono text-[12px] text-text-faint">
            {idx + 1}/{SLIDES.length}
          </span>
        </div>
      </div>

      {/* slide */}
      <div className="relative min-h-0 flex-1 overflow-hidden">
        <AnimatePresence mode="wait" custom={dir}>
          <motion.div
            key={slide.id}
            custom={dir}
            variants={{
              enter: (d: number) => ({ opacity: 0, x: d * 60 }),
              center: { opacity: 1, x: 0 },
              exit: (d: number) => ({ opacity: 0, x: d * -60 }),
            }}
            initial="enter"
            animate="center"
            exit="exit"
            transition={{ duration: 0.28, ease: "easeOut" }}
            className="absolute inset-0 overflow-y-auto"
          >
            <S go={go} />
          </motion.div>
        </AnimatePresence>
      </div>

      {/* bottom nav */}
      <div className="z-20 flex shrink-0 items-center justify-between px-5 pb-3">
        <button
          onClick={() => goIndex(idx - 1)}
          disabled={idx === 0}
          className="rounded-lg border border-border bg-panel/70 px-3 py-1.5 text-[12.5px] text-text-dim hover:text-text disabled:opacity-30"
        >
          ← {idx > 0 ? SLIDES[idx - 1].title : ""}
        </button>
        <div className="flex items-center gap-1">
          {SLIDES.map((s, i) => (
            <button
              key={s.id}
              onClick={() => goIndex(i)}
              title={s.title}
              className="h-1.5 rounded-full transition-all"
              style={{ width: i === idx ? 22 : 7, background: i === idx ? "var(--lane-srkv)" : i < idx ? "var(--text-faint)" : "var(--border)" }}
            />
          ))}
        </div>
        <button
          onClick={() => goIndex(idx + 1)}
          disabled={idx === SLIDES.length - 1}
          className="rounded-lg border border-border bg-panel/70 px-3 py-1.5 text-[12.5px] text-text-dim hover:text-text disabled:opacity-30"
        >
          {idx < SLIDES.length - 1 ? SLIDES[idx + 1].title : ""} →
        </button>
      </div>

      {/* contents overlay */}
      <AnimatePresence>
        {menu && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={() => setMenu(false)}
            className="absolute inset-0 z-40 flex bg-bg/70 backdrop-blur-sm"
          >
            <motion.div
              initial={{ x: -340 }}
              animate={{ x: 0 }}
              exit={{ x: -340 }}
              transition={{ type: "spring", stiffness: 260, damping: 30 }}
              onClick={(e) => e.stopPropagation()}
              className="flex h-full w-[320px] flex-col gap-4 overflow-y-auto border-r border-border bg-panel p-5"
            >
              <div className="text-[18px] font-bold">
                <span className="glow-text">SR-KV</span> <span className="text-text-dim">presentation</span>
              </div>
              {CHAPTERS.map((c) => (
                <div key={c}>
                  <div className="mb-1 text-[11px] font-semibold uppercase tracking-[0.16em] text-text-faint">{c}</div>
                  {SLIDES.map((s, i) =>
                    s.chapter !== c ? null : (
                      <button
                        key={s.id}
                        onClick={() => {
                          goIndex(i);
                          setMenu(false);
                        }}
                        className="flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left text-[13.5px] hover:bg-panel-2"
                        style={{ color: i === idx ? "var(--lane-srkv)" : "var(--text)" }}
                      >
                        <span className="w-5 font-mono text-[11px] text-text-faint">{i + 1}</span>
                        {s.title}
                      </button>
                    ),
                  )}
                </div>
              ))}
              <Link href="/demo" className="mt-auto rounded-lg bg-lane-srkv px-3 py-2 text-center text-[13px] font-bold text-bg">
                ▶ Open live demo
              </Link>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
