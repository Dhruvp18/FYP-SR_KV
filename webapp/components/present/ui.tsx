"use client";

import { animate, motion, useInView, useMotionValue, useTransform, type Variants } from "framer-motion";
import { ReactNode, useEffect, useRef } from "react";

export const EASE = [0.22, 1, 0.36, 1] as const;

export const fadeUp: Variants = {
  hidden: { opacity: 0, y: 18 },
  show: (i: number = 0) => ({ opacity: 1, y: 0, transition: { duration: 0.5, delay: 0.08 * i, ease: EASE } }),
};

export function SlideFrame({
  kicker,
  title,
  subtitle,
  children,
  wide,
}: {
  kicker: string;
  title: ReactNode;
  subtitle?: ReactNode;
  children: ReactNode;
  wide?: boolean;
}) {
  return (
    <div className={`mx-auto flex h-full w-full ${wide ? "max-w-[1400px]" : "max-w-6xl"} min-h-0 flex-col gap-5 px-6 py-6 md:px-10`}>
      <motion.div initial="hidden" animate="show" className="shrink-0">
        <motion.div variants={fadeUp} custom={0} className="text-[12px] font-semibold uppercase tracking-[0.18em] text-lane-srkv">
          {kicker}
        </motion.div>
        <motion.h2 variants={fadeUp} custom={1} className="mt-1 text-[30px] font-bold leading-tight tracking-tight text-text md:text-[36px]">
          {title}
        </motion.h2>
        {subtitle && (
          <motion.p variants={fadeUp} custom={2} className="mt-2 max-w-3xl text-[15px] leading-relaxed text-text-dim">
            {subtitle}
          </motion.p>
        )}
      </motion.div>
      <div className="min-h-0 flex-1">{children}</div>
    </div>
  );
}

export function Card({
  children,
  className = "",
  accent,
  delay = 0,
}: {
  children: ReactNode;
  className?: string;
  accent?: string;
  delay?: number;
}) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 16, scale: 0.98 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      transition={{ duration: 0.45, delay, ease: [0.22, 1, 0.36, 1] }}
      className={`rounded-2xl border bg-panel/90 p-4 ${className}`}
      style={{ borderColor: accent ? `color-mix(in srgb, ${accent} 40%, var(--border))` : "var(--border)" }}
    >
      {children}
    </motion.div>
  );
}

export function CountUp({
  to,
  decimals = 0,
  suffix = "",
  prefix = "",
  duration = 1.1,
  className = "",
}: {
  to: number;
  decimals?: number;
  suffix?: string;
  prefix?: string;
  duration?: number;
  className?: string;
}) {
  const ref = useRef<HTMLSpanElement>(null);
  const inView = useInView(ref, { once: false });
  const mv = useMotionValue(0);
  const text = useTransform(mv, (v) => `${prefix}${v.toLocaleString(undefined, { minimumFractionDigits: decimals, maximumFractionDigits: decimals })}${suffix}`);
  useEffect(() => {
    if (!inView) return;
    const c = animate(mv, to, { duration, ease: [0.22, 1, 0.36, 1] });
    return () => c.stop();
  }, [to, inView, mv, duration]);
  return <motion.span ref={ref} className={className}>{text}</motion.span>;
}

export function Segmented<T extends string | number>({
  options,
  value,
  onChange,
  color = "var(--lane-srkv)",
}: {
  options: { label: ReactNode; value: T }[];
  value: T;
  onChange: (v: T) => void;
  color?: string;
}) {
  return (
    <div className="inline-flex flex-wrap items-center gap-1 rounded-xl border border-border bg-panel-2 p-1">
      {options.map((o) => {
        const active = o.value === value;
        return (
          <button
            key={String(o.value)}
            onClick={() => onChange(o.value)}
            className="relative rounded-lg px-3 py-1.5 text-[12.5px] font-semibold transition-colors"
            style={{ color: active ? "var(--bg)" : "var(--text-dim)" }}
          >
            {active && (
              <motion.span
                layoutId={`seg-${options.map((x) => String(x.value)).join("|")}`}
                className="absolute inset-0 rounded-lg"
                style={{ background: color }}
                transition={{ type: "spring", stiffness: 500, damping: 38 }}
              />
            )}
            <span className="relative">{o.label}</span>
          </button>
        );
      })}
    </div>
  );
}

export function Switch({ on, onChange, label, color = "var(--lane-srkv)" }: { on: boolean; onChange: (v: boolean) => void; label: ReactNode; color?: string }) {
  return (
    <button onClick={() => onChange(!on)} className="flex items-center gap-2.5 text-left">
      <span
        className="relative inline-flex h-6 w-11 shrink-0 items-center rounded-full border transition-colors"
        style={{ background: on ? color : "var(--panel-2)", borderColor: on ? color : "var(--border)" }}
      >
        <motion.span
          className="absolute h-4.5 w-4.5 rounded-full bg-text shadow"
          animate={{ left: on ? 22 : 3 }}
          transition={{ type: "spring", stiffness: 600, damping: 32 }}
          style={{ width: 18, height: 18 }}
        />
      </span>
      <span className="font-mono text-[13px] text-text">
        {label} = <span style={{ color: on ? color : "var(--danger)" }}>{on ? "True" : "False"}</span>
      </span>
    </button>
  );
}

// Horizontal animated bars. value/max in the same units.
export function HBars({
  rows,
  max = 100,
  suffix = "%",
  decimals = 0,
  refLines = [],
  height = 30,
}: {
  rows: { label: ReactNode; value: number; color: string; note?: ReactNode; bold?: boolean }[];
  max?: number;
  suffix?: string;
  decimals?: number;
  refLines?: { value: number; label: string; color?: string }[];
  height?: number;
}) {
  return (
    <div className="relative flex flex-col gap-2.5">
      {rows.map((r, i) => (
        <div key={i} className="grid grid-cols-[130px_1fr_70px] items-center gap-3">
          <span className={`truncate text-[13px] ${r.bold ? "font-bold text-text" : "text-text-dim"}`}>{r.label}</span>
          <div className="relative overflow-hidden rounded-lg bg-panel-2" style={{ height }}>
            <motion.div
              className="h-full rounded-lg"
              style={{ background: `linear-gradient(90deg, color-mix(in srgb, ${r.color} 55%, transparent), ${r.color})` }}
              initial={{ width: 0 }}
              animate={{ width: `${Math.max(0, Math.min(100, (100 * r.value) / max))}%` }}
              transition={{ duration: 0.9, delay: 0.1 + i * 0.08, ease: [0.22, 1, 0.36, 1] }}
            />
            {refLines.map((l) => (
              <div
                key={l.label}
                className="absolute top-0 h-full border-l-2 border-dashed"
                style={{ left: `${(100 * l.value) / max}%`, borderColor: l.color ?? "var(--text-faint)" }}
              />
            ))}
            {r.note && <span className="absolute inset-y-0 right-2 flex items-center text-[11px] text-text-dim">{r.note}</span>}
          </div>
          <span className={`text-right font-mono text-[14px] ${r.bold ? "font-bold text-text" : "text-text-dim"}`}>
            <CountUp to={r.value} decimals={decimals} suffix={suffix} />
          </span>
        </div>
      ))}
      {refLines.length > 0 && (
        <div className="grid grid-cols-[130px_1fr_70px] gap-3">
          <span />
          <div className="relative h-4">
            {refLines.map((l) => (
              <span
                key={l.label}
                className="absolute -translate-x-1/2 whitespace-nowrap text-[10.5px] font-semibold"
                style={{ left: `${(100 * l.value) / max}%`, color: l.color ?? "var(--text-faint)" }}
              >
                {l.label}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export function Legend({ items }: { items: { label: string; color: string; dashed?: boolean }[] }) {
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
      {items.map((it) => (
        <span key={it.label} className="flex items-center gap-1.5 text-[12px] text-text-dim">
          <span
            className="inline-block h-2.5 w-4 rounded-sm"
            style={it.dashed ? { border: `2px dashed ${it.color}` } : { background: it.color }}
          />
          {it.label}
        </span>
      ))}
    </div>
  );
}

export function Pill({ children, color = "var(--lane-srkv)" }: { children: ReactNode; color?: string }) {
  return (
    <span
      className="inline-flex items-center rounded-full px-2.5 py-0.5 text-[11.5px] font-semibold"
      style={{ color, background: `color-mix(in srgb, ${color} 15%, transparent)`, border: `1px solid color-mix(in srgb, ${color} 35%, transparent)` }}
    >
      {children}
    </span>
  );
}

export function Formula({ children }: { children: ReactNode }) {
  return <div className="rounded-xl border border-border bg-bg/60 px-4 py-3 font-mono text-[14px] text-text">{children}</div>;
}
