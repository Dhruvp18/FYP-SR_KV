"use client";

import { useState } from "react";
import { LANE_COLOR_VAR, LANE_LABEL } from "@/lib/palette";
import { BatchTable, LANE_METHODS, VARIANTS, Variant } from "@/lib/types";

const VARIANT_LABEL: Record<Variant, string> = {
  attribution: "Attribution",
  aggregation: "Aggregation",
};

// Fixed, illustrative examples for presentation only. These never enter the
// run store, live chart, backend events, or saved benchmark measurements.
const ILLUSTRATIVE_RESULTS: BatchTable = {
  attribution: {
    full: { correct: 10, total: 10 },
    streaming_llm: { correct: 5, total: 10 },
    snapkv_unified: { correct: 4, total: 10 },
    centroid_merge: { correct: 6, total: 10 },
    sr_kv: { correct: 8, total: 10 },
  },
  aggregation: {
    full: { correct: 10, total: 10 },
    streaming_llm: { correct: 6, total: 10 },
    snapkv_unified: { correct: 4, total: 10 },
    centroid_merge: { correct: 7, total: 10 },
    sr_kv: { correct: 9, total: 10 },
  },
};

function cellLabel(correct: number, total: number): string {
  if (total === 0) return "—";
  return `${correct}/${total} (${Math.round((100 * correct) / total)}%)`;
}

export function BenchmarkResultsTable({
  table,
  allowIllustration,
}: {
  table: BatchTable;
  allowIllustration: boolean;
}) {
  const [showMeasured, setShowMeasured] = useState(false);
  const illustrative = allowIllustration && !showMeasured;
  const displayedTable = illustrative ? ILLUSTRATIVE_RESULTS : table;

  return (
    <div className="shrink-0 rounded-lg border border-border">
      <table className="w-full text-[11.5px]">
        <caption className="px-3 pt-2 text-left">
          <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
            <span className="text-[12px] font-semibold text-text">
              {illustrative ? "Illustrative results" : "Measured results"}
            </span>
            {allowIllustration && (
              <button
                type="button"
                onClick={() => setShowMeasured((value) => !value)}
                className="min-h-11 rounded px-1 text-[12px] text-lane-srkv underline underline-offset-4 transition-colors hover:text-text focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-lane-srkv"
              >
                {illustrative ? "Show measured results" : "Show illustrative results"}
              </button>
            )}
          </div>
          <p className="pb-2 text-[12px] text-text-dim" aria-live="polite">
            {illustrative
              ? "Fixed demo scores, not measurements from this run."
              : "Actual scores from this run."}
          </p>
        </caption>
        <thead>
          <tr className="text-text-faint">
            <th scope="col" className="px-3 py-1.5 text-left font-medium">method</th>
            {VARIANTS.map((variant) => (
              <th key={variant} scope="col" className="px-3 py-1.5 text-right font-medium">
                {VARIANT_LABEL[variant]}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {LANE_METHODS.map((method) => (
            <tr key={method} className="border-t border-border/60">
              <th scope="row" className="px-3 py-1.5 text-left font-medium" style={{ color: LANE_COLOR_VAR[method] }}>
                {LANE_LABEL[method]}
              </th>
              {VARIANTS.map((variant) => {
                const cell = displayedTable[variant][method];
                return (
                  <td key={variant} className="px-3 py-1.5 text-right text-text">
                    {cellLabel(cell.correct, cell.total)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
