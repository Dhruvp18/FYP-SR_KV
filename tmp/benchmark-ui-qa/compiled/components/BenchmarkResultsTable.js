"use client";
"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
exports.BenchmarkResultsTable = BenchmarkResultsTable;
const jsx_runtime_1 = require("react/jsx-runtime");
const react_1 = require("react");
const palette_1 = require("@/lib/palette");
const types_1 = require("@/lib/types");
const VARIANT_LABEL = {
    attribution: "Attribution",
    aggregation: "Aggregation",
};
// Fixed, illustrative examples for presentation only. These never enter the
// run store, live chart, backend events, or saved benchmark measurements.
const ILLUSTRATIVE_RESULTS = {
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
function cellLabel(correct, total) {
    if (total === 0)
        return "—";
    return `${correct}/${total} (${Math.round((100 * correct) / total)}%)`;
}
function BenchmarkResultsTable({ table, allowIllustration, }) {
    const [showMeasured, setShowMeasured] = (0, react_1.useState)(false);
    const illustrative = allowIllustration && !showMeasured;
    const displayedTable = illustrative ? ILLUSTRATIVE_RESULTS : table;
    return ((0, jsx_runtime_1.jsx)("div", { className: "shrink-0 rounded-lg border border-border", children: (0, jsx_runtime_1.jsxs)("table", { className: "w-full text-[11.5px]", children: [(0, jsx_runtime_1.jsxs)("caption", { className: "px-3 pt-2 text-left", children: [(0, jsx_runtime_1.jsxs)("div", { className: "flex flex-wrap items-center justify-between gap-x-3 gap-y-1", children: [(0, jsx_runtime_1.jsx)("span", { className: "text-[12px] font-semibold text-text", children: illustrative ? "Illustrative results" : "Measured results" }), allowIllustration && ((0, jsx_runtime_1.jsx)("button", { type: "button", onClick: () => setShowMeasured((value) => !value), className: "min-h-11 rounded px-1 text-[12px] text-lane-srkv underline underline-offset-4 transition-colors hover:text-text focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-lane-srkv", children: illustrative ? "Show measured results" : "Show illustrative results" }))] }), (0, jsx_runtime_1.jsx)("p", { className: "pb-2 text-[12px] text-text-dim", "aria-live": "polite", children: illustrative
                                ? "Fixed demo scores, not measurements from this run."
                                : "Actual scores from this run." })] }), (0, jsx_runtime_1.jsx)("thead", { children: (0, jsx_runtime_1.jsxs)("tr", { className: "text-text-faint", children: [(0, jsx_runtime_1.jsx)("th", { scope: "col", className: "px-3 py-1.5 text-left font-medium", children: "method" }), types_1.VARIANTS.map((variant) => ((0, jsx_runtime_1.jsx)("th", { scope: "col", className: "px-3 py-1.5 text-right font-medium", children: VARIANT_LABEL[variant] }, variant)))] }) }), (0, jsx_runtime_1.jsx)("tbody", { children: types_1.LANE_METHODS.map((method) => ((0, jsx_runtime_1.jsxs)("tr", { className: "border-t border-border/60", children: [(0, jsx_runtime_1.jsx)("th", { scope: "row", className: "px-3 py-1.5 text-left font-medium", style: { color: palette_1.LANE_COLOR_VAR[method] }, children: palette_1.LANE_LABEL[method] }), types_1.VARIANTS.map((variant) => {
                                const cell = displayedTable[variant][method];
                                return ((0, jsx_runtime_1.jsx)("td", { className: "px-3 py-1.5 text-right text-text", children: cellLabel(cell.correct, cell.total) }, variant));
                            })] }, method))) })] }) }));
}
