"""Paired analysis for the frozen semantic-corroboration work-order pilot."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

VARIANTS = ("asset_owner", "handling_rule")
METHODS = ("full", "streaming_llm", "snapkv_unified", "recency_hard_evict", "sr_kv")
BOOTSTRAP_SEED = 261015


def paired_interval(treatment, control):
    ids = sorted(set(treatment) & set(control))
    if set(treatment) != set(control) or len(ids) != 50:
        raise ValueError("Primary comparisons require the same 50 complete work orders")
    differences = np.array([treatment[i] - control[i] for i in ids], dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(ids), size=(10000, len(ids)))
    means = differences[draws].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"n_work_orders": len(ids), "difference": float(differences.mean()),
            "ci_low": float(lo), "ci_high": float(hi)}


def analyse(rows, budgets=(0.3, 0.4)):
    if not rows:
        raise ValueError("No pilot records")
    contexts = defaultdict(set)
    groups = defaultdict(list)
    for row in rows:
        contexts[row["sample_idx"]].add(row["context_sha256"])
        groups[(row["method"], row["budget"])].append(row)
    if any(len(hashes) != 1 for hashes in contexts.values()):
        raise ValueError("Methods or questions saw different work-order contexts")

    summary, paired_scores = {}, {}
    for (method, budget), records in sorted(groups.items()):
        by_work_order = defaultdict(list)
        by_variant = defaultdict(list)
        for row in records:
            by_work_order[row["sample_idx"]].append(row)
            by_variant[row["variant"]].append(row["accuracy"])
        if set(by_variant) != set(VARIANTS) or any(
                len(pair) != 2 or {row["variant"] for row in pair} != set(VARIANTS)
                for pair in by_work_order.values()):
            raise ValueError(f"Incomplete paired questions for {method} at budget {budget}")
        scores = {idx: float(np.mean([r["accuracy"] for r in pair]))
                  for idx, pair in by_work_order.items()}
        paired_scores[(method, budget)] = scores
        summary[f"{method}/b{budget}"] = {
            "n_work_orders": len(scores),
            "accuracy": float(np.mean(list(scores.values()))),
            "both_correct": float(np.mean([
                all(r["accuracy"] == 1.0 for r in pair) for pair in by_work_order.values()])),
            "by_variant": {variant: float(np.mean(by_variant[variant])) for variant in VARIANTS},
            "mean_seconds": float(np.mean([r["seconds"] for r in records])),
            "mean_compression_seconds": float(np.mean([r["compression_seconds"] for r in records])),
            "peak_gpu_gib": max(r["max_memory_allocated"] for r in records) / 1024**3,
        }

    comparisons = {}
    for budget in budgets:
        treatment = paired_scores.get(("sr_kv", budget))
        if treatment is None:
            continue
        for baseline in ("snapkv_unified", "recency_hard_evict", "streaming_llm", "full"):
            control_budget = 1.0 if baseline == "full" else budget
            control = paired_scores.get((baseline, control_budget))
            if control is not None:
                comparisons[f"sr_kv minus {baseline}/b{budget}"] = paired_interval(treatment, control)

    compressed_ranks = {}
    for budget in budgets:
        ordered = sorted(
            ((method, summary[f"{method}/b{budget}"]["accuracy"])
             for method in METHODS if method != "full"),
            key=lambda item: (-item[1], item[0]))
        compressed_ranks[str(budget)] = [
            {"rank": rank, "method": method, "accuracy": accuracy}
            for rank, (method, accuracy) in enumerate(ordered, start=1)
        ]

    primary_positive = True
    for budget in budgets:
        comparison = comparisons.get(f"sr_kv minus snapkv_unified/b{budget}", {})
        sr, snap = summary.get(f"sr_kv/b{budget}", {}), summary.get(f"snapkv_unified/b{budget}", {})
        primary_positive &= (comparison.get("ci_low", -1.0) > 0 and
                             all(sr.get("by_variant", {}).get(v, -1.0) >=
                                 snap.get("by_variant", {}).get(v, 2.0) for v in VARIANTS))

    return {
        "summary": summary,
        "paired_comparisons": comparisons,
        "compressed_method_ranking": compressed_ranks,
        "primary_exploratory_signal": bool(primary_positive),
        "primary_hypothesis": "SR-KV exceeds SnapKV on both budgets without a lower mean on either query type.",
        "bootstrap": {"unit": "work order", "draws": 10000, "seed": BOOTSTRAP_SEED,
                      "interval": "paired percentile 95%"},
        "note": "Synthetic work-order facts in a real-prose haystack; exploratory mechanism test only.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--budgets", type=float, nargs="+", default=[0.3, 0.4])
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.results.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    result = analyse(rows, args.budgets)
    output = args.results.with_name("pilot_analysis.json")
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
