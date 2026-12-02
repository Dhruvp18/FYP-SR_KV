"""Paired workday-level analysis for the daily notes assistant pilot."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

VARIANTS = ("project_owner", "next_step")
METHODS = ("full", "streaming_llm", "snapkv_unified", "recency_hard_evict", "sr_kv")
BOOTSTRAP_SEED = 261015


def paired_interval(treatment, control):
    ids = sorted(set(treatment) & set(control))
    if set(treatment) != set(control) or len(ids) != 50:
        raise ValueError("Comparisons require the same 50 complete workdays")
    differences = np.array([treatment[i] - control[i] for i in ids], dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(ids), size=(10000, len(ids)))
    means = differences[draws].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"n_workdays": len(ids), "difference": float(differences.mean()),
            "ci_low": float(lo), "ci_high": float(hi)}


def analyse(rows, budgets=(0.3, 0.4)):
    if not rows:
        raise ValueError("No pilot records")
    contexts, groups = defaultdict(set), defaultdict(list)
    for row in rows:
        contexts[row["sample_idx"]].add(row["context_sha256"])
        groups[(row["method"], row["budget"])].append(row)
    if len(contexts) != 50 or any(len(hashes) != 1 for hashes in contexts.values()):
        raise ValueError("Expected 50 shared workday contexts across every condition")

    summary, scores_by_condition, variants = {}, {}, {}
    for (method, budget), records in sorted(groups.items()):
        by_day, by_variant = defaultdict(list), defaultdict(list)
        for row in records:
            if row["variant"] not in VARIANTS:
                raise ValueError(f"Unexpected question type: {row['variant']}")
            by_day[row["sample_idx"]].append(row)
            by_variant[row["variant"]].append(row["accuracy"])
        if set(by_variant) != set(VARIANTS) or any(len(pair) != 2 for pair in by_day.values()):
            raise ValueError(f"Incomplete paired questions for {method} at {budget}")
        day_scores = {idx: float(np.mean([r["accuracy"] for r in pair]))
                      for idx, pair in by_day.items()}
        scores_by_condition[(method, budget)] = day_scores
        variants[(method, budget)] = {v: float(np.mean(by_variant[v])) for v in VARIANTS}
        summary[f"{method}/b{budget}"] = {
            "n_workdays": len(day_scores), "accuracy": float(np.mean(list(day_scores.values()))),
            "by_question_type": variants[(method, budget)],
            "mean_seconds": float(np.mean([r["seconds"] for r in records])),
            "peak_gpu_gib": max(r["max_memory_allocated"] for r in records) / 1024**3,
        }

    comparisons, rankings = {}, {}
    primary = True
    for budget in budgets:
        sr = scores_by_condition.get(("sr_kv", budget))
        snap = scores_by_condition.get(("snapkv_unified", budget))
        if sr is None or snap is None:
            primary = False
            continue
        comparisons[f"sr_kv minus snapkv_unified/b{budget}"] = paired_interval(sr, snap)
        ci = comparisons[f"sr_kv minus snapkv_unified/b{budget}"]
        primary &= ci["ci_low"] > 0 and all(
            variants[("sr_kv", budget)][v] >= variants[("snapkv_unified", budget)][v]
            for v in VARIANTS)
        ordered = sorted(((m, summary[f"{m}/b{budget}"]["accuracy"])
                          for m in METHODS if m != "full"),
                         key=lambda pair: (-pair[1], pair[0]))
        rankings[str(budget)] = [{"rank": i, "method": m, "accuracy": a}
                                 for i, (m, a) in enumerate(ordered, 1)]
    return {"summary": summary, "paired_comparisons": comparisons,
            "compressed_method_ranking": rankings,
            "primary_exploratory_signal": bool(primary),
            "bootstrap": {"unit": "workday", "draws": 10000,
                          "seed": BOOTSTRAP_SEED, "interval": "paired percentile 95%"},
            "note": "Synthetic daily-note benchmark; exploratory mechanism test only."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--budgets", type=float, nargs="+", default=[0.3, 0.4])
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.results.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    report = analyse(rows, args.budgets)
    output = args.results.with_name("pilot_analysis.json")
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
