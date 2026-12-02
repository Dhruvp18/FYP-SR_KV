"""Generate the paper's attribution figure directly from saved question records."""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "research_paper_figures"
OUT.mkdir(parents=True, exist_ok=True)
cells = defaultdict(list)
for line in (ROOT / "results/phase8_gist_attr_qwen2.5-1.5b.jsonl").read_text().splitlines():
    row = json.loads(line)
    cells[(row["method"], row["budget"])].append(row["accuracy"])
full = [json.loads(line)["accuracy"] for line in
        (ROOT / "results/phase8_gist_attr_full_qwen2.5-1.5b.jsonl").read_text().splitlines()]
assert len(full) == 50 and sum(full) == 42
methods = [("snapkv_unified", "SnapKV (unified)", "#4477AA", ""),
           ("centroid_merge", "Centroid merge", "#BBBBBB", "///"),
           ("sr_kv", "SR-KV", "#228833", "...")]
expected = {("snapkv_unified", .1): 9, ("snapkv_unified", .15): 11,
            ("centroid_merge", .1): 9, ("centroid_merge", .15): 9,
            ("sr_kv", .1): 14, ("sr_kv", .15): 15}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "svg.fonttype": "none", "axes.linewidth": .7})
fig, ax = plt.subplots(figsize=(6.8, 4.25))
x = np.arange(2)
width = .23
for i, (method, label, color, hatch) in enumerate(methods):
    scores = []
    for budget in (.1, .15):
        values = cells[(method, budget)]
        assert len(values) == 50 and sum(values) == expected[(method, budget)]
        scores.append(100 * sum(values) / len(values))
    bars = ax.bar(x + (i - 1) * width, scores, width, label=label,
                  color=color, edgecolor="#303030", linewidth=.6, hatch=hatch, zorder=3)
    ax.bar_label(bars, labels=[f"{score:.0f}%" for score in scores], padding=4, fontsize=9)
ax.axhline(84, color="#333333", linestyle=(0, (5, 3)), linewidth=1.2, zorder=2)
ax.text(.98, 85.8, "Full-cache reference: 84% (42/50)",
        transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=8.5)
ax.set(xticks=x, xticklabels=["10%", "15%"], xlabel="Retained cache budget",
       ylabel="Attribution accuracy (%)", ylim=(0, 100), yticks=np.arange(0, 101, 20))
ax.set_xlim(-.6, 1.6)
ax.grid(axis="y", color="#E2E2E2", linewidth=.6, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.17), ncol=3,
          frameon=False, fontsize=8.5, handlelength=1.6, columnspacing=1.5)
fig.subplots_adjust(left=.12, right=.98, bottom=.15, top=.86)
for extension in ("png", "svg"):
    fig.savefig(OUT / f"attribution_accuracy.{extension}", dpi=600, facecolor="white")
caption = """Figure 1. Attribution accuracy under tight KV-cache budgets using Qwen2.5-1.5B-Instruct and an 8,192-token passage. Each compressed method-budget cell contains 50 questions. The dashed line shows the same uncompressed reference (42/50, 84%) for both settings. SR-KV achieves the highest observed compressed accuracy at both budgets. The secondary paired SR-KV-minus-SnapKV difference is +10 percentage points at 10% (95% bootstrap CI: +2 to +20) and +8 points at 15% (CI: -2 to +20); the latter includes zero. These intervals describe paired differences, not uncertainty bars for the individual accuracies. The primary centroid-merge-versus-SnapKV hypothesis is not established by the secondary SR-KV result.

Source: results/phase8_gist_attr_qwen2.5-1.5b.jsonl; results/phase8_gist_attr_full_qwen2.5-1.5b.jsonl. Paired intervals: results/phase8_gist_attr_srkv_summary.md.

PNG: 600 dpi, suitable for insertion into Word. SVG: editable vector text and shapes. Figure number should follow the final manuscript's sequence.
"""
(OUT / "figure_caption.txt").write_text(caption, encoding="utf-8")
plt.close(fig)
for budget in (.1, .15):
    percent = round(budget * 100)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for i, (method, label, color, hatch) in enumerate(methods):
        values = cells[(method, budget)]
        score = 100 * sum(values) / len(values)
        bars = ax.bar(i, score, .58, color=color, edgecolor="#303030",
                      linewidth=.7, hatch=hatch, zorder=3)
        ax.bar_label(bars, labels=[f"{score:.0f}%"], padding=4, fontsize=10)
    ax.axhline(84, color="#333333", linestyle=(0, (5, 3)), linewidth=1.2)
    ax.text(.98, 86, "Full-cache reference: 84% (42/50)",
            transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=8.5)
    ax.set(xticks=range(3), xticklabels=[m[1] for m in methods],
           ylabel="Attribution accuracy (%)", ylim=(0, 100),
           yticks=np.arange(0, 101, 20), xlim=(-.6, 2.6))
    ax.set_title(f"Attribution accuracy at {percent}% cache budget", fontsize=11, pad=12)
    ax.grid(axis="y", color="#E2E2E2", linewidth=.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.5, .025, "Qwen2.5-1.5B-Instruct | 8,192-token passage | 50 questions per method",
             ha="center", fontsize=7)
    fig.subplots_adjust(left=.13, right=.97, bottom=.15, top=.88)
    for extension in ("png", "svg"):
        fig.savefig(OUT / f"attribution_accuracy_{percent}pct.{extension}",
                    dpi=600, facecolor="white")
    plt.close(fig)
print(f"Verified 300 compressed answers and {len(full)} full-cache answers.")
print(OUT)
