"""Standalone paper figure for streaming sanity-stage answer accuracy."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/research_paper_figures"
OUT.mkdir(parents=True, exist_ok=True)
summary = json.loads((ROOT / "results/incident_stream_v1/sanity_analysis.json").read_text())["summary"]
keys = ["full", "streaming_llm", "snapkv_unified", "recency_hard_evict", "centroid_merge", "sr_kv"]
labels = ["Full\ncache", "StreamingLLM", "SnapKV\n(unified)", "Recency-only\neviction", "Centroid\nmerge", "SR-KV"]
colors = ["#334155", "#A8B3C2", "#4477AA", "#CC8844", "#8C78A8", "#228833"]
hatches = ["", "//", "", "\\\\", "xx", ".."]
values = [summary[k]["accuracy"] * 100 for k in keys]
assert all(summary[k]["n"] == 12 for k in keys)
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10,
                     "svg.fonttype": "none", "axes.linewidth": .7})
fig, ax = plt.subplots(figsize=(7, 4.1))
bars = ax.bar(np.arange(6), values, width=.62, color=colors,
              edgecolor="#303030", linewidth=.6, zorder=3)
for bar, hatch in zip(bars, hatches):
    bar.set_hatch(hatch)
ax.bar_label(bars, labels=[f"{v:.1f}%" for v in values], padding=5, fontsize=10)
ax.set(xticks=np.arange(6), xticklabels=labels, ylim=(0, 60),
       yticks=np.arange(0, 61, 10), ylabel="Answer accuracy (%)")
ax.set_title("Streaming sanity-stage answer accuracy", fontsize=12, pad=14)
ax.tick_params(axis="x", length=0, pad=9, labelsize=9)
ax.tick_params(axis="y", length=3, labelsize=9)
ax.grid(axis="y", color="#E2E5E9", linewidth=.6, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
fig.subplots_adjust(left=.105, right=.98, top=.87, bottom=.19)
for ext in ("png", "svg"):
    fig.savefig(OUT / f"streaming_answer_accuracy.{ext}", dpi=600, facecolor="white")
caption = (
    "Figure X. Answer accuracy in the streaming service-log sanity stage. "
    "Each method was evaluated on four streams with three checkpoints per stream "
    "(12 answers per method). Compressed methods used a fixed capacity of 512 KV entries. "
    "SR-KV and recency-only eviction each achieved 5/12 correct answers (41.7%), "
    "compared with 6/12 (50.0%) for the full cache. The full-cache reference failed "
    "the predefined solvability requirement of at least 10/12 correct answers; "
    "the main pilot therefore did not proceed. These results are diagnostic and "
    "do not establish a validated application ranking.\n"
)
(OUT / "streaming_answer_accuracy_caption.txt").write_text(caption, encoding="utf-8")
print("Created standalone accuracy PNG, SVG, and caption from saved results.")
