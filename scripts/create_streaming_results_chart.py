"""Create a presentation-quality streaming diagnostic chart from saved results."""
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
labels = ["Full cache", "StreamingLLM", "SnapKV\n(unified)", "Recency-only\neviction", "Centroid\nmerge", "SR-KV"]
colors = ["#334155", "#A8B3C2", "#4477AA", "#CC8844", "#8C78A8", "#228833"]
accuracy = [summary[k]["accuracy"] * 100 for k in keys]
memory = [summary[k]["max_retained_kv_mib"] for k in keys]
assert all(summary[k]["n"] == 12 for k in keys)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.3))
fig.patch.set_facecolor("white")
fig.suptitle("Streaming service-log diagnostics", x=.07, y=.965,
             ha="left", fontsize=19, weight="bold", color="#172B40")
fig.text(.07, .89, "Fixed 512-entry compressed caches | Four streams | Three checkpoints per stream",
         fontsize=10.5, color="#526171")
for ax, values, title, ylabel, ymax, ticks in [
    (axes[0], accuracy, "(a) Answer accuracy", "Accuracy (%)", 60, np.arange(0, 61, 10)),
    (axes[1], memory, "(b) Retained KV memory", "Maximum retained KV memory (MiB)", 200, np.arange(0, 201, 40)),
]:
    bars = ax.bar(np.arange(6), values, width=.65, color=colors, zorder=3)
    ax.bar_label(bars, labels=[f"{v:.1f}%" if ax is axes[0] else f"{v:.2f}" for v in values],
                 padding=6, fontsize=10, weight="bold", color="#25364A")
    ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=14, color="#25364A")
    ax.set(xticks=np.arange(6), xticklabels=labels, ylim=(0, ymax), yticks=ticks, ylabel=ylabel)
    ax.tick_params(axis="x", length=0, pad=10, labelsize=8.5)
    ax.tick_params(axis="y", length=0, labelsize=9, colors="#526171")
    ax.grid(axis="y", color="#E5EAF0", linewidth=.8, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#C9D2DD")
    ax.set_axisbelow(True)
axes[1].text(.98, .94, "91.6% less retained KV memory\nfor every compressed method",
             transform=axes[1].transAxes, ha="right", va="top", fontsize=9, color="#276546")
fig.text(.07, .105, "Diagnostic stage only: full cache scored 6/12, below the required 10/12 gate; the main pilot did not proceed.",
         fontsize=9, color="#36485B")
fig.text(.07, .06, "Accuracy: 12 answers per method. Memory: retained KV tensors only; excludes model weights and temporary allocations.",
         fontsize=8.5, color="#526171")
fig.subplots_adjust(left=.07, right=.98, top=.77, bottom=.25, wspace=.27)
for ext in ("png", "svg"):
    fig.savefig(OUT / f"streaming_results_bar_chart.{ext}", dpi=600, facecolor="white")
print("Saved streaming_results_bar_chart.png and .svg; verified six methods against saved diagnostic results.")
