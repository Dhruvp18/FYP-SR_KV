"""Render the streaming diagnostic table from the saved analysis."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/research_paper_figures"
OUT.mkdir(parents=True, exist_ok=True)
data = json.loads((ROOT / "results/incident_stream_v1/sanity_analysis.json").read_text())
methods = [("full", "Full cache"), ("streaming_llm", "StreamingLLM"),
           ("snapkv_unified", "SnapKV (unified)"),
           ("recency_hard_evict", "Recency-only eviction"),
           ("centroid_merge", "Centroid merging without recency"), ("sr_kv", "SR-KV")]
rows = []
for key, label in methods:
    row = data["summary"][key]
    assert row["n"] == 12
    rows.append([label, f'{round(row["accuracy"] * row["n"])}/{row["n"]}',
                 f'{100 * row["accuracy"]:.1f}%', f'{row["max_retained_kv_mib"]:.2f} MiB'])
plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
fig, ax = plt.subplots(figsize=(10, 3.65))
fig.patch.set_facecolor("white")
ax.axis("off")
fig.text(.04, .94, "Table 2. Streaming sanity-stage accuracy and maximum retained KV memory",
         fontsize=12, weight="bold", va="top")
table = ax.table(cellText=rows,
                 colLabels=["Method", "Correct answers", "Accuracy", "Retained KV memory"],
                 colWidths=[.44, .18, .14, .24], cellLoc="center",
                 bbox=[0, .12, 1, .83])
table.auto_set_font_size(False)
table.set_fontsize(10)
for (r, c), cell in table.get_celld().items():
    cell.set_edgecolor("#D1D5DB")
    cell.set_linewidth(.65)
    cell.PAD = .04
    if r == 0:
        cell.set_facecolor("#20364D")
        cell.set_text_props(color="white", weight="bold")
    else:
        cell.set_facecolor("#F3F5F7" if r % 2 == 0 else "white")
    if c == 0:
        cell.set_text_props(ha="left")
fig.text(.04, .12, "Note: Four streams, three checkpoints per stream; 12 answers per method (72 records overall).",
         fontsize=8.5, va="top", color="#333333")
fig.text(.04, .075, "Full cache failed the required 10/12 gate; the main pilot did not proceed. Results are diagnostic.",
         fontsize=8.5, va="top", color="#333333")
fig.text(.04, .03, "Memory measures retained KV tensors only, excluding model weights and temporary allocations.",
         fontsize=8.5, va="top", color="#333333")
fig.subplots_adjust(left=.04, right=.96, bottom=.12, top=.89)
for ext in ("png", "svg"):
    fig.savefig(OUT / f"table_2_streaming_diagnostics.{ext}", dpi=600, facecolor="white")
print("Created Table 2 PNG and SVG from six verified method summaries.")
