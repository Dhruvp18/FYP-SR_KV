"""Package existing paper figures and create a timing chart from saved data."""
from pathlib import Path
import json
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'output/research_paper_figures'
OUT = ROOT / 'output/section5_results'
OUT.mkdir(parents=True, exist_ok=True)
for source, target in [('attribution_accuracy', 'Figure_3_attribution_accuracy'),
                       ('attribution_accuracy_10pct', 'Figure_3a_attribution_10pct'),
                       ('attribution_accuracy_15pct', 'Figure_3b_attribution_15pct'),
                       ('streaming_answer_accuracy', 'Figure_4_streaming_accuracy')]:
    for ext in ('png', 'svg'):
        shutil.copy2(SOURCE / f'{source}.{ext}', OUT / f'{target}.{ext}')
summary = json.loads((ROOT / 'results/incident_stream_v1/sanity_analysis.json').read_text())['summary']
keys = ['full', 'streaming_llm', 'snapkv_unified', 'recency_hard_evict', 'centroid_merge', 'sr_kv']
labels = ['Full\ncache', 'StreamingLLM', 'SnapKV\n(unified)', 'Recency-only\neviction', 'Centroid\nmerge', 'SR-KV']
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 10, 'svg.fonttype': 'none'})
fig, ax = plt.subplots(figsize=(7.6, 4.3))
x = np.arange(len(keys))
for offset, field, label, color, hatch in [(-.18, 'mean_ingest_seconds', 'Ingestion', '#4477AA', ''),
                                         (.18, 'mean_probe_seconds', 'Question answering', '#CC8844', '//')]:
    values = [summary[k][field] for k in keys]
    bars = ax.bar(x + offset, values, .36, label=label, color=color,
                  edgecolor='#303030', linewidth=.5, hatch=hatch, zorder=3)
    ax.bar_label(bars, labels=[f'{v:.2f}' for v in values], padding=3, fontsize=8)
ax.set(xticks=x, xticklabels=labels, ylabel='Mean recorded time (seconds)',
       ylim=(0, 2.05), yticks=np.arange(0, 2.01, .5))
ax.set_title('Streaming diagnostic: ingestion and question-answering time', fontsize=11, pad=13)
ax.legend(frameon=False, loc='upper left', fontsize=9)
ax.grid(axis='y', color='#E2E5E9', linewidth=.6, zorder=0)
ax.spines[['top', 'right']].set_visible(False)
ax.tick_params(axis='x', length=0, pad=8, labelsize=8.5)
fig.subplots_adjust(left=.11, right=.98, bottom=.19, top=.86)
for ext in ('png', 'svg'):
    fig.savefig(OUT / f'Figure_5_timing.{ext}', dpi=600, facecolor='white')
print('Reused Figures 3 and 4; created Figure 5 with seconds on the vertical axis.')
for key in keys:
    r = summary[key]
    print(key, r['max_retained_kv_mib'], round(r['mean_ingest_seconds'], 3), round(r['mean_probe_seconds'], 3), r['per_scenario'])
