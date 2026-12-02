# Section 5 package

Section_5_Results_and_Discussion.md contains the paste-ready replacement section.

Use Figure_3_attribution_accuracy.png for the combined Experiment 1 figure. If you prefer separate panels, use Figure_3a_attribution_10pct.png and Figure_3b_attribution_15pct.png as Figure 3(a) and 3(b), with the shared Figure 3 caption. Do not insert both alternatives.

Figure_4_streaming_accuracy.png reuses the approved accuracy-only chart. Figure_5_timing.png is newly generated from saved diagnostic times. All PNGs are 600 dpi; SVG alternatives are included.

Keep Tables 1-3 and Figures 1-2 in their existing related-work/methodology sections. Their content is outside this Section 5 revision. Table 5 is split into parts (a) and (b) to add the scenario breakdown while preserving Table 6 for memory/time.

In the manuscript, keep tables editable, place table captions above tables and figure captions below figures, and set captions to 8-point Times New Roman. Markdown does not enforce Word font sizes. The draft includes both requested tables and charts; avoid repeating their individual values again in the results prose.

Sources checked: output/SR_KV_Final_Report.docx (extracted report text), results/phase8_gist_attr_srkv_summary.md, results/incident_stream_v1/sanity_analysis.json, PREREGISTRATION.md, eval/gist_mcq.py, results/phase4_rope_* and results/phase8_perplexity_qwen2.5-1.5b.json.

Corrections retained: full cache is uncompressed rather than unlimited; SR-KV ties recency-only in Experiment 2; timings support approximately 2x versus SnapKV rather than a general 2-4x statement; RoPE and perplexity runs exist. Mechanistic explanations are explicitly hypotheses.
