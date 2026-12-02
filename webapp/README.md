# SR-KV presentation + Cache Lens live demo

Two routes:

| Route | What it is |
|---|---|
| `/` | **Presentation deck** — 19 animated slides: the KV-cache problem, survey, SR-KV pipeline, method playground, all-methods comparison, unified-class architecture, RoPE-exact merging, α/β sweep, both experiments, memory/runtime, the three application pilots, findings. |
| `/demo` | **Cache Lens** — the live demo: the real `src/caches/*` classes on a real model, over WebSocket (see `../server/README.md`). |

## Run

```bash
npm install
npm run dev            # http://localhost:3000
```

For the live demo slide/route, also start the backend from the repo root: `make demo-backend`.
The "Live demo" slide polls `/health` and shows whether the backend and model are ready.

## Presenting

`→` / `Space` next · `←` back · `F` fullscreen · `M` contents menu · `Home` / `End`.
Each slide has a URL hash (e.g. `/#playground`), so a refresh stays on the same slide.

## Where the numbers come from

Every figure on the slides lives in `lib/results.ts`, with the source file
(`final_report/…` table or `results/…/pilot_analysis.json`) noted next to it.

The **method playground** and **all-methods** slides use `lib/simulator.ts`, a
small in-browser re-enactment of the compression algorithm on a 55-token toy
passage (scaled: sink=2, window=6, λ=0.08). It shows *how* each method decides
what to keep. It is not a result. Both slides say so on screen. Measured
behaviour comes from `/demo` and the experiment slides.
