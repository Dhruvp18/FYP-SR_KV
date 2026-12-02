"""Run the frozen daily work/study notes assistant pilot on a Kaggle GPU."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/daily_notes_assistant_v1"
DATASET = "eval.daily_notes"
BUDGETS = (0.3, 0.4)
SEEDS = {"sanity": 261013, "pilot": 261014}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TOKENIZERS_PARALLELISM": "false", "MPLBACKEND": "Agg"}
    stages = (
        ("sanity", ["scripts/run_conversation_pilot.py", "--stage", "sanity",
                    "--dataset-module", DATASET, "--sanity-seed", str(SEEDS["sanity"]),
                    "--pilot-seed", str(SEEDS["pilot"]), "--output-dir", str(OUT),
                    "--budgets", *map(str, BUDGETS)]),
        ("pilot", ["scripts/run_conversation_pilot.py", "--stage", "pilot",
                   "--dataset-module", DATASET, "--sanity-seed", str(SEEDS["sanity"]),
                   "--pilot-seed", str(SEEDS["pilot"]), "--output-dir", str(OUT),
                   "--budgets", *map(str, BUDGETS)]),
        ("analysis", ["scripts/analyse_daily_notes.py", str(OUT / "pilot.jsonl"),
                       "--budgets", *map(str, BUDGETS)]),
    )
    for stage, args in stages:
        status = {"stage": stage, "state": "running", "budgets": BUDGETS,
                  "dataset": DATASET, "seeds": SEEDS}
        (OUT / "pipeline_status.json").write_text(json.dumps(status, indent=2))
        with (OUT / f"{stage}.log").open("w", encoding="utf-8") as log:
            result = subprocess.run([sys.executable, "-u", *args], cwd=ROOT,
                                    env={**env, "CUDA_VISIBLE_DEVICES": "0"},
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            status.update(state="stopped", returncode=result.returncode)
            (OUT / "pipeline_status.json").write_text(json.dumps(status, indent=2))
            return result.returncode
    (OUT / "pipeline_status.json").write_text(json.dumps(
        {"stage": "pilot", "state": "complete", "budgets": BUDGETS,
         "dataset": DATASET, "seeds": SEEDS}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
