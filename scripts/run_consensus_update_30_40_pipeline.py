"""Run the preregistered consensus-update 30%/40% cache benchmark."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/consensus_update_30_40_v1"
DATASET = "eval.consensus_update"
BUDGETS = (0.3, 0.4)
SEEDS = {"sanity": 261017, "pilot": 261018}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["MPLBACKEND"] = "Agg"
    budget_args = [str(b) for b in BUDGETS]
    common = ["--output-dir", str(OUT), "--budgets", *budget_args,
              "--sanity-seed", str(SEEDS["sanity"]),
              "--pilot-seed", str(SEEDS["pilot"])]
    stages = (
        ("sanity", ["scripts/run_consensus_update.py", "--stage", "sanity", *common]),
        ("pilot", ["scripts/run_consensus_update.py", "--stage", "pilot", *common]),
        ("analysis", ["scripts/analyse_consensus_update.py",
                       str(OUT / "pilot.jsonl"), "--budgets", *budget_args]),
    )
    for stage, args in stages:
        (OUT / "pipeline_status.json").write_text(json.dumps(
            {"stage": stage, "state": "running", "budgets": BUDGETS,
             "dataset": DATASET, "seeds": SEEDS}, indent=2))
        stage_env = {**env, "CUDA_VISIBLE_DEVICES": "0"}
        with (OUT / f"{stage}.log").open("w", encoding="utf-8") as log:
            result = subprocess.run([sys.executable, "-u", *args], cwd=ROOT,
                                    env=stage_env, stdout=log,
                                    stderr=subprocess.STDOUT)
        if result.returncode:
            (OUT / "pipeline_status.json").write_text(json.dumps(
                {"stage": stage, "state": "stopped", "returncode": result.returncode,
                 "budgets": BUDGETS, "dataset": DATASET, "seeds": SEEDS}, indent=2))
            return result.returncode
    (OUT / "pipeline_status.json").write_text(json.dumps(
        {"stage": "analysis", "state": "complete", "budgets": BUDGETS,
         "dataset": DATASET, "seeds": SEEDS}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
