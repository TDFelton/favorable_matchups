"""
Option A tuning -> selection -> 2025 confirmation -> retrain 2021-25 -> EXPLORATORY 2026 test
=============================================================================================
Thomas, 2026-11-27: tune BOTH attn_no_neighbours and attn_full on 2025, accept the best, then
retrain on 2021-25 and test on 2026. Runs unattended; every step is logged and skipped if its
output already exists (so the pipeline can be restarted after a crash).

Grid (one change at a time from the base; seeds 1-2 each, paired with the base's seeds 1-2):
  base    lr 3e-4, aux 1.0, 1 layer, 6 epochs   (already run: tag "final")
  lr1e4   lr 1e-4, 8 epochs (slower rate gets more epochs)
  aux03   aux weight 0.3
  aux3    aux weight 3.0
  L2      2 attention layers
SELECTION RULE (fixed before any tuning result): lowest mean 2025 MSE over seeds 1-2 at the final
epoch (fixed epochs, no best-epoch picking). Then seeds 3-5 for the winner, 2025 evaluation,
5 seeds trained on 2021-25 with the winner's settings, 2026 evaluation (exploratory).

Status: logs/pipeline_status.txt; selection: outputs/phase19/selection.json
"""

import json
import subprocess
import sys
import time

import pandas as pd

from common import ROOT

PY = sys.executable
TUNE = ROOT / "outputs" / "phase19" / "tune"
TEST = ROOT / "outputs" / "phase19" / "test2026"
LOGS = ROOT / "logs"
STATUS = LOGS / "pipeline_status.txt"
VARIANTS = ["attn_no_neighbours", "attn_full"]
GRID = {"base": [], "lr1e4": ["--lr", "1e-4", "--epochs", "8"], "aux03": ["--aux", "0.3"],
        "aux3": ["--aux", "3.0"], "L2": ["--layers", "2"]}


def status(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(STATUS, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def tag_of(cfg):
    return "final" if cfg == "base" else f"tune_{cfg}"


def run(args, log_name, expect):
    if expect.exists():
        status(f"skip (exists): {expect.name}")
        return
    status(f"start: {' '.join(args)}")
    with open(LOGS / log_name, "w", encoding="utf-8") as f:
        r = subprocess.run([PY] + args, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0 or not expect.exists():
        status(f"FAILED ({r.returncode}): {log_name}")
        raise SystemExit(1)
    status(f"done: {expect.name}")


def train_2025(v, cfg, seed):
    tag = tag_of(cfg)
    run(["phase19c_attention_tune.py", "--variant", v, "--seed", str(seed), "--tag", tag] + GRID[cfg],
        f"phase19c_{v}_{tag}_seed{seed}.log", TUNE / f"{v}_{tag}_seed{seed}.npy")


# 1. Tuning grid on 2025
for v in VARIANTS:
    for cfg in GRID:
        for seed in (1, 2):
            train_2025(v, cfg, seed)

# 2. Selection
runs = pd.read_csv(TUNE / "runs.csv")
runs = runs[runs.seed.isin([1, 2]) & (runs.max_batches.isna())]
table = []
for v in VARIANTS:
    for cfg in GRID:
        r = runs[(runs.variant == v) & (runs.tag == tag_of(cfg))].drop_duplicates("seed", keep="last")
        assert len(r) == 2, (v, cfg, len(r))
        table.append({"variant": v, "config": cfg, "mean_val_mse": r.val_mse.mean(),
                      "mean_gain_vs_log5_pct": r.gain_vs_log5_pct.mean(), "seed_values": r.val_mse.round(6).tolist()})
table = pd.DataFrame(table).sort_values("mean_val_mse").reset_index(drop=True)
best = table.iloc[0]
V, CFG = best.variant, best.config
sel = {"rule": "lowest mean 2025 MSE over seeds 1-2, final epoch", "variant": V, "config": CFG,
       "args": GRID[CFG], "tag_2025": tag_of(CFG), "table": table.round(6).to_dict("records")}
(ROOT / "outputs" / "phase19" / "selection.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
status(f"SELECTED {V} / {CFG}\n{table.round(6).to_string()}")

# 3. Seeds 3-5 for the winner, then the 2025 evaluation
for seed in (3, 4, 5):
    train_2025(V, CFG, seed)
run(["phase19e_eval.py", "--year", "2025", "--variant", V, "--tag", tag_of(CFG)],
    f"phase19e_{V}_2025.log", ROOT / "outputs" / "phase19" / f"eval_{V}_{tag_of(CFG)}_2025" / "results.json")

# 4. Retrain on 2021-25 (5 seeds), predict 2026 (EXPLORATORY), evaluate
for seed in (1, 2, 3, 4, 5):
    run(["phase19c_attention_tune.py", "--variant", V, "--seed", str(seed), "--tag", "test2026",
         "--train", "2021", "2022", "2023", "2024", "2025", "--val", "2026", "--exploratory-2026"] + GRID[CFG],
        f"phase19c_{V}_test2026_seed{seed}.log", TEST / f"{V}_test2026_seed{seed}.npy")
run(["phase19e_eval.py", "--year", "2026", "--variant", V, "--tag", "test2026"],
    f"phase19e_{V}_2026.log", ROOT / "outputs" / "phase19" / f"eval_{V}_test2026_2026" / "results.json")
status("PIPELINE DONE")
