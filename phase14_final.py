"""
Phase 14 -- Ablations and the final test (DATA 442 final project, build step 6)
==============================================================================

Trains the three variants (full, no_maps, no_workload) with 5 seeds each, with the settings
Thomas chose on 2025 (phase13, 2026-11-26): residual over log5, k = 25, dropout 0.5, input noise
0.3 SD, AdamW weight decay 1e-3, lr 1e-4, a FIXED 6 epochs (no early stopping on the test year).
Predicts the test season; the full model also gets MC-dropout predictions (T = 50 passes with
dropout on) for its uncertainty ranges.

Two uses of the SAME code path:
  * validation ablations:  --train 2021 2022 2023 2024 --test 2025
  * the single 2026 test:  --train 2021 2022 2023 2024 2025 --test 2026 --confirm-2026
    (analysis_plan.md: 2026 is evaluated ONCE; the script refuses to overwrite 2026 outputs)

Outputs: outputs/phase14/test<year>/pred_<variant>_seed<s>.npy, mc_full_seed<s>.npz
         (mean, sd, p05, p95 per PA), summary.csv, run_info.json; weights in models/.
Statistical tests (bootstrap CIs, subgroups, calibration) are in phase15_evaluate.py.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import ROOT, out_dir
from matchup_model import VARIANTS, assemble, build_model, device, load_season, predict, standardize, \
    to_device, train

SETTINGS = {"k": 25, "dropout": 0.5, "noise": 0.3, "weight_decay": 1e-3, "lr": 1e-4, "epochs": 6,
            "batch_size": 1024, "residual": True, "mc_samples": 50}

parser = argparse.ArgumentParser()
parser.add_argument("--train", type=int, nargs="+", required=True)
parser.add_argument("--test", type=int, required=True)
parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
parser.add_argument("--variants", nargs="+", default=["full", "no_maps", "no_workload"], choices=VARIANTS)
parser.add_argument("--confirm-2026", action="store_true")
args = parser.parse_args()

OUT = out_dir(f"phase14/test{args.test}")
WEIGHTS = ROOT / "models" / f"final_test{args.test}"
WEIGHTS.mkdir(parents=True, exist_ok=True)
if args.test == 2026:
    if not args.confirm_2026:
        raise SystemExit("2026 is the one-time test set: rerun with --confirm-2026 to proceed.")
    if any(OUT.glob("pred_*.npy")):
        raise SystemExit("2026 predictions already exist; the test is run once (analysis_plan.md).")
assert args.test not in args.train
print("device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", flush=True)

seasons_train = [load_season(y, SETTINGS["k"]) for y in args.train]
season_test = load_season(args.test, SETTINGS["k"])
summary = []
for variant in args.variants:
    train_np = assemble(seasons_train, variant, SETTINGS["residual"])
    test_np = assemble([season_test], variant, SETTINGS["residual"])
    standardize(train_np, test_np)
    train_d, test_d = to_device(train_np), to_device(test_np)
    y = test_np["target"].astype(np.float64)
    log5_mse = float(((test_np["log5"] - y) ** 2).mean())
    for seed in args.seeds:
        start = time.time()
        print(f"\n=== {variant} | seed {seed} | train {args.train} -> test {args.test} ===", flush=True)
        torch.manual_seed(seed)
        model = build_model(train_np, SETTINGS["dropout"], SETTINGS["residual"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS["lr"],
                                      weight_decay=SETTINGS["weight_decay"])
        # No validation data: train exactly the chosen number of epochs
        model, log, _ = train(model, nn.MSELoss(), optimizer, train_d, None,
                              batch_size=SETTINGS["batch_size"], num_epochs=SETTINGS["epochs"],
                              seed=seed, noise=SETTINGS["noise"], keep_best=False)
        torch.save(model.state_dict(), WEIGHTS / f"{variant}_seed{seed}.pt")
        pred = predict(model, test_d).cpu().numpy().astype(np.float64)
        np.save(OUT / f"pred_{variant}_seed{seed}.npy", pred.astype(np.float32))
        mse = float(((pred - y) ** 2).mean())
        row = {"variant": variant, "seed": seed, "test_mse": mse, "log5_mse": log5_mse,
               "gain_vs_log5_pct": (log5_mse - mse) / log5_mse * 100,
               "final_train_loss": log["train_loss"][-1]}

        if variant == "full":
            # MC dropout: T stochastic passes with dropout on (uncertainty in the EXPECTED xwOBA)
            draws = torch.stack([predict(model, test_d, mc_dropout=True)
                                 for _ in range(SETTINGS["mc_samples"])]).cpu().numpy()
            np.savez(OUT / f"mc_full_seed{seed}.npz", mean=draws.mean(0).astype(np.float32),
                     sd=draws.std(0).astype(np.float32),
                     p05=np.percentile(draws, 5, axis=0).astype(np.float32),
                     p95=np.percentile(draws, 95, axis=0).astype(np.float32))
            row["mc_mean_sd"] = float(draws.std(0).mean())
        summary.append(row)
        print(json.dumps(row), f"({time.time() - start:.0f}s)", flush=True)
    del train_d, test_d
    torch.cuda.empty_cache()

summary = pd.DataFrame(summary)
# A partial run (e.g. --variants interaction) must not overwrite the summary of the full run
name = "summary.csv" if set(args.variants) == {"full", "no_maps", "no_workload"} else \
    f"summary_{'_'.join(args.variants)}.csv"
summary.to_csv(OUT / name, index=False)
(OUT / ("run_info.json" if name == "summary.csv" else f"run_info_{'_'.join(args.variants)}.json")).write_text(json.dumps({"settings": SETTINGS, "train": args.train,
                                               "test": args.test, "seeds": args.seeds,
                                               "run_at": time.strftime("%Y-%m-%d %H:%M:%S")},
                                              indent=2), encoding="utf-8")
print("\n", summary.groupby("variant")[["test_mse", "gain_vs_log5_pct"]].agg(["mean", "std"]).round(5))
