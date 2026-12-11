"""
Phase 13 -- Matchup CNN: tuning on 2025 (DATA 442 final project, build step 5)
=============================================================================

Train 2021-2024, validate 2025, over a grid of settings; the model and data code are in
matchup_model.py (shared with phase14_final.py). Thomas picks the settings from the results.

Tuning history (all on 2025; 2026 untouched):
  1. plain CNN, k in {10, 25, 50} x dropout in {0.1, 0.2, 0.3}: beat the league mean but lost to
     log5 by 0.12-0.20%, and overfit after epoch 4-7 (tag "")
  2. RESIDUAL over log5 (adopted 2026-11-26): beat log5 by 0.10% (game-cluster CI excludes 0)
  3. regularization grid with residual, lr 1e-4, k = 25: dropout {0.3, 0.5} x input noise
     {0, 0.1, 0.3} x weight decay {1e-4, 1e-3} (tag "_reg"). Gains 0.09-0.10% everywhere;
     dropout 0.5 + noise 0.3 removed the overfitting. Chosen by Thomas 2026-11-26:
     k = 25, dropout 0.5, noise 0.3, weight decay 1e-3, lr 1e-4, 6 epochs for final runs.

Run with the `nn` env, e.g.
  python phase13_matchup_cnn.py --residual --lr 1e-4 --k 25 --dropout 0.3 0.5 \
         --noise 0 0.1 0.3 --weight-decay 1e-4 1e-3 --epochs 20 --tag _reg
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import out_dir
from matchup_model import VARIANTS, assemble, build_model, device, load_season, predict, standardize, \
    to_device, train

OUT = out_dir("phase13")

parser = argparse.ArgumentParser()
parser.add_argument("--variant", choices=VARIANTS, default="full")
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--quick", action="store_true", help="smoke test: 2 epochs, 50k PAs, one config")
parser.add_argument("--residual", action="store_true", help="output = log5 + network correction")
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--weight-decay", type=float, nargs="*", default=[0.0], help="AdamW weight decay grid")
parser.add_argument("--noise", type=float, nargs="*", default=[0.0], help="training input-noise SD grid")
parser.add_argument("--k", type=int, nargs="*", default=[10, 25, 50])
parser.add_argument("--dropout", type=float, nargs="*", default=[0.1, 0.2, 0.3])
parser.add_argument("--tag", default="")
args = parser.parse_args()
print("device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", flush=True)

configs = [(k, p, s, w) for k in args.k for p in args.dropout for s in args.noise
           for w in args.weight_decay]
if args.quick:
    configs, args.epochs = [(25, 0.2, 0.0, 0.0)], 2
results = []
for k in sorted({c[0] for c in configs}):
    train_np = assemble([load_season(y, k) for y in range(2021, 2025)], args.variant, args.residual)
    val_np = assemble([load_season(2025, k)], args.variant, args.residual)
    if args.quick:
        keep = np.random.default_rng(0).choice(len(train_np["target"]), 50_000, replace=False)
        train_np = {key: v[keep] for key, v in train_np.items()}
    standardize(train_np, val_np)
    train_d, val_d = to_device(train_np), to_device(val_np)
    y_val = val_np["target"].astype(np.float64)
    baseline = {name: float(((val_np[name] - y_val) ** 2).mean())
                for name in ["league_mean", "hand_mean", "log5"]}
    for kk, p, noise, wd in [c for c in configs if c[0] == k]:
        print(f"\n=== {args.variant} | k={kk} | dropout={p} | noise={noise} | wd={wd} ===", flush=True)
        torch.manual_seed(442)
        model = build_model(train_np, p, args.residual)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=wd)
        model, log, best_epoch = train(model, nn.MSELoss(), optimizer, train_d, val_d,
                                       num_epochs=args.epochs, noise=noise)
        pred = predict(model, val_d).cpu().numpy().astype(np.float64)
        mse = float(((pred - y_val) ** 2).mean())
        results.append({"variant": args.variant, "residual": args.residual, "lr": args.lr,
                        "weight_decay": wd, "noise": noise, "k": kk, "dropout": p,
                        "best_epoch": best_epoch, "val_mse": mse,
                        "gain_vs_league_pct": (baseline["league_mean"] - mse) / baseline["league_mean"] * 100,
                        "gain_vs_log5_pct": (baseline["log5"] - mse) / baseline["log5"] * 100,
                        **{f"baseline_{n}": v for n, v in baseline.items()}})
        tag = f"{args.variant}{args.tag}_k{kk}_p{p}_n{noise}_wd{wd}" + ("_quick" if args.quick else "")
        np.save(OUT / f"val_pred_{tag}.npy", pred.astype(np.float32))
        pd.DataFrame(log).to_csv(OUT / f"train_log_{tag}.csv", index_label="epoch")
        print(json.dumps(results[-1], indent=1), flush=True)
    del train_d, val_d
    torch.cuda.empty_cache()

name = f"tuning_{args.variant}{args.tag}" + ("_quick" if args.quick else "")
pd.DataFrame(results).to_csv(OUT / f"{name}.csv", index=False)
print("\n", pd.DataFrame(results)[["k", "dropout", "noise", "weight_decay", "best_epoch", "val_mse",
                                   "gain_vs_league_pct", "gain_vs_log5_pct"]].round(5).to_string(index=False))
