"""
Phase 19c -- Train / tune the pitch-history attention model on 2021-24, validate on 2025
=======================================================================================

One run = one variant x one setting. Tuning is on 2025 only (2026 is spent). Writes the 2025
predictions so phase18-style comparisons (paired game-cluster bootstrap) can be run on them.

  smoke test:  python phase19c_attention_tune.py --variant attn_full --epochs 1 --max-batches 200
  a real run:  python phase19c_attention_tune.py --variant attn_full --epochs 6 --tag base
  arsenal GNN: python phase19c_attention_tune.py --variant attn_gnn --layers 2 --tag gnn_L2 --seed 1
               (same data / settings as attn_full tune_L2, which stays the comparison)

Outputs: outputs/phase19/tune/<variant>_<tag>_seed<s>.npy (2025 predictions), runs.csv (appended)
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from attention_model import VARIANTS, AttnData, PitchHistoryAttention, device, predict, train
from common import ROOT, out_dir

p = argparse.ArgumentParser()
p.add_argument("--variant", choices=VARIANTS, required=True)
p.add_argument("--epochs", type=int, default=6)
p.add_argument("--max-batches", type=int, default=None)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--aux", type=float, default=1.0)
p.add_argument("--layers", type=int, default=1)
p.add_argument("--dropout", type=float, default=0.5)
p.add_argument("--noise", type=float, default=0.0)
p.add_argument("--weight-decay", type=float, default=1e-3)
p.add_argument("--batch-size", type=int, default=256)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--tag", default="dev")
p.add_argument("--offset", choices=["log5", "batter"], default="log5",
               help="residual starting point; batter = batter's shrunk xwOBA only (no pitcher results)")
p.add_argument("--train", type=int, nargs="+", default=[2021, 2022, 2023, 2024])
# GNN tune (Thomas, 2026-12-05: "run the small GNN tune overnight"); defaults = the original attn_gnn
p.add_argument("--gnn-layers", type=int, default=2)
p.add_argument("--gnn-no-edges", action="store_true")
p.add_argument("--gnn-lr-mult", type=float, default=1.0)
p.add_argument("--skip-epoch-eval", action="store_true", help="no per-epoch validation score (time only; "
               "training is identical)")
p.add_argument("--val", type=int, default=2025)
p.add_argument("--exploratory-2026", action="store_true",
               help="required for --val 2026: the 2026 result is EXPLORATORY (HANDOFF.md section 1)")
args = p.parse_args()

TRAIN, VAL = args.train, args.val
assert VAL not in TRAIN
if VAL == 2026:
    if not args.exploratory_2026:
        raise SystemExit("2026 was the one-time test of the CNN; rerun with --exploratory-2026.")
    OUT = out_dir("phase19/test2026")
else:
    OUT = out_dir("phase19/tune")
EPOCH_EVAL = VAL != 2026          # never look at 2026 during training (no per-epoch scores)
print("device:", torch.cuda.get_device_name(0), flush=True)
t0 = time.time()
data = AttnData(TRAIN, [VAL], offset=args.offset)
print(f"data on GPU in {time.time() - t0:.0f}s, {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

torch.manual_seed(args.seed)
model = PitchHistoryAttention(num_layers=args.layers, dropout=args.dropout, gnn=args.variant == "attn_gnn",
                              gnn_layers=args.gnn_layers, gnn_edges=not args.gnn_no_edges)
t1 = time.time()
model, log, _ = train(model, data, args.variant, val_year=VAL if EPOCH_EVAL and not args.skip_epoch_eval else None,
                      num_epochs=args.epochs, gnn_lr_mult=args.gnn_lr_mult,
                      batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
                      aux_weight=args.aux, noise=args.noise, seed=args.seed, max_batches=args.max_batches,
                      ckpt_path=None if args.max_batches else OUT / f"ckpt_{args.variant}_{args.tag}_seed{args.seed}.pt")
train_s = time.time() - t1
pred = predict(model, data, VAL, args.variant).cpu().numpy()
y = data.seasons[VAL]["target"].cpu().numpy()
offset = data.seasons[VAL]["log5"].cpu().numpy()           # the model's starting point
log5 = pd.read_parquet(ROOT / "data" / "model" / f"pa_baselines_{VAL}.parquet")["log5"].to_numpy(np.float32)
mse, l5 = float(((pred - y) ** 2).mean()), float(((log5 - y) ** 2).mean())
row = {**vars(args), "val_mse": mse, "log5_mse": l5, "gain_vs_log5_pct": (l5 - mse) / l5 * 100,
       "sd_correction": float((pred - log5).std()), "train_seconds": round(train_s),
       "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "log": json.dumps(log)}
print(json.dumps({k: v for k, v in row.items() if k != "log"}), flush=True)
if args.max_batches is None:                   # smoke tests (max_batches set) save nothing
    np.save(OUT / f"{args.variant}_{args.tag}_seed{args.seed}.npy", pred.astype(np.float32))
    torch.save(model.state_dict(), OUT / f"{args.variant}_{args.tag}_seed{args.seed}.pt")
runs = OUT / "runs.csv"
row["train"] = " ".join(map(str, row["train"]))
new = pd.DataFrame([row])                      # new columns over time: rewrite, never misalign
(pd.concat([pd.read_csv(runs), new], ignore_index=True) if runs.exists() else new).to_csv(runs, index=False)
