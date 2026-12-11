"""
Matchup CNN: shared data loading, model and training code (DATA 442 final project)
=================================================================================

Used by phase13_matchup_cnn.py (tuning on 2025) and phase14_final.py (ablations and the single
2026 test), so both run exactly the same code. Design: matchup_cnn_design.md (approved 2026-11-26).

The network predicts a PA's expected wOBA (`target`). In RESIDUAL mode (adopted 2026-11-26 from
the 2025 tuning results) its output is a correction added to the log5 baseline, and its last
layer starts at zero, so it starts exactly at log5.

Inputs:
  * a 32 x 5 x 5 grid: the batter's shrunk maps (8 pitch groups x swing / whiff / damage = 24
    channels) stacked with the pitcher's location grid vs this batter's hand (8 channels), so the
    convolutions see batter tendencies and pitcher locations in the same cell ("early fusion")
  * waste cells (batter 96 + pitcher 32), arsenal (usage 8 + shape 72 + arm angle 1),
    hands (3) and workload (12) through small dense branches
  * dense head with dropout (also used for MC dropout)
Variants: full; no_maps (no batter grid / waste, batter's shrunk overall xwOBA instead);
no_workload (no workload inputs).

Code adapted from the DATA 442 class notebooks:
  * 08.0_pytorch_nn_template.ipynb, code cell 4: the train() loop (send to device, predict, loss,
    backpropagate, step, zero_grad, log train / val loss per epoch); code cell 8 (NoisyLinear):
    Gaussian input noise during training against overfitting on sparse data
  * 11.1_CNN_regression.ipynb, code cells 7 and 9: Conv2d with padding='same' for a regression
    output, and gradient-norm clipping at 1.0 in the training loop
"""

import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import ROOT, zone_grid_index

MODEL_DIR = ROOT / "data" / "model"
GRID_ZONE, WASTE_ZONE = zone_grid_index()
WORKLOAD = ([f"pitches_{n}d" for n in [1, 2, 3, 5, 7]] + [f"outings_{n}d" for n in [1, 2, 3, 5, 7]]
            + ["days_since_last_capped", "first_outing_of_season"])
VARIANTS = ["full", "no_maps", "no_workload", "interaction"]

# Check available hardware (class notebooks)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def load_season(season: int, k: int) -> dict:
    """All model inputs for one season, as numpy arrays aligned with pa_features rows."""
    pa = pd.read_parquet(MODEL_DIR / f"pa_features_{season}.parquet",
                         columns=["stand", "p_throws", "arm_angle_feat", "target"] + WORKLOAD)
    base = pd.read_parquet(MODEL_DIR / f"pa_baselines_{season}.parquet")
    maps = np.load(MODEL_DIR / f"batter_maps_k{k}_{season}.npy")                 # (n, 8, 29, 3)
    pitcher = np.load(MODEL_DIR / f"pitcher_inputs_{season}.npz")
    n = len(pa)

    # Batter grid: (n, 8, 5, 5, 3) -> channels = 8 groups x 3 rates = 24
    batter_grid = maps[:, :, GRID_ZONE, :].transpose(0, 1, 4, 2, 3).reshape(n, 24, 5, 5)
    batter_waste = maps[:, :, WASTE_ZONE, :].reshape(n, -1)                         # 96
    hands = np.column_stack([pa["p_throws"].eq("R"), pa["stand"].eq("R"),
                             pa["p_throws"].eq(pa["stand"])]).astype(np.float32)
    return {
        "batter_grid": batter_grid,
        "batter_waste": batter_waste,
        "pitcher_grid": pitcher["grid"],                                          # (n, 8, 5, 5)
        "pitcher_waste": pitcher["waste"].reshape(n, -1),                         # 32
        "arsenal": np.column_stack([pitcher["usage"], pitcher["shape"].reshape(n, -1),
                                    pa["arm_angle_feat"].values]).astype(np.float32),   # 81
        "hands": hands,
        "workload": pa[WORKLOAD].astype(np.float32).values,                       # 12
        "batter_rating": base[["batter_xwoba"]].values.astype(np.float32),        # no_maps only
        "target": pa["target"].values.astype(np.float32),
        "league_mean": base["league_mean"].values, "log5": base["log5"].values,
        "hand_mean": base["hand_mean"].values,
    }


def assemble(seasons: list[dict], variant: str, residual: bool) -> dict:
    """Concatenate seasons and build the four model inputs for a variant."""
    cat = {key: np.concatenate([s[key] for s in seasons]) for key in seasons[0]}
    if variant == "no_maps":
        grid = cat["pitcher_grid"]
        waste = np.concatenate([cat["pitcher_waste"], cat["batter_rating"]], axis=1)
    elif variant == "interaction":
        # Option B (2026-11-26): give the network the batter x pitcher product explicitly, on the
        # RAW (unstandardized) values: batter rate in a cell x the pitcher's share of that pitch
        # group in that cell. Summed over cells it is the batter's rate weighted by where this
        # pitcher actually throws each pitch group ("matchup summary", 8 groups x 3 rates).
        n = len(cat["target"])
        b_grid = cat["batter_grid"].astype(np.float32).reshape(n, 8, 3, 5, 5)
        p_grid = cat["pitcher_grid"].astype(np.float32)[:, :, None]                  # (n, 8, 1, 5, 5)
        prod_grid = (b_grid * p_grid).reshape(n, 24, 5, 5)
        b_waste = cat["batter_waste"].astype(np.float32).reshape(n, 8, 4, 3)
        p_waste = cat["pitcher_waste"].astype(np.float32).reshape(n, 8, 4, 1)
        prod_waste = b_waste * p_waste                                                # (n, 8, 4, 3)
        summary = (b_grid * p_grid).sum(axis=(3, 4)) + prod_waste.sum(axis=2)         # (n, 8, 3)
        grid = np.concatenate([cat["batter_grid"], cat["pitcher_grid"], prod_grid], axis=1)
        waste = np.concatenate([cat["batter_waste"], cat["pitcher_waste"], prod_waste.reshape(n, -1),
                                summary.reshape(n, -1)], axis=1)
    else:
        grid = np.concatenate([cat["batter_grid"], cat["pitcher_grid"]], axis=1)  # early fusion
        waste = np.concatenate([cat["batter_waste"], cat["pitcher_waste"]], axis=1)
    context = cat["hands"] if variant == "no_workload" else np.concatenate([cat["hands"],
                                                                            cat["workload"]], axis=1)
    return {"grid": grid.astype(np.float32), "waste": waste.astype(np.float32),
            "arsenal": cat["arsenal"], "context": context.astype(np.float32),
            "offset": (cat["log5"] if residual else np.zeros_like(cat["log5"])).astype(np.float32),
            "target": cat["target"], "league_mean": cat["league_mean"], "log5": cat["log5"],
            "hand_mean": cat["hand_mean"]}


def standardize(train: dict, *others: dict):
    """Scale every input with the TRAINING rows' mean / SD (per channel for the grid)."""
    for key, axes in [("grid", (0, 2, 3)), ("waste", (0,)), ("arsenal", (0,)), ("context", (0,))]:
        mean = train[key].mean(axis=axes, keepdims=True)
        sd = train[key].std(axis=axes, keepdims=True)
        sd = np.where(sd > 0, sd, 1.0)
        for d in (train,) + others:
            d[key] = (d[key] - mean) / sd


def to_device(d: dict) -> dict:
    """Inputs live on the GPU as float16 (~2-3 GB) and are cast to float32 per batch."""
    return {k: torch.tensor(d[k], dtype=torch.float16 if k != "target" else torch.float32,
                            device=device)
            for k in ["grid", "waste", "arsenal", "context", "target", "offset"]}


# ---------------------------------------------------------------------------
# Model (matchup_cnn_design.md section 4)
# ---------------------------------------------------------------------------
class MatchupCNN(nn.Module):
    def __init__(self, grid_ch, waste_dim, arsenal_dim, context_dim, dropout):
        super().__init__()
        # Convolutional branch on the 5 x 5 grid (padding keeps 5 x 5; no pooling)
        self.conv1 = nn.Conv2d(grid_ch, 64, kernel_size=3, padding="same")
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding="same")
        self.fc_grid = nn.Linear(64 * 5 * 5, 128)
        # Dense branches
        self.fc_waste = nn.Linear(waste_dim, 32)
        self.fc_arsenal = nn.Linear(arsenal_dim, 32)
        self.fc_context = nn.Linear(context_dim, 16)
        # Head
        self.fc1 = nn.Linear(128 + 32 + 32 + 16, 128)
        self.fc2 = nn.Linear(128, 64)
        self.out = nn.Linear(64, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, grid, waste, arsenal, context):
        # [B, C, 5, 5]
        x = F.relu(self.conv1(grid))
        # [B, 64, 5, 5]
        x = F.relu(self.conv2(x))
        # [B, 64 * 25] -> [B, 128]
        x = F.relu(self.fc_grid(x.flatten(1)))

        # Concatenate all branches: [B, 208]
        h = torch.cat([x, F.relu(self.fc_waste(waste)), F.relu(self.fc_arsenal(arsenal)),
                       F.relu(self.fc_context(context))], dim=1)
        h = self.dropout(F.relu(self.fc1(h)))
        h = self.dropout(F.relu(self.fc2(h)))
        return self.out(h).squeeze(1)                                     # [B]


def build_model(d: dict, dropout: float, residual: bool) -> MatchupCNN:
    model = MatchupCNN(d["grid"].shape[1], d["waste"].shape[1], d["arsenal"].shape[1],
                       d["context"].shape[1], dropout)
    if residual:                                  # start exactly at log5: zero the last layer
        nn.init.zeros_(model.out.weight)
        nn.init.zeros_(model.out.bias)
    return model


def batches(n, batch_size, shuffle, generator=None):
    """Index batches; equivalent to DataLoader(shuffle=...) but over tensors already on the GPU."""
    order = torch.randperm(n, generator=generator, device="cpu") if shuffle else torch.arange(n)
    for i in range(0, n, batch_size):
        yield order[i:i + batch_size].to(device)


def predict(model, d, batch_size=8192, mc_dropout=False):
    """Prediction = offset (log5 in residual mode) + network output.
    mc_dropout=True keeps dropout ON (one stochastic forward pass, for MC dropout)."""
    model.eval()
    if mc_dropout:
        model.dropout.train()
    with torch.no_grad():
        return torch.cat([model(d["grid"][b].float(), d["waste"][b].float(), d["arsenal"][b].float(),
                                d["context"][b].float()) + d["offset"][b].float()
                          for b in batches(len(d["target"]), batch_size, shuffle=False)])


def add_noise(x, std):
    """Input noise during training only, as in notebook 08.0 (cell 8, NoisyLinear): valuable with
    sparsely populated data, it helps avoid overfitting. Inputs are standardized, so std is in
    units of each feature's SD."""
    return x + std * torch.randn_like(x) if std > 0 else x


def train(model, loss_fn, optimizer, train_d, val_d=None, batch_size=1024, num_epochs=30, seed=442,
          noise=0.0, keep_best=True):
    """Training loop of notebook 08.0 (cell 4) + gradient clipping of notebook 11.1 (cell 9).
    keep_best=True: keep the epoch with the lowest validation loss (tuning only).
    keep_best=False: train exactly num_epochs (final runs, where no validation year exists)."""
    model = model.to(device)
    generator = torch.Generator().manual_seed(seed)
    log = {"train_loss": [], "val_loss": []}
    best_val, best_state, best_epoch = float("inf"), None, num_epochs
    n = len(train_d["target"])
    for epoch in range(num_epochs):
        start = time.time()
        model.train()
        train_loss_ = 0.
        for b in batches(n, batch_size, shuffle=True, generator=generator):
            # Make a prediction, compute the loss
            y_pred = model(add_noise(train_d["grid"][b].float(), noise),
                           add_noise(train_d["waste"][b].float(), noise),
                           add_noise(train_d["arsenal"][b].float(), noise),
                           add_noise(train_d["context"][b].float(), noise))
            y_pred = y_pred + train_d["offset"][b].float()          # residual mode: log5 + correction
            loss = loss_fn(y_pred, train_d["target"][b])

            # Backpropagate gradients, clip, apply weight updates, reset gradients
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

            # Logging
            train_loss_ += loss.item() * len(b)
        log["train_loss"].append(train_loss_ / n)
        val_loss = (F.mse_loss(predict(model, val_d), val_d["target"]).item()
                    if val_d is not None else float("nan"))
        log["val_loss"].append(val_loss)
        if keep_best and val_loss < best_val:
            best_val, best_epoch = val_loss, epoch + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"  epoch {epoch + 1:2d} | train {log['train_loss'][-1]:.5f} | val {val_loss:.5f} | "
              f"{time.time() - start:.0f}s", flush=True)
    if keep_best and best_state is not None:
        model.load_state_dict(best_state)
    return model, log, best_epoch
