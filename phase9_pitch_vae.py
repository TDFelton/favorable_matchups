"""
Phase 9a -- Pitch-shape VAE (DATA 442 final project, build step 2: pitch groups)
===============================================================================

Learns a low-dimensional representation of pitch SHAPE without labels. A later step clusters the
latent means into K pitch groups (K is tuned by Thomas on 2025). Run with the `nn` env:
    python phase9_pitch_vae.py

Code adapted from the DATA 442 class notebook 20.1_VAE.ipynb (Prof. Colen):
  * Encoder / Decoder / VariationalAutoencoder classes and the reparameterization step: cell 8
  * VAELoss (reconstruction + KL) and the training loop with train/val logging: cell 9
  * BetaVAELoss: cell 17
  * loss-curve figure: cell 10
The notebook works on 28 x 28 images with conv layers; pitch shape is a vector of 10 numbers, so
the conv layers are replaced by fully connected (nn.Linear) layers. Everything else follows it.

Inputs (decided by Thomas, 2026-11-26)
  release_speed, release_spin_rate, sin(spin_axis), cos(spin_axis), pfx_x, pfx_z,
  release_pos_x, release_pos_z, release_extension, arm_angle_filled
  * raw, NOT mirrored for left-handed pitchers -- the network learns handedness from the data
  * spin axis as sine + cosine so 359 deg and 1 deg are close (it is an angle)
  * arm_angle_filled = observed arm angle, or the pitcher's earlier mean (phase8)
  * every input standardized with the TRAINING pitches' mean / SD, so the reconstruction loss
    is not dominated by spin rate (SD ~350 rpm vs ~0.9 ft for movement)
Training pitches: 2021-2024 (the model's training seasons; Thomas dropped 2020 on 2026-11-26),
shape_eligible, all 10 inputs present. Split 80 / 20 at random into
train / validation (as in the notebook's random_split) to monitor the losses.
The trained model is frozen and used to encode 2020-2026. 2020 is encoded only because it is the
prior season for 2021's batter maps. 2019 (no arm angle at all) is no longer needed.

Outputs: models/pitch_vae.pt, data/model/pitch_latent_<year>.parquet,
         outputs/phase9/vae_training_log.csv, vae_loss_curves.png, vae_reconstruction.csv
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import BLUE, GRID, ORANGE, ROOT, apply_style, out_dir, style_bar_axes

MODEL_DIR = ROOT / "data" / "model"
WEIGHTS = ROOT / "models"
WEIGHTS.mkdir(exist_ok=True)
OUT = out_dir("phase9")

TRAIN_SEASONS = range(2021, 2025)
ENCODE_SEASONS = range(2020, 2027)
RAW_SHAPE = ["release_speed", "release_spin_rate", "spin_axis", "pfx_x", "pfx_z",
             "release_pos_x", "release_pos_z", "release_extension", "arm_angle_filled"]
INPUTS = ["release_speed", "release_spin_rate", "spin_axis_sin", "spin_axis_cos", "pfx_x", "pfx_z",
          "release_pos_x", "release_pos_z", "release_extension", "arm_angle_filled"]
KEYS = ["game_pk", "at_bat_number", "pitch_number", "pa_seq", "season", "pitcher", "p_throws",
        "pitch_type"]

# Training recipe. The notebook used batch 64 and lr 1e-4 on 48k images; with ~2.9M pitches a
# larger batch keeps an epoch short, and the learning rate is raised with it.
# beta = 0.1 chosen 2026-11-26: at beta = 1 one latent dimension collapsed (KL 0) and the latent kept
# much less pitch-type information; 0.1 and 0.01 both fixed that (outputs/phase9/vae_summary_beta*.json),
# and 0.1 keeps the latent closer to N(0, 1), which suits k-means distances.
CONFIG = {"latent_dim": 4, "hidden": [64, 32], "beta": 0.1, "batch_size": 1024, "lr": 1e-3,
          "num_epochs": 25, "val_fraction": 0.2, "seed": 442}

# Command-line overrides, so beta / latent size can be compared without overwriting a run:
#   --beta 0.1 --latent-dim 4 --epochs 15 --tag beta0.1 --no-encode
parser = argparse.ArgumentParser()
parser.add_argument("--beta", type=float, default=CONFIG["beta"])
parser.add_argument("--latent-dim", type=int, default=CONFIG["latent_dim"])
parser.add_argument("--epochs", type=int, default=CONFIG["num_epochs"])
parser.add_argument("--tag", default="", help="suffix for output files of a comparison run")
parser.add_argument("--no-encode", action="store_true", help="skip encoding 2020-2026")
args = parser.parse_args()
CONFIG.update(beta=args.beta, latent_dim=args.latent_dim, num_epochs=args.epochs)
TAG = f"_{args.tag}" if args.tag else ""

# Check available hardware (notebook cell 2)
if torch.cuda.is_available():
    print(f"GPU is available, using GPU {torch.cuda.get_device_name(0)}")
    device = torch.device("cuda")
else:
    print("Hardware acceleration not available, using CPU")
    device = torch.device("cpu")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_shape(season: int) -> pd.DataFrame:
    """Shape-eligible pitches of one season with all model inputs present."""
    df = pd.read_parquet(MODEL_DIR / f"pitches_{season}.parquet",
                         columns=KEYS + RAW_SHAPE + ["shape_eligible"])
    df = df[df["shape_eligible"]].drop(columns="shape_eligible")
    angle = np.deg2rad(df["spin_axis"])
    df["spin_axis_sin"] = np.sin(angle)
    df["spin_axis_cos"] = np.cos(angle)
    complete = df[INPUTS].notna().all(axis=1)
    return df[complete].reset_index(drop=True), int((~complete).sum())


train_frames, dropped = [], {}
for season in TRAIN_SEASONS:
    df, dropped[season] = load_shape(season)
    train_frames.append(df)
pitches = pd.concat(train_frames, ignore_index=True)
print(f"training pitches 2021-2024: {len(pitches):,} (incomplete inputs dropped: {dropped})")

# Train / validation split (notebook cell 4 uses random_split 0.8 / 0.2)
x_all = torch.tensor(pitches[INPUTS].to_numpy(dtype=np.float32))
generator = torch.Generator().manual_seed(CONFIG["seed"])
train_set, val_set = random_split(TensorDataset(x_all), [1 - CONFIG["val_fraction"],
                                                         CONFIG["val_fraction"]],
                                  generator=generator)

# Standardize with the TRAINING split only, then apply the same numbers everywhere
train_idx = torch.tensor(train_set.indices)
mean = x_all[train_idx].mean(dim=0)
std = x_all[train_idx].std(dim=0)
x_all = (x_all - mean) / std
train_set.dataset.tensors = (x_all,)          # both splits view the standardized tensor
print("input means:", dict(zip(INPUTS, mean.numpy().round(3))))


# ---------------------------------------------------------------------------
# Model (notebook cell 8, conv layers -> linear layers)
# ---------------------------------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, n_inputs, hidden, latent_dim):
        super().__init__()
        self.fc1 = nn.Linear(n_inputs, hidden[0])
        self.fc2 = nn.Linear(hidden[0], hidden[1])
        self.fc = nn.Linear(hidden[1], latent_dim * 2)
        self.latent_dim = latent_dim

    def forward(self, x):
        # [B, 10]
        x = self.fc1(x)
        x = F.relu(x)

        # [B, 64]
        x = self.fc2(x)
        x = F.relu(x)

        # [B, 32]
        x = self.fc(x)

        # [B, latent * 2]: first half = mean, second half = log-variance
        mu = x[..., :self.latent_dim]
        logvar = x[..., self.latent_dim:]
        return mu, logvar


class Decoder(nn.Module):
    def __init__(self, n_inputs, hidden, latent_dim):
        super().__init__()
        self.fc1 = nn.Linear(latent_dim, hidden[1])
        self.fc2 = nn.Linear(hidden[1], hidden[0])
        self.fc = nn.Linear(hidden[0], n_inputs)

    def forward(self, x):
        # [B, latent]
        x = self.fc1(x)
        x = F.relu(x)

        # [B, 32]
        x = self.fc2(x)
        x = F.relu(x)

        # [B, 64] -> [B, 10]. No final ReLU (the notebook's images are >= 0; standardized
        # pitch features are not)
        return self.fc(x)


class VariationalAutoencoder(nn.Module):
    def __init__(self, n_inputs, hidden, latent_dim):
        super().__init__()
        self.encoder = Encoder(n_inputs, hidden, latent_dim)
        self.decoder = Decoder(n_inputs, hidden, latent_dim)

    def forward(self, x):
        mu, logvar = self.encoder(x)

        # Sample from N(mu, sigma) while training; use the mean at inference
        if self.training:
            noise = torch.randn_like(mu) * (0.5 * logvar).exp()
        else:
            noise = 0.
        z = mu + noise

        x = self.decoder(z)
        return x, z, (mu, logvar)


class BetaVAELoss(nn.Module):
    """Reconstruction (MSE) + beta * KL divergence to N(0, 1) (notebook cells 9 and 17)."""
    def __init__(self, beta=1.):
        super().__init__()
        self.beta = beta

    def forward(self, x_pred, x_true, z_pred, mu, logvar):
        B = x_pred.shape[0]
        recon = F.mse_loss(x_pred, x_true, reduction="sum") / B
        kld = 0.5 * torch.sum(mu * mu + logvar.exp() - logvar - 1) / B
        loss = recon + self.beta * kld
        return loss, {"loss": loss.item(), "recon": recon.item(), "kld": kld.item()}


# ---------------------------------------------------------------------------
# Training loop (notebook cell 9), plus: keep the weights from the best validation epoch
# ---------------------------------------------------------------------------
def train(model, loss_fn, optimizer, train_dataset, val_dataset, batch_size, num_epochs):
    # Send model to correct hardware device
    model = model.to(device)

    # Create dataloaders for train/validation
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size * 4, shuffle=False)

    logging = {key: [] for key in ["train_loss", "train_recon", "train_kld",
                                   "val_loss", "val_recon", "val_kld"]}
    best_val, best_state = float("inf"), None

    for epoch in range(num_epochs):
        start = time.time()
        for key in logging:
            logging[key].append(0.)

        model.train()
        for (x,) in train_loader:
            # Send x to GPU
            x = x.to(device)

            # Make a prediction, compute the loss
            x_pred, z_pred, params = model(x)
            loss, logs = loss_fn(x_pred, x, z_pred, *params)

            # Backpropagate gradients, apply weight updates, reset gradients
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            # Logging
            for key, value in logs.items():
                logging["train_" + key][-1] += value * x.shape[0]

        model.eval()
        with torch.no_grad():
            for (x,) in val_loader:
                x = x.to(device)
                x_pred, z_pred, params = model(x)
                loss, logs = loss_fn(x_pred, x, z_pred, *params)
                for key, value in logs.items():
                    logging["val_" + key][-1] += value * x.shape[0]

        outstr = f"Epoch {epoch + 1} |"
        for key in logging.keys():
            div = len(train_dataset) if key.startswith("train") else len(val_dataset)
            logging[key][-1] = logging[key][-1] / div
            outstr += f" {key} {logging[key][-1]:.4f} |"
        print(outstr + f" {time.time() - start:.0f}s", flush=True)

        if logging["val_loss"][-1] < best_val:
            best_val = logging["val_loss"][-1]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, logging


torch.manual_seed(CONFIG["seed"])
model = VariationalAutoencoder(len(INPUTS), CONFIG["hidden"], CONFIG["latent_dim"])
loss_fn = BetaVAELoss(beta=CONFIG["beta"])
optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
model, stats = train(model, loss_fn, optimizer, train_set, val_set,
                     batch_size=CONFIG["batch_size"], num_epochs=CONFIG["num_epochs"])

torch.save({"state_dict": model.state_dict(), "config": CONFIG, "inputs": INPUTS,
            "mean": mean, "std": std}, WEIGHTS / f"pitch_vae{TAG}.pt")
log = pd.DataFrame(stats)
log.index = log.index + 1
log.to_csv(OUT / f"vae_training_log{TAG}.csv", index_label="epoch")

# ---------------------------------------------------------------------------
# Diagnostics on the validation pitches
# ---------------------------------------------------------------------------
model.eval()
val_x = x_all[torch.tensor(val_set.indices)].to(device)
with torch.no_grad():
    val_pred, _, (val_mu, val_logvar) = model(val_x)

# Reconstruction error per input, back in original units
scale = std.to(device)
rmse = (((val_pred - val_x) * scale) ** 2).mean(dim=0).sqrt().cpu().numpy()
recon = pd.DataFrame({"input": INPUTS, "input_sd": std.numpy(), "rmse_original_units": rmse,
                      "rmse_over_sd": rmse / std.numpy()})
recon.to_csv(OUT / f"vae_reconstruction{TAG}.csv", index=False)

# Is every latent dimension used? KL per dimension near 0 = the dimension carries nothing
kl_per_dim = (0.5 * (val_mu ** 2 + val_logvar.exp() - val_logvar - 1)).mean(dim=0).cpu().numpy()
latent_use = {f"z{i}_kl": round(float(v), 3) for i, v in enumerate(kl_per_dim)}

# DIAGNOSTIC ONLY (Statcast labels are never used for training): how much pitch-type
# information survives in the latent space? 25-nearest-neighbour accuracy at recovering
# Statcast's pitch_type from the latent means vs from the 10 standardized inputs, on
# validation pitches of the 9 most common types.
from sklearn.neighbors import KNeighborsClassifier
val_types = pitches["pitch_type"].to_numpy()[val_set.indices]
common_types = pd.Series(val_types).value_counts().index[:9]
rng = np.random.default_rng(CONFIG["seed"])
pick = rng.choice(np.flatnonzero(np.isin(val_types, common_types)), 120_000, replace=False)
fit, test = pick[:90_000], pick[90_000:]
knn_accuracy = {}
for name, features in [("inputs", val_x.cpu().numpy()), ("latent", val_mu.cpu().numpy())]:
    knn = KNeighborsClassifier(25).fit(features[fit], val_types[fit])
    knn_accuracy[name] = round(float(knn.score(features[test], val_types[test])), 3)
print("kNN pitch_type accuracy (diagnostic):", knn_accuracy)

# Loss curves (notebook cell 10, dataviz styling: slots 1 & 2, recessive grid)
apply_style(font_size=9)
fig, axes = plt.subplots(1, 3, sharex=True, figsize=(10, 3))
for ax, key, title in zip(axes, ["loss", "recon", "kld"],
                          ["Loss", "Reconstruction (MSE, standardized)", "KL divergence"]):
    ax.plot(log.index, log["train_" + key], color=BLUE, linewidth=2, label="Train")
    ax.plot(log.index, log["val_" + key], color=ORANGE, linewidth=2, label="Validation")
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel("Epoch")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    style_bar_axes(ax)
axes[0].legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / f"vae_loss_curves{TAG}.png", dpi=150)

# ---------------------------------------------------------------------------
# Encode 2020-2026 with the frozen model (latent mean = the pitch's representation)
# ---------------------------------------------------------------------------
encode_counts = {}
for season in ([] if args.no_encode else ENCODE_SEASONS):
    df, n_dropped = load_shape(season)
    x = (torch.tensor(df[INPUTS].to_numpy(dtype=np.float32)) - mean) / std
    with torch.no_grad():
        mu = torch.cat([model.encoder(chunk.to(device))[0].cpu()
                        for chunk in torch.split(x, 65536)]).numpy()
    for i in range(CONFIG["latent_dim"]):
        df[f"z{i}"] = mu[:, i]
    df[KEYS + [f"z{i}" for i in range(CONFIG["latent_dim"])]].to_parquet(
        MODEL_DIR / f"pitch_latent_{season}.parquet", index=False)
    encode_counts[season] = {"encoded": len(df), "incomplete_inputs": n_dropped}

summary = {"config": CONFIG, "train_pitches": len(train_set), "val_pitches": len(val_set),
           "best_val_loss": float(log["val_loss"].min()),
           "best_epoch": int(log["val_loss"].idxmin()), "latent_kl_per_dim": latent_use,
           "knn_pitch_type_accuracy_diagnostic": knn_accuracy,
           "val_recon_rmse_over_sd_mean": round(float(recon["rmse_over_sd"].mean()), 3),
           "encoded": encode_counts}
(OUT / f"vae_summary{TAG}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("\n=== reconstruction (validation) ===\n", recon.round(3).to_string(index=False))
print("\n=== summary ===\n", json.dumps(summary, indent=2))
