"""
Pitch-history attention model: data on the GPU, network, training (DATA 442 final project, Option A)
====================================================================================================

Design approved by Thomas 2026-11-26: attention_model_design.md. Inputs are built by
phase19b_attention_data.py (one pitch table + per-PA slices; nothing is copied per PA).

For one PA, each of the pitcher's (<= 512) recent pitches to batters of this hand is a QUERY. It
attends over the batter's history: his (<= 1,500) recent pitches WITH their outcomes, 512 pitches
sampled from his 25 nearest neighbours (flagged "neighbour"), and one shrunk-prior token (his
existing k = 25 map). Reading: "how has this batter (or batters like him) done on pitches like
me?" The answers are averaged over the arsenal -> a correction added to log5 (residual mode,
last layer starts at zero). The PA's actual pitches run as extra queries and predict their own
swing / whiff / contact / called strike / xwOBA on contact: the auxiliary loss (labels only).

Variants: attn_full (own + neighbours + prior), attn_no_neighbours (own + prior),
attn_prior_only (prior token only: the "simpler maps version" in the same architecture),
attn_gnn (added 2026-12-02, Thomas: "pitch-type graph"): attn_full + an arsenal GNN (ArsenalGNN)
that lets each pitch know its context in the pitcher's arsenal (e.g. a changeup 10 mph slower than
HIS fastball) before it attends to the batter. attn_full is kept unchanged as the comparison.

Code adapted from the DATA 442 class notebooks:
  * 18.1_Transformers.ipynb, code cell 4 (F.scaled_dot_product_attention) and code cell 9
    (MultiHeadSelfAttention: per-head query / key / value projections, softmax-weighted sum,
    heads concatenated, output projection); here queries and keys come from DIFFERENT sets
    (cross-attention), with a key mask for padded slots (the additive -inf mask idea of cell 18)
  * 08.0_pytorch_nn_template.ipynb, code cell 4: the training loop; code cell 8 (NoisyLinear):
    input noise during training
  * 11.1_CNN_regression.ipynb, code cell 9: gradient-norm clipping at 1.0
  * 10.1_CNN_classification.ipynb: cross-entropy style loss for the per-pitch flags (binary here)
  * ArsenalGNN: 17.1_GNN_PyTorch.ipynb, code cell 25 (ScaledDotProductAttentionGNN with
    torch_geometric TransformerConv: attention-weighted messages, a skip/self term, two layers,
    ReLU) written densely for <= 8 nodes with edge features added to keys and values as in
    TransformerConv(edge_dim=...); message passing as in 16.1_GNN_introduction.ipynb
    (GraphConvolutionLayer)
"""

import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import ROOT

M = ROOT / "data" / "model"
ATTN = M / "attn"
WORKLOAD = ([f"pitches_{n}d" for n in [1, 2, 3, 5, 7]] + [f"outings_{n}d" for n in [1, 2, 3, 5, 7]]
            + ["days_since_last_capped", "first_outing_of_season"])
VARIANTS = ["attn_full", "attn_no_neighbours", "attn_prior_only", "attn_gnn"]
N_OWN, N_NB, N_ARS, N_AUX = 1500, 512, 512, 12
AUX_FLAGS = 4                                  # swing, whiff, contact, called strike

# Check available hardware (class notebooks)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Data on the GPU
# ---------------------------------------------------------------------------
class AttnData:
    """The pitch table (shared by every season) + per-season PA rows, all on the GPU.
    Standardization uses only rows from seasons <= max(train_years)."""

    def __init__(self, train_years, other_years, k=25, offset="log5"):
        # offset = the residual model's starting point, stored under the key "log5" for every caller:
        #   "log5"   -> log5 of batter and pitcher shrunk xwOBA (phase12)
        #   "batter" -> the batter's shrunk xwOBA only: NO pitcher results anywhere in the model
        #              (Thomas, 2026-11-28; the pitcher enters only through his pitches' shape/location)
        assert offset in ("log5", "batter")
        self.offset = offset
        t = np.load(ATTN / "pitch_table.npz")
        fit = t["season"] <= max(train_years)
        cont = t["cont"].astype(np.float64)
        mu, sd = cont[fit].mean(0), cont[fit].std(0)
        self.cont = torch.tensor((cont - mu) / sd, dtype=torch.float16, device=device)
        self.group = torch.tensor(t["group"].astype(np.int64), device=device)
        self.same_hand = torch.tensor(t["same_hand"], dtype=torch.float16, device=device)
        out = t["outcomes"].copy()
        out[:, 5] = out[:, 5] / 0.4                                           # xwOBA on contact ~ unit scale
        self.outcomes = torch.tensor(out, dtype=torch.float16, device=device)
        self.xmask = torch.tensor(t["xwoba_mask"], dtype=torch.float16, device=device)
        self.raw_xwoba = torch.tensor(t["outcomes"][:, 5], dtype=torch.float32, device=device)
        self.day = torch.tensor(t["day"].astype(np.int64), device=device)
        self.perm_p = torch.tensor(t["perm_pitcher"].astype(np.int64), device=device)

        # Slices index ONE shared pitch table, so the training seasons can simply be concatenated.
        # Concatenation and standardization (training PA rows, per feature) happen on the CPU in
        # numpy, so the GPU never holds a float32 copy of the maps (2021-25 would exceed 8 GB).
        per = {y: self._load_pa(y, k, offset) for y in list(train_years) + list(other_years)}
        sets = {"train": {key: np.concatenate([per[y][key] for y in train_years]) for key in per[train_years[0]]}}
        for y in other_years:
            sets[y] = per[y]
        for key in ["maps", "workload"]:
            x = sets["train"][key]
            mu = x.mean(0, dtype=np.float64, keepdims=True)
            sd = np.maximum(x.std(0, dtype=np.float64, keepdims=True), 1e-6)
            for name in sets:
                sets[name][key] = ((sets[name][key].astype(np.float32) - mu) / sd).astype(np.float16)
        dtypes = {"maps": torch.float16, "hands": torch.float16, "workload": torch.float16,
                  "target": torch.float32, "log5": torch.float32}
        self.seasons = {}
        for name, d in sets.items():
            self.seasons[name] = {key: torch.tensor(v, dtype=dtypes.get(key, torch.int64), device=device)
                                  for key, v in d.items()}
            self.seasons[name]["n"] = len(d["target"])
        del per, sets

    def _load_pa(self, y, k, offset="log5"):
        pa = pd.read_parquet(M / f"pa_features_{y}.parquet", columns=["stand", "p_throws", "target"] + WORKLOAD)
        base = pd.read_parquet(M / f"pa_baselines_{y}.parquet")
        idx = np.load(ATTN / f"index_{y}.npz")
        maps = np.load(M / f"batter_maps_k{k}_{y}.npy").reshape(len(pa), -1)       # (n, 696)
        hands = np.column_stack([pa.p_throws.eq("R"), pa.stand.eq("R"), pa.p_throws.eq(pa.stand)])
        # numpy arrays; moved to the GPU in __init__ after standardization
        return {**{key: idx[key].astype(np.int64) for key in
                   ["own_lo", "own_hi", "aux_hi", "ars_lo", "ars_hi", "nb_lo", "nb_hi", "pa_day"]},
                "maps": maps.astype(np.float16), "hands": hands.astype(np.float16),
                "workload": pa[WORKLOAD].to_numpy(np.float32),
                "target": pa.target.to_numpy(np.float32),
                "log5": base["log5" if offset == "log5" else "batter_xwoba"].to_numpy(np.float32)}

    # --- per-batch gathers --------------------------------------------------------------
    def pitch_features(self, idx):
        """[..., 21]: 12 standardized shape/location values, pitch group one-hot (8), same hand."""
        return torch.cat([self.cont[idx].float(), F.one_hot(self.group[idx], 8).float(),
                          self.same_hand[idx].float()[..., None]], dim=-1)

    def history_extras(self, idx, pa_day, neighbour):
        """[..., 9]: outcomes (6) + xwOBA mask + own/neighbour flag + recency (log days, ~0-1)."""
        days = (pa_day[:, None] - self.day[idx]).clamp_min(0).float()
        flag = torch.full_like(days, float(neighbour))
        return torch.cat([self.outcomes[idx].float(), self.xmask[idx].float()[..., None], flag[..., None],
                          (torch.log1p(days) / math.log1p(730.))[..., None]], dim=-1)

    def gather(self, s, b, variant, generator=None):
        """Everything the network needs for PA rows b of season dict s."""
        B = len(b)
        # pitcher's arsenal: last <= 512 before the PA, right-aligned; padded slots masked
        pos = s["ars_hi"][b, None] - N_ARS + torch.arange(N_ARS, device=device)
        q_mask = pos >= s["ars_lo"][b, None]
        q_idx = self.perm_p[pos.clamp_min(0)]
        # the PA's own pitches (auxiliary labels)
        apos = s["own_hi"][b, None] + torch.arange(N_AUX, device=device)
        a_mask = apos < s["aux_hi"][b, None]
        a_idx = apos.clamp_max(len(self.day) - 1)
        batch = {"q": self.pitch_features(q_idx), "q_mask": q_mask, "aux": self.pitch_features(a_idx),
                 "aux_mask": a_mask, "aux_flags": self.outcomes[a_idx, :AUX_FLAGS].float(),
                 "aux_xwoba": self.raw_xwoba[a_idx], "aux_xmask": self.xmask[a_idx].float() * a_mask,
                 "maps": s["maps"][b].float(), "hands": s["hands"][b].float(),
                 "workload": s["workload"][b].float(), "target": s["target"][b], "log5": s["log5"][b]}
        keys, kmask = [], []
        if variant in ("attn_full", "attn_no_neighbours", "attn_gnn"):
            pos = s["own_hi"][b, None] - N_OWN + torch.arange(N_OWN, device=device)
            m = pos >= s["own_lo"][b, None]
            idx = pos.clamp_min(0)
            keys.append(torch.cat([self.pitch_features(idx), self.history_extras(idx, s["pa_day"][b], 0)], -1))
            kmask.append(m)
        if variant in ("attn_full", "attn_gnn"):              # attn_gnn: same inputs as attn_full
            lo, hi = s["nb_lo"][b], s["nb_hi"][b]                                 # (B, 25)
            length = (hi - lo).float()
            cum = length.cumsum(1)
            total = cum[:, -1:]
            r = torch.rand(B, N_NB, device=device, generator=generator) * total     # uniform over pooled pitches
            j = torch.searchsorted(cum, r, right=True).clamp_max(lo.shape[1] - 1)
            offset = (r - (cum.gather(1, j) - length.gather(1, j))).long()
            idx = (lo.gather(1, j) + offset).clamp(0, len(self.day) - 1)
            keys.append(torch.cat([self.pitch_features(idx), self.history_extras(idx, s["pa_day"][b], 1)], -1))
            kmask.append((total > 0).expand(B, N_NB))
        if keys:
            batch["k"], batch["k_mask"] = torch.cat(keys, 1), torch.cat(kmask, 1)
        return batch


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
class CrossAttention(nn.Module):
    """Multi-head attention of notebook 18.1 (cell 9), with queries and keys from different sets
    and a key mask; the weighted sum uses F.scaled_dot_product_attention (cell 4)."""

    def __init__(self, dim, num_heads):
        super().__init__()
        self.h = num_heads
        self.W_q, self.W_k, self.W_v, self.W_o = (nn.Linear(dim, dim) for _ in range(4))

    def forward(self, q, kv, k_mask):
        B, Nq, D = q.shape
        Nk = kv.shape[1]
        # [B, H, N, E]
        qh = self.W_q(q).view(B, Nq, self.h, D // self.h).transpose(1, 2)
        kh = self.W_k(kv).view(B, Nk, self.h, D // self.h).transpose(1, 2)
        vh = self.W_v(kv).view(B, Nk, self.h, D // self.h).transpose(1, 2)
        # softmax(q k^T / sqrt(E)) v, masked keys get weight 0
        out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=k_mask[:, None, None, :])
        # concatenate heads, output projection
        return self.W_o(out.transpose(1, 2).reshape(B, Nq, D))


class Block(nn.Module):
    """Pre-norm block: queries attend to the history, then a feed-forward layer (residuals)."""

    def __init__(self, dim, num_heads, dropout):
        super().__init__()
        self.ln_q, self.ln_kv, self.ln_ff = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = CrossAttention(dim, num_heads)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))

    def forward(self, q, kv, k_mask):
        q = q + self.attn(self.ln_q(q), self.ln_kv(kv), k_mask)
        return q + self.ff(self.ln_ff(q))


SHAPE_IDX = [0, 1, 2, 3, 4, 5]                 # speed, spin, axis_sin, axis_cos, hb, ivb (standardized)


class DenseTransformerConv(nn.Module):
    """One TransformerConv layer (notebook 17.1, code cell 25) on a dense graph with edge features:
    out_i = W_skip h_i + sum_j a_ij (W_v h_j + W_e e_ij),
    a_ij = softmax_j( (W_q h_i) . (W_k h_j + W_e e_ij) / sqrt(dim) ) over the nodes present (self included)."""

    def __init__(self, dim, edge_dim):
        super().__init__()
        self.W_q, self.W_k, self.W_v, self.W_skip = (nn.Linear(dim, dim) for _ in range(4))
        self.W_e = nn.Linear(edge_dim, dim, bias=False)

    def forward(self, h, e, present):
        # h [B, G, D], e [B, G, G, E], present [B, G]
        ee = self.W_e(e)                                                        # [B, G, G, D]
        k = self.W_k(h)[:, None, :, :] + ee                                     # key of j as seen from i
        s = (self.W_q(h)[:, :, None, :] * k).sum(-1) / math.sqrt(h.shape[-1])   # [B, G, G]
        s = s.masked_fill(~present[:, None, :], float("-inf"))
        a = torch.softmax(s, -1).nan_to_num(0.0)                                # rows of absent nodes -> 0
        msg = (a[..., None] * (self.W_v(h)[:, None, :, :] + ee)).sum(2)
        return (self.W_skip(h) + msg) * present[..., None]


class ArsenalGNN(nn.Module):
    """Pitch-type graph of the pitcher's arsenal (Thomas, 2026-12-02: "Pitch-type graph").
    Nodes: the pitch types he throws in this arsenal window (<= 8). Node features: mean of the 12
    standardized shape / location values, SD of speed / horizontal / vertical break, usage share,
    pitch-type one-hot (24). Edges: all pairs, feature = difference of the two types' mean speed,
    spin, spin axis (sin, cos), horizontal and vertical break (6), e.g. "changeup 10 mph slower and
    6 in more drop than his four-seam". Two attention message-passing layers; each pitch then gets
    its type's node embedding added to its own encoding. The injection layer starts at zero, so an
    untrained GNN leaves the base model (attn_full) unchanged."""

    def __init__(self, dim, num_layers=2, edges=True):
        super().__init__()
        self.edges = edges          # False (GNN tune, 2026-12-05): edge features zeroed = no pairwise contrasts
        self.node_in = nn.Linear(12 + 3 + 1 + 8, dim)
        self.convs = nn.ModuleList(DenseTransformerConv(dim, len(SHAPE_IDX)) for _ in range(num_layers))
        self.inject = nn.Linear(dim, dim)
        nn.init.zeros_(self.inject.weight)
        nn.init.zeros_(self.inject.bias)

    def forward(self, q_raw, q_mask, aux_raw):
        cont = q_raw[..., :12].float()
        oh = q_raw[..., 12:20].float() * q_mask[..., None].float()             # [B, P, 8]
        n = oh.sum(1)                                                           # [B, 8]
        present = n > 0
        nc = n.clamp_min(1)[..., None]
        mean = torch.einsum("bpg,bpf->bgf", oh, cont) / nc                      # [B, 8, 12]
        sq = torch.einsum("bpg,bpf->bgf", oh, cont[..., [0, 4, 5]] ** 2) / nc
        sd = (sq - mean[..., [0, 4, 5]] ** 2).clamp_min(0).sqrt()
        share = (n / n.sum(1, keepdim=True).clamp_min(1))[..., None]
        eye = torch.eye(8, device=q_raw.device).expand(q_raw.shape[0], 8, 8)
        h = F.relu(self.node_in(torch.cat([mean, sd, share, eye], -1))) * present[..., None]
        ms = mean[..., SHAPE_IDX]
        e = ms[:, :, None, :] - ms[:, None, :, :]                               # [B, 8, 8, 6]
        if not self.edges:
            e = torch.zeros_like(e)
        for conv in self.convs:
            h = F.relu(conv(h, e, present))
        node = self.inject(h)                                                   # [B, 8, D]
        # each pitch (arsenal and the PA's own pitches) gets the embedding of its pitch type
        return (torch.einsum("bpg,bgd->bpd", oh, node),
                torch.einsum("bpg,bgd->bpd", aux_raw[..., 12:20].float(), node))


class PitchHistoryAttention(nn.Module):
    def __init__(self, dim=64, num_heads=4, num_layers=1, dropout=0.5, attn_dropout=0.1, gnn=False,
                 gnn_layers=2, gnn_edges=True):
        super().__init__()
        # attn_gnn only; attn_full: None. gnn_layers / gnn_edges added for the GNN tune (2026-12-05);
        # the defaults are the original attn_gnn.
        self.arsenal_gnn = ArsenalGNN(dim, gnn_layers, gnn_edges) if gnn else None
        # shared pitch encoder (pitcher's pitches and the batter's history)
        self.pitch_enc = nn.Sequential(nn.Linear(21, dim), nn.ReLU(), nn.Linear(dim, dim))
        # history item = pitch encoding + outcomes / own-neighbour flag / recency
        self.hist_enc = nn.Sequential(nn.Linear(dim + 9, dim), nn.ReLU(), nn.Linear(dim, dim))
        # shrunk-prior token from the batter's map (696 values)
        self.prior_enc = nn.Sequential(nn.Linear(696, 128), nn.ReLU(), nn.Linear(128, dim))
        self.blocks = nn.ModuleList(Block(dim, num_heads, attn_dropout) for _ in range(num_layers))
        # per-pitch head (auxiliary): 4 flag logits + xwOBA on contact
        self.pitch_head = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, AUX_FLAGS + 1))
        # PA head: pooled arsenal answers + hands + workload
        self.fc1 = nn.Linear(dim + 3 + len(WORKLOAD), 128)
        self.fc2 = nn.Linear(128, 64)
        self.out = nn.Linear(64, 1)
        self.dropout = nn.Dropout(dropout)
        nn.init.zeros_(self.out.weight)            # residual mode: start exactly at log5
        nn.init.zeros_(self.out.bias)

    def forward(self, x, noise=0.0):
        B = x["q"].shape[0]
        add = lambda t: t + noise * torch.randn_like(t) if (noise > 0 and self.training) else t
        prior = self.prior_enc(add(x["maps"]))[:, None, :]                     # [B, 1, D]
        if "k" in x:
            p = self.pitch_enc(add(x["k"][..., :21]))
            kv = torch.cat([self.hist_enc(torch.cat([p, x["k"][..., 21:]], -1)), prior], 1)
            k_mask = torch.cat([x["k_mask"], torch.ones(B, 1, dtype=torch.bool, device=prior.device)], 1)
        else:
            kv, k_mask = prior, torch.ones(B, 1, dtype=torch.bool, device=prior.device)
        # queries: the pitcher's arsenal and the PA's actual pitches (no interaction between queries)
        q = self.pitch_enc(add(torch.cat([x["q"], x["aux"]], 1)))
        if self.arsenal_gnn is not None:                                       # arsenal context (attn_gnn)
            ctx_ars, ctx_aux = self.arsenal_gnn(x["q"], x["q_mask"], x["aux"])
            q = q + torch.cat([ctx_ars, ctx_aux], 1).to(q.dtype)
        for blk in self.blocks:
            q = blk(q, kv, k_mask)
        q_ars, q_aux = q[:, :N_ARS], q[:, N_ARS:]
        # masked mean over the pitcher's arsenal (pitchers with no history: zeros)
        w = x["q_mask"].float()[..., None]
        pooled = (q_ars * w).sum(1) / w.sum(1).clamp_min(1.0)
        h = torch.cat([pooled, x["hands"], add(x["workload"])], 1)
        h = self.dropout(F.relu(self.fc1(h)))
        h = self.dropout(F.relu(self.fc2(h)))
        return self.out(h).squeeze(1), self.pitch_head(q_aux)                  # [B], [B, 12, 5]


def losses(model_out, x, aux_weight):
    """PA MSE (log5 + correction) + aux_weight x (BCE of the 4 pitch flags + masked MSE of xwOBA on
    contact), averaged over the PA's real pitches."""
    corr, pitch = model_out
    pred = x["log5"] + corr
    pa_loss = F.mse_loss(pred, x["target"])
    m = x["aux_mask"].float()
    bce = F.binary_cross_entropy_with_logits(pitch[..., :AUX_FLAGS], x["aux_flags"], reduction="none").mean(-1)
    bce = (bce * m).sum() / m.sum().clamp_min(1)
    xm = x["aux_xmask"]
    mse_x = (((pitch[..., AUX_FLAGS] - x["aux_xwoba"]) ** 2) * xm).sum() / xm.sum().clamp_min(1)
    return pa_loss + aux_weight * (bce + mse_x), pa_loss, bce, mse_x, pred


def batches(n, batch_size, shuffle, generator=None):
    order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for i in range(0, n, batch_size):
        yield order[i:i + batch_size].to(device)


def predict(model, data, season, variant, batch_size=512, seed=0, mc_dropout=False):
    """Expected xwOBA for every PA of a season; neighbour sample drawn with a FIXED seed."""
    model.eval()
    if mc_dropout:
        model.dropout.train()
    s = data.seasons[season]
    gen = torch.Generator(device=device).manual_seed(seed)
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for b in batches(s["n"], batch_size, shuffle=False):
            x = data.gather(s, b, variant, gen)
            out.append((x["log5"] + model(x)[0].float()))
    return torch.cat(out)


def train(model, data, variant, val_year=None, num_epochs=6, batch_size=256, lr=3e-4,
          weight_decay=1e-3, aux_weight=1.0, noise=0.0, seed=442, max_batches=None, keep_best=False,
          ckpt_path=None, gnn_lr_mult=1.0):
    """Training loop of notebook 08.0 (cell 4) + gradient clipping (notebook 11.1, cell 9), mixed
    precision. All training seasons (data.seasons['train']) are shuffled together each epoch.
    ckpt_path (added 2026-12-02): after every epoch save model / optimizer / scaler / RNG states;
    a rerun resumes after the last finished epoch with the same shuffles (laptop may be closed)."""
    model = model.to(device)
    if gnn_lr_mult != 1.0 and model.arsenal_gnn is not None:       # GNN tune: own learning rate for the GNN part
        g_ids = {id(p) for p in model.arsenal_gnn.parameters()}
        groups = [{"params": [p for p in model.parameters() if id(p) not in g_ids]},
                  {"params": list(model.arsenal_gnn.parameters()), "lr": lr * gnn_lr_mult}]
        opt = torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler()
    gen_cpu = torch.Generator().manual_seed(seed)
    gen_gpu = torch.Generator(device=device).manual_seed(seed)
    s = data.seasons["train"]
    log = {"train_loss": [], "train_pa": [], "train_bce": [], "train_xw": [], "val_mse": [], "seconds": []}
    best = (float("inf"), None, num_epochs)
    first = 0
    if ckpt_path is not None and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        gen_cpu.set_state(ck["gen_cpu"].cpu()); gen_gpu.set_state(ck["gen_gpu"].cpu())   # map_location moved them to the GPU
        log, best, first = ck["log"], ck["best"], ck["epoch"]
        print(f"resumed from {ckpt_path.name} after epoch {first}", flush=True)
    for epoch in range(first, num_epochs):
        start = time.time()
        model.train()
        sums, n_seen = np.zeros(4), 0
        for i_b, b in enumerate(batches(s["n"], batch_size, shuffle=True, generator=gen_cpu)):
            if max_batches and i_b >= max_batches:
                break
            # Gather the batch, make a prediction, compute the loss
            x = data.gather(s, b, variant, gen_gpu)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x, noise)
            loss, pa_l, bce, xw, _ = losses((out[0].float(), out[1].float()), x, aux_weight)
            # Backpropagate (scaled for mixed precision), clip, apply weight updates, reset gradients
            scaler.scale(loss).backward()
            sums += np.array([loss.item(), pa_l.item(), bce.item(), xw.item()]) * len(b)
            n_seen += len(b)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
        for key, v in zip(["train_loss", "train_pa", "train_bce", "train_xw"], sums / max(n_seen, 1)):
            log[key].append(float(v))
        log["seconds"].append(round(time.time() - start))              # training time only
        val = float("nan")
        if val_year is not None:
            pred = predict(model, data, val_year, variant)
            val = F.mse_loss(pred, data.seasons[val_year]["target"]).item()
            if keep_best and val < best[0]:
                best = (val, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch + 1)
        log["val_mse"].append(val)
        print(f"  epoch {epoch + 1:2d} | loss {log['train_loss'][-1]:.5f} | PA {log['train_pa'][-1]:.5f} | "
              f"bce {log['train_bce'][-1]:.4f} | xw {log['train_xw'][-1]:.4f} | val MSE {val:.6f} | "
              f"{time.time() - start:.0f}s", flush=True)
        if ckpt_path is not None:
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                        "gen_cpu": gen_cpu.get_state(), "gen_gpu": gen_gpu.get_state(), "log": log,
                        "best": best, "epoch": epoch + 1}, tmp)
            tmp.replace(ckpt_path)                                          # atomic
    if keep_best and best[1] is not None:
        model.load_state_dict(best[1])
    return model, log, best[2]
