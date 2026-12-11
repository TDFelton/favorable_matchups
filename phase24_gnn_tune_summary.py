"""
Phase 24 -- Small tune of the arsenal GNN on 2025 (Thomas, 2026-12-05: "run the small GNN tune overnight";
"I just like the concept of exploring the full pitcher arsenal more than the cross attention models attempt
at approximating it")
==========================================================================================================

Settings, one change at a time from the original attn_gnn (gnn_L2: 2 GNN layers, edges on, same learning rate),
each trained on 2021-24 with seeds 1 and 2 (phase19c_attention_tune.py) and scored on 2025 by decisions
(phase20_h4_attention.py --season 2025 --rank matchup --panel-hands both --seeds 1 2, then phase16b, phase20b):
    base     the original (gnn_L2 seeds 1-2, already trained)
    g1       1 GNN layer                         does one round of messages between pitch types suffice?
    g3       3 GNN layers                        do deeper arsenal patterns help?
    noedge   edge features zeroed                do the pairwise contrasts ("10 mph slower than his fastball")
                                                 matter, or only the per-pitch-type summaries?
    lr3      3x learning rate for the GNN part   the GNN starts at zero; is it learning too slowly?

RULE, FIXED BEFORE ANY RESULT (2026-12-05):
  winner = the setting with the largest 2-seed agree - disagree xwOBA advantage against the reliever's own
  later-season results on 2025 (phase20b "after", 2-seed mean score). It replaces the original only if its
  paired difference against base (phase22c, rank_value, season-after) has a 95% game-cluster CI above 0;
  otherwise the original settings stay. Validation MSE, K, FIP, RA9 and the xwOBA vs log5 version are
  reported alongside but do not decide. 2026 is not touched; a 5-seed rerun and a 2026 check of a winner
  would be a separate step, for Thomas to approve.
  "noedge" is also read as an ablation: if it does worse than base, the arsenal contrasts carry the signal.

  python phase24_gnn_tune_summary.py
Output: outputs/phase24/gnn_tune_summary.csv (printed)
"""

import json
import re

import pandas as pd

from common import ROOT, out_dir

OUT = out_dir("phase24")
O = ROOT / "outputs"
CONFIGS = {"base": "gnn_L2", "g1": "gnnt_g1", "g3": "gnnt_g3", "noedge": "gnnt_noedge", "lr3": "gnnt_lr3"}
runs = pd.read_csv(O / "phase19" / "tune" / "runs.csv")
rows = []
for name, tag in CONFIGS.items():
    d = O / f"phase24_{name}"
    r = {"setting": name, "tag": tag}
    m = runs[(runs.variant == "attn_gnn") & (runs.tag == tag) & runs.seed.isin([1, 2]) & runs.max_batches.isna()]
    m = m.drop_duplicates(["seed"], keep="last")
    r["seeds_trained"] = len(m)
    r["val_mse"] = m.val_mse.mean() if len(m) else None
    r["gain_vs_log5_pct"] = m.gain_vs_log5_pct.mean() if len(m) else None
    if (d / "h4_results.json").exists():
        h = json.loads((d / "h4_results.json").read_text())
        r["xwoba_vs_log5"] = h["advantage_of_agreeing_xwoba_per_PA"]
        r["xwoba_vs_log5_ci"] = h["ci_95"]
    if (d / "h4_season_baseline.json").exists():
        a = json.loads((d / "h4_season_baseline.json").read_text())["after"]
        k = [x for x in a if x.startswith("advantage")][0]
        for met in ("xwOBA", "K_rate", "FIP_minus_constant", "RA9"):
            r[f"after_{met}"] = a[k][met]["point"]
            r[f"after_{met}_ci"] = a[k][met]["ci_95"]
    lg = ROOT / "logs" / f"phase24_{name}_vs_base.log"
    if name != "base" and lg.exists():
        for line in lg.read_text().splitlines():
            mt = re.match(r"^season-after rank_value full [-\d.]+ gnn [-\d.]+ diff ([-\d.]+) \[([-\d.]+), ([-\d.]+)\]", line.strip())
            if mt:
                r["diff_vs_base_after"], r["diff_ci"] = float(mt.group(1)), [float(mt.group(2)), float(mt.group(3))]
    rows.append(r)
res = pd.DataFrame(rows)
res.to_csv(OUT / "gnn_tune_summary.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(res[[c for c in res if not c.endswith("_ci")]].round(5).to_string(index=False))
print(res[["setting"] + [c for c in res if c.endswith("_ci")]].to_string(index=False))
done = res.dropna(subset=["after_xwOBA"])
if len(done) == len(res):
    w = done.loc[done.after_xwOBA.idxmax()]
    if w.setting == "base":
        print("RULE: the original settings score best; nothing changes")
    elif w.diff_ci[0] > 0:
        print(f"RULE: {w.setting} wins and beats the original (CI above 0)")
    else:
        print(f"RULE: {w.setting} scores highest but its CI vs the original includes 0; the original settings stay")
else:
    print(f"incomplete: {len(done)} of {len(res)} settings scored")
