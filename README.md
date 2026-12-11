# Picking the Right Reliever: Learning Favorable Matchups

A neural network that predicts a batter's expected weighted on-base average (xwOBA) in one plate appearance against a
specific relief pitcher. It compares every pitch the reliever throws with how the batter has done against similar
pitches, then ranks a team's available relievers by how well suited each one is to the upcoming batters.

On real bullpen decisions in 2025 and 2026, relievers the model ranked in the top quarter of their bullpen beat their
own season-long numbers by more than those it ranked in the bottom quarter. The gap was about 4.6% in xwOBA allowed,
6–7% in strikeout rate and 11–18% in runs allowed per nine innings. The full write-up is
[`report/report.pdf`](report/report.pdf).

Originally a final project for DATA 442 (Deep Learning and Neural Networks), William & Mary, December 2026.

## What's in this repo

| Path | Contents |
|---|---|
| `phase*.py`, `common.py`, `matchup_model.py`, `attention_model.py`, `run_attention_pipeline.py` | All code needed to go from raw data to the trained models and their results. Each script describes itself in its top docstring. |
| `pipeline/` | Shell scripts that run everything in the right order (`run_all.sh`, or stages `01`–`05`). |
| `weights/` | The trained weights of the final models (54 MB), at the paths the scripts expect. |
| `report/` | The report (`report.pdf`), its LaTeX source and figures. |
| `docs/` | Design notes for the batter maps, the CNN baseline and the attention model. |

**No data is included.** The pipeline downloads every pitch from 2019–2026 from Baseball Savant (through
[pybaseball](https://github.com/jldbc/pybaseball)) and the MLB Stats API, then builds everything else from that. Figure
and table scripts used only for the report are left out.

## Requirements

- Python 3.11 and the packages in `requirements.txt`.
- An NVIDIA GPU with CUDA for training. The results were produced on an 8 GB RTX 5060 with 31 GB of RAM.
- About 15 GB of free disk space: around 7 GB of data and 3 GB of model outputs, plus room to spare.
- Internet access for stage 1. Downloads are cached, so a rerun does not fetch them again.

```bash
git clone https://github.com/<your-username>/favorable_matchups.git
cd favorable_matchups
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # match your CUDA version
pip install -r requirements.txt
```

## Running from scratch

Run from the repo root in a bash shell (Linux, macOS, WSL or Git Bash on Windows). Scripts find their files relative to
`common.py`, so `data/`, `outputs/`, `models/` and `logs/` are created next to it.

```bash
bash pipeline/run_all.sh                 # everything, in order
# or one stage at a time:
bash pipeline/01_data.sh                 # download + build model inputs
bash pipeline/02_cnn.sh                  # CNN baseline (SKIP_TUNE=1 skips its tuning grid)
bash pipeline/03_attention.sh            # cross-attention model: tune on 2025, retrain, test on 2026
bash pipeline/04_gnn_2025.sh             # arsenal GNN on 2025 + small GNN tune
bash pipeline/05_decisions.sh            # score real bullpen decisions (H2/H3), 2025 and 2026
```

Set `PYTHON=/path/to/python` to use a specific interpreter. Each step logs to `logs/<step>.log`. Training runs whose
outputs already exist are skipped, so a stage can be restarted after a crash.

| Stage | Scripts | Produces |
|---|---|---|
| 1. Data | `phase0_download`, `phase0b_external_pulls`, `phase2_target`, `phase3_filters`, `phase5c_zone_reference`, `phase5b_zones`, `phase6b_suspended_games`, `phase6_workload`, `phase8_pipeline`, `phase10_batter_maps`, `phase11_pitcher_inputs`, `phase12_baselines` | Leakage-safe pitch and plate-appearance tables, batter maps, pitcher inputs and the log5/platoon baselines in `data/model/` |
| 2. CNN baseline | `phase13_matchup_cnn`, `phase14_final`, `phase15_evaluate`, `phase16_h4` | CNN predictions and ablations, the H1 test, the CNN's 2026 decision run |
| 3. Attention | `phase19b_attention_data`, `phase19c_attention_tune`, `run_attention_pipeline`, `phase19e_eval` | Tuning grid, model selection (`outputs/phase19/selection.json`), 2025 and 2026 H1 results |
| 4. GNN | `phase19c_attention_tune` (`attn_gnn`), `phase19e_eval`, `phase24_gnn_tune_summary` | Arsenal-GNN runs on 2025 and the small GNN tune |
| 5. Decisions | `phase20_h4_attention`, `phase20e_drop_position_players`, `phase16b_h4_secondary`, `phase20b_h4_season_baseline`, `phase21a_runs_saved`, `phase22_compare_decisions`, `phase22b_platoon_baseline`, `phase22c_gnn_robustness` | Agree/disagree tests on 2025 and 2026 bullpen decisions. The final run folders are listed in `common.FINAL_RUNS`. |

The pitch-shape VAE (`phase9_pitch_vae.py`, `phase9b_cluster_screen.py`) was tested as a way to learn pitch groups and
rejected (report, Appendix D). It is not part of the pipeline and can be run on its own after stage 1.

**Naming.** In the code, the bullpen-decision test is called **H4**; in the report it is **H2**. `attn_full` is the
report's "Attention" model and `attn_gnn` is "Attention + GNN".

## Using the trained weights

`weights/` mirrors the folders the scripts write to. Copy its contents into the repo root to put the files in place:

```bash
cp -r weights/models weights/outputs .
```

| Weights | Model |
|---|---|
| `models/final_test2025/`, `models/final_test2026/` | CNN baseline (`full`, `no_maps`, `no_workload`), 5 seeds, trained through 2024 and 2025 |
| `outputs/phase19/tune/attn_full_tune_L2_seed*.pt` | Attention, trained 2021–24 (2025 validation) |
| `outputs/phase19/tune/attn_gnn_gnn_L2_seed*.pt` | Attention + GNN, trained 2021–24 |
| `outputs/phase19/test2026/attn_{full,gnn}_test2026_seed*.pt` | Both models, trained 2021–25 (2026 test) |
| `models/pitch_vae.pt` | The rejected pitch-shape VAE |

The models still need stage 1's inputs to make predictions. The training scripts skip a run only when its prediction
file (`.npy`) exists, not its weights, so stages 2–4 will retrain unless you change that.

## Notes on reproducing

- **2025 is the validation season** and was used for every modelling choice. **2026 is the test season** and was
  evaluated once; the report labels its 2026 results as exploratory.
- Baseball Savant occasionally revises Statcast data, so a fresh download may differ slightly from the one used here,
  and so may the numbers.
- Every input to a prediction uses only data from before that plate appearance.
