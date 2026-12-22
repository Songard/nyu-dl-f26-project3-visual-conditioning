# Injecting 3D Visual Conditions into a Pretrained 2D Video Generator

Jiaqi Li | NYU Deep Learning (CS-GY 6953 / ECE-GY 7123), Fall 2026, Project 3

This project studies how a frozen Wan 2.1 video generator uses two kinds of input: unaligned reference images and history through gated attention, and viewpoint-aligned 3D renderings through a residual branch. The repository includes the standalone PyTorch model, tests, and the observations needed to reproduce the quantitative analysis.

## Rebuild all data tables on a laptop

From the directory containing this file, use Python 3.9–3.12:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analyze.py
python -m unittest -v test_analysis
```

The analysis requires only NumPy and Pillow, runs in seconds on CPU, makes no network calls, and requires no pretrained weights. The script writes table rows to `results/*.tex` and full metrics to `results/summary.json`.

| Report table | Input data | What `analyze.py` computes |
| --- | --- | --- |
| Table 3 (`results/input.tex`) | `data/conditioning.csv`, `data/rgb_means.csv` | Matched Zero vs. Render PSNR/LPIPS at 4,000 updates and exact per-frame mean-centered PSNR across 256 frame records |
| Table 4 (`results/earlier.tex`) | `data/earlier.csv` | Same four paired validation clips at 2,000 updates |
| Table 5 (`results/probe.tex`) | `data/frames/step*.png`, `probe_truth.png` | Frame-32 16×16 tile RGB MAE at five fixed sampling steps across four residual-tap subsets |
| Table 6 (`results/adapt.tex`) | `data/adaptation.csv` | Matched +256-update Branch vs. Branch+LoRA comparison on Park and Street, plus intermediate (+32, +128) and Roof leakage sensitivity summaries |

Key reproduced checks: at 4,000 updates, restoring rendering channels yields +4.7745 dB PSNR and -0.24154 LPIPS (+4.8622 dB after exact mean centering). On Park step 1, 16-pixel tile MAE is 16.92 (All 8), 50.06 (None), 19.44 (First 4), and 44.33 (Last 4). At +256 updates, the mean LoRA minus Branch difference across Park and Street is -0.0392 dB PSNR and -0.00560 LPIPS (-0.01144 LPIPS if the diagnostic Roof clip is included). See `data/README.md` for full data provenance.

## Run the standalone model implementation

```sh
python -m pip install -r requirements-model.txt
python -m unittest -v test_model
python -m model.run --demo --updates 2 --batch 1 --steps 2 --probe 1 --out runs/start
python -m model.run --demo --start runs/start/trainable.pt --updates 2 --batch 1 --steps 2 --out runs/base
python -m model.run --demo --start runs/start/trainable.pt --lora --updates 2 --batch 1 --steps 2 --out runs/lora
```

Each command expects a new or empty output directory. `--demo` runs on CPU with reduced width while preserving the exact 40-block backbone, 8 residual taps, reference/target/history token layout, zero-initialized projections/gates/LoRA, optimizer groups, matched noise, and fixed-state one-step probing. The demo verifies code correctness and does not re-train on the original videos; raw training clips and 14B checkpoints are not distributed. See [model/README.md](model/README.md) for the encoded-window tensor contract and full-scale training metadata.

## Attribution

The source video recordings, large-scale 14B model runs, and raw clip metrics originate from prior collaborative work. Jiaqi Li conducted the course analysis (paired evaluations, exact color centering, multi-scale tile-error and trajectory diagnostics, leakage sensitivity audit, standalone code package, and report). AI assistants (OpenAI Codex and Google Antigravity) assisted with literature search, code adaptation, analysis scripts, diagram authoring, editing, and LaTeX typesetting. The attention gate and VACE initialization modules adapt [Microsoft's Latent Spatial Memory (Mirage)](https://github.com/microsoft/LatentSpatialMemory/tree/b2cd7383140ca0e11cbb0bc9594a7c8286b6a427) under its MIT License ([model/LICENSE](model/LICENSE)).
