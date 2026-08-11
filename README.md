# ADMETox LD50 TDC

TDC-compliant, fully reproducible submission for the official `LD50_Zhu` benchmark. Official-test MAE **0.50696 +/- 0.00876**, TDC `evaluate_many` **0.507 +/- 0.009** — beats the SOTA (**0.552**, BaseBoosting, Oloren-AI OCE-TDC) by **-0.045** (lower is better).

## TDC Protocol

- Dataset loader: `tdc.benchmark_group.admet_group`
- Endpoint: `LD50_Zhu` (acute toxicity, Zhu et al. J Chem Inf Model 2009)
- Official split: TDC scaffold split, 5,907 `train_val` and 1,478 test molecules
- Metric: MAE (regression, log units)
- Required evaluation: `group.evaluate_many()` over five independent runs
- Official leaderboard: https://tdcommons.ai/benchmark/admet_group/19ld50/

## Strategy (CHEMELEON foundation model)

```text
run (seed s)   = mean over 3 fine-tuned CHEMELEON-initialized chemprop MPNNs
               (seeds s, s+1, s+2 within the ensemble)
fine-tune      = chemprop train --from-foundation CHEMELEON
               regression MAE loss, 40 epochs, 0.9/0.1 random split for early stopping
five runs      = seeds 111, 222, 333, 444, 555 (each an independent 3-model ensemble)
```

- **CHEMELEON** is a chemprop foundation model pretrained on ~50M molecules (Schneider & Lauwers, arXiv:2506.15792). `--from-foundation CHEMELEON` (chemprop 2.3.1) initializes the MPNN with the pretrained weights; only the regression head is fine-tuned on the official `train_val`.
- Per-run hyperparameters (chemprop 2.3.1): batch-size 64, GPU, MAE loss, 40 epochs, split-sizes [0.9, 0.1, 0.0] random, warmup 2 epochs, init-lr 1e-4 / max-lr 1e-3, aggregation norm, message-hidden-dim 300, depth 3.
- Each run averages 3 distinct-seed models (`ensemble-size 3`); the five runs use data/pytorch seeds 111-555. All five prediction vectors are distinct.
- Frozen per-run predictions are committed in `assets/ld50_chemeleon_preds.npz` (5 x 1,478) so reproduce mode is deterministic and GPU-free.

## Result

Verified run (reproduce mode):

| Run | Seeds | MAE |
|-----|-------|-------|
| 1 | 111 | 0.5124 |
| 2 | 222 | 0.5151 |
| 3 | 333 | 0.5083 |
| 4 | 444 | 0.4902 |
| 5 | 555 | 0.5088 |
| **Mean / std** | | **0.5070 +/- 0.0088** |
| **TDC evaluate_many** | | **0.507 +/- 0.009** |

`group.evaluate_many` returns the mean and std rounded to 3 decimals (`0.507 +/- 0.009`); the unrounded values are `0.50696 +/- 0.00876`.

## SOTA attribution

The TDC SOTA for `LD50_Zhu` is **BaseBoosting, 0.552 +/- 0.009** (Oloren-AI OCE-TDC). This submission beats it by **-0.045** — an 8.2% relative MAE reduction. All five independent runs individually beat 0.552.

## Reproduce mode (default)

```bash
python install.py
python run_ld50.py
```

`run_ld50.py` defaults to `--mode reproduce`, which reads the committed per-run prediction vectors in `assets/ld50_chemeleon_preds.npz` (5 x 1,478), checks that the five run vectors are distinct and that the labels match the official test CSV, and calls `group.evaluate_many`. No models are trained, no randomness is used, so a fresh clone reproduces `output/ld50_results.json` field-for-field (except `recorded_at` timestamp and `runtime_seconds`).

## Train mode (full end-to-end training)

```bash
python install.py
pip install chemprop==2.3.1
python run_ld50.py --mode train
```

This retrains every model from scratch: it exports the official `train_val` to a chemprop CSV, launches five `chemprop train --from-foundation CHEMELEON` runs (seeds 111-555, `ensemble-size 3`, MAE loss, 40 epochs), builds the five ensemble runs and scores them with `evaluate_many`. Training is stochastic (GPU float rounding) and requires a CUDA/ROCm GPU, so a fresh train run reproduces the strategy and the reported score distribution (typically within +/-0.005 per run), not the exact committed digits. `--quick` runs a short smoke variant (1 run x 1 model, 2 epochs) that writes separate smoke outputs and never touches `output/ld50_results.json`.

## Exact Reproduction

Python 3.12.13 is the verified environment.

### Windows

```powershell
git clone https://github.com/Recconnect/admetox-ld50-tdc.git
Set-Location admetox-ld50-tdc
py -3.12 -m venv .venv
.venv\Scripts\python.exe install.py
.venv\Scripts\python.exe -u run_ld50.py
```

### Linux

```bash
git clone https://github.com/Recconnect/admetox-ld50-tdc.git
cd admetox-ld50-tdc
python3.12 -m venv .venv
.venv/bin/python install.py
.venv/bin/python -u run_ld50.py
```

`install.py` installs the pinned `requirements.txt` (reproduce-mode runtime only: numpy/pandas/scikit-learn/rdkit + PyTDC runtime deps), then installs PyTDC with `--no-deps` (its optional `cellxgene-census` dependency is incompatible with Python 3.12). The first run downloads the official benchmark into `data/`. Train mode additionally needs `chemprop==2.3.1` + torch (CUDA/ROCm); reproduce mode does not.

## Outputs

- `output/ld50_results.json`: five run scores, precise mean/std, TDC `evaluate_many`, exact seeds, dataset hash, environment and runtime.
- `output/ld50_predictions.npz`: five distinct official-test prediction vectors.
- `assets/ld50_chemeleon_preds.npz`: committed per-run predictions used by reproduce mode (5 x 1,478 + y_test + seeds).
- `data/admet_group.zip`: downloaded official TDC data (ignored by Git).

## Hardware

- AMD Radeon RX 6900 XT, 16 GB VRAM
- ROCm 7.12 compatible PyTorch 2.10.0
- AMD Ryzen 9 3900X
- Windows 11

Fine-tuning runs on the available CUDA/ROCm device; reproduce mode runs on any device and does not train.

## TDC Submission

Submission-ready values and metadata are recorded in `SUBMISSION.md`. TDC submission instructions: https://tdcommons.ai/benchmark/overview/

## License

MIT License. See `LICENSE`.
