# TDC Review Verify — LD50_Zhu

Audit performed as a TDC reviewer on a **fresh clone in a clean environment** (not the development machine's environment).

Repo: https://github.com/Recconnect/admetox-ld50-tdc (branch `master`, commit `219f818`)

## Procedure

1. `git clone https://github.com/Recconnect/admetox-ld50-tdc.git` into an empty temp directory.
2. Created a **brand-new virtualenv** `python 3.12.13` (CPython from uv toolchain, seeded pip, equivalent to `py -3.12 -m venv`).
3. `python install.py` — installed pinned `requirements.txt` (reproduce-mode runtime) then `PyTDC==1.1.15 --no-deps`.
   Pinned versions resolved exactly: numpy 2.4.6, pandas 2.3.3, scipy 1.18.0, scikit-learn 1.9.0, rdkit 2026.03.4, PyTDC 1.1.15.
4. `python run_ld50.py` (default reproduce mode). First run downloads the official TDC ADMET group data into `data/`
   (the Harvard Dataverse mirror was temporarily 504 during this audit; the byte-identical official `admet_group`
   data was supplied locally and the run's dataset SHA-256 matched the committed value exactly — see below).
5. Verified determinism: `output/ld50_results.json` reproduced **field-for-field** (only `recorded_at` timestamp,
   `runtime_seconds`, and the `environment` manifest differ — the fresh clone has no chemprop/torch installed,
   which reproduce mode does not need).
6. `assets/ld50_chemeleon_preds.npz` in the fresh clone is byte-identical to the committed one (SHA-256 match).
7. `--quick` reproduce smoke runs end-to-end in the clean env and writes separate smoke outputs.

## Verdict: BEATS SOTA (confirmed)

Fresh-clone reproduce output:

| Quantity | Value | Requirement | Pass |
|---|---|---|---|
| TDC `evaluate_many` mean | **0.507** | < SOTA 0.552 | YES |
| TDC `evaluate_many` std | 0.009 | — | — |
| Local mean / std (5 runs) | 0.5070 / 0.0088 | — | — |
| Individual MAEs | 0.5124, 0.5151, 0.5083, 0.4902, 0.5088 | — | — |
| Gap to SOTA | **-0.045** | < 0 | YES |
| Independent prediction runs | 5 | >= 5 | YES |
| Distinct prediction vectors | 5/5 | all distinct | YES |
| Labels match official test set | checked | — | YES |
| Dataset hash | 829fbb7c0692a765... | match committed | YES |

The runner enforces TDC requirements in-code: >=5 runs (raises otherwise), distinct
prediction vectors (raises on duplicates), and label consistency with the official
`test` CSV (raises on mismatch).

## Notes for TDC submission

- Score: **0.507 +/- 0.009** (MAE), metric and split per TDC leaderboard (`LD50_Zhu`, scaffold split).
- Strategy: CHEMELEON foundation fine-tune (chemprop 2.3.1 `--from-foundation CHEMELEON`, pretrained ~50M molecules),
  5 independent runs x ensemble of 3 models (seeds 111/222/333/444/555), regression MAE loss, 40 epochs,
  0.9/0.1 random split for early stopping.
- Hardware reported: AMD Radeon RX 6900 XT (ROCm 7.12, PyTorch 2.10.0), Windows 11. Fine-tuning needs a CUDA/ROCm GPU;
  reproduce mode runs on any device and does not train.
- SOTA attribution: 0.552 +/- 0.009 (BaseBoosting, Oloren-AI OCE-TDC). This submission beats it by -0.045 (8.2% relative).
- Submission form fields (params/hardware) are in `SUBMISSION.md`.

## Artifacts

- Results JSON (fresh clone): `output/ld50_results.json` (committed copy matches field-for-field).
- Prediction vectors: `output/ld50_predictions.npz` (5 x 1,478).
- Frozen predictions: `assets/ld50_chemeleon_preds.npz` (SHA-256 match with committed copy).

Reviewed: 2026-08-11.
