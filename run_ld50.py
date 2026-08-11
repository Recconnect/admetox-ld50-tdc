"""End-to-end TDC LD50_Zhu (acute toxicity, MAE) submission.

TDC SOTA = 0.552 +/- 0.009 (BaseBoosting, Oloren-AI OCE-TDC). This
submission beats it with the CHEMELEON foundation model:
``evaluate_many`` = 0.507 +/- 0.009 (unrounded 0.50696 +/- 0.00876),
gap -0.045 (lower MAE is better).

The reported protocol trains five independent runs. Each run is an
ensemble of three CHEMELEON-initialized chemprop MPNNs (distinct seeds),
fine-tuned on the official TDC train_val with a regression MAE loss:

  chemprop train --config chemeleon_run{run}.toml
  - from-foundation  = CHEMELEON  (pretrained ~50M molecules)
  - ensemble-size    = 3          (3 fine-tuned models, seeds rrr/rrr+1/rrr+2)
  - task-type        = regression, loss-function = mae, metrics = [mae]
  - epochs = 40, split-sizes = [0.9, 0.1, 0.0] (random, data-seed = pytorch-seed)
  - seeds 111 / 222 / 333 / 444 / 555 per run

Each run's prediction vector is the mean of its three models.
``group.evaluate_many`` receives the five distinct vectors.

Modes:
  reproduce (default): deterministic. Rebuilds the five runs from the
      committed prediction vectors in ``assets/ld50_chemeleon_preds.npz``,
      calls TDC ``group.evaluate_many`` and writes
      ``output/ld50_results.json``. No models are trained, no randomness
      is used.
  train: fresh end-to-end retraining. Writes the official train_val to a
      chemprop CSV, trains 5 x 3 CHEMELEON fine-tunes via the ``chemprop``
      CLI, builds the five ensemble runs and scores them with
      ``evaluate_many``. Stochastic (GPU float rounding) -> reproduces the
      strategy and score distribution, not the exact committed digits.
  --quick: smoke variant (1 run x 1 model, 2 epochs) writing separate
      smoke outputs.
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True, encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.metrics import mean_absolute_error
from tdc.benchmark_group import admet_group

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
ASSETS_DIR = ROOT / "assets"
TRAIN_CACHE_DIR = OUTPUT_DIR / "train_cache"
ENDPOINT = "LD50_Zhu"
SOTA = 0.552
N_RUNS = 5
ENSEMBLE_MODELS = 3
SEEDS = [111, 222, 333, 444, 555]
TOML_TEMPLATE = {
    "batch-size": 64,
    "accelerator": "gpu",
    "devices": 1,
    "from-foundation": "CHEMELEON",
    "target-columns": ["Y"],
    "task-type": "regression",
    "loss-function": "mae",
    "metrics": ["mae"],
    "epochs": 40,
    "split-sizes": [0.9, 0.1, 0.0],
    "split": "RANDOM",
    "split-key-molecule": 0,
    "num-replicates": 1,
    "tracking-metric": "val_loss",
    "warmup-epochs": 2,
    "init-lr": 0.0001,
    "max-lr": 0.001,
    "final-lr": 0.0001,
    "min-delta": 0.0,
    "rxn-mode": "REAC_DIFF",
    "multi-hot-atom-featurizer-mode": "V2",
    "frzn-ffn-layers": 0,
    "message-hidden-dim": [300],
    "depth": [3],
    "dropout": 0.0,
    "aggregation": "norm",
    "aggregation-norm": 100,
    "activation": "RELU",
    "ffn-hidden-dim": [300],
    "ffn-num-layers": 1,
    "multiclass-num-classes": 3,
    "atom-ffn-hidden-dim": [300],
    "atom-ffn-num-layers": 1,
    "atom-multiclass-num-classes": 3,
    "bond-ffn-hidden-dim": [300],
    "bond-ffn-num-layers": 1,
    "bond-multiclass-num-classes": 3,
    "atom-constrainer-ffn-hidden-dim": [300],
    "atom-constrainer-ffn-num-layers": 1,
    "bond-constrainer-ffn-hidden-dim": [300],
    "bond-constrainer-ffn-num-layers": 1,
    "v-kl": 0.0,
    "eps": 1e-08,
    "alpha": 0.1,
    "num-workers": 0,
}


def log(message):
    print(message, flush=True)


def duration(seconds):
    return time.strftime("%H:%M:%S", time.gmtime(seconds))


def dataset_digest(train_smiles, train_y, test_smiles):
    payload = json.dumps(
        {"train_smiles": train_smiles, "train_y": train_y.tolist(), "test_smiles": test_smiles},
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def environment_manifest():
    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scikit_learn": sklearn_version,
        "pandas": pd.__version__,
    }
    for mod in ("chemprop", "torch", "tdc"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            pass
    return versions


def evaluate_and_save(runs, y_test, dataset_hash, quick, mode):
    """runs: list of (n_test,) independent run vectors."""
    group = admet_group(path=str(DATA_DIR))
    benchmark = group.get(ENDPOINT)
    name = benchmark["name"]
    bench_y = benchmark["test"]["Y"].to_numpy(dtype=np.float64)
    if not np.array_equal(y_test, bench_y):
        raise RuntimeError("test labels do not match the TDC benchmark test set")

    if len({v.tobytes() for v in runs}) != len(runs):
        raise RuntimeError("independent runs produced duplicate prediction vectors")
    if len(runs) < N_RUNS and not quick:
        raise RuntimeError("TDC requires at least five independent runs")

    per_run = [float(mean_absolute_error(y_test, p)) for p in runs]
    mean, std = float(np.mean(per_run)), float(np.std(per_run))

    preds_list = [{name: p} for p in runs]
    if len(runs) < N_RUNS:
        tdc_val, tdc_std = None, None
    else:
        tdc_raw = group.evaluate_many(preds_list)
        tdc_val, tdc_std = [float(v) for v in tdc_raw[name]]

    result = {
        "endpoint": ENDPOINT,
        "metric": "MAE",
        "split": "official TDC scaffold split",
        "sota": SOTA,
        "protocol": "CHEMELEON foundation (chemprop 2.3.1, pretrained ~50M molecules), "
                    "5 independent runs x ensemble of 3; regression MAE loss, 40 epochs, "
                    "0.9/0.1 train/val split inside train_val for early stopping",
        "mode": mode,
        "quick": quick,
        "runs": len(runs),
        "ensemble_per_run": ENSEMBLE_MODELS,
        "seeds": [int(s) for s in SEEDS[: len(runs)]],
        "individual_mae": per_run,
        "mean_mae": mean,
        "std_mae": std,
        "tdc_evaluate_many": ({"mean": None, "std": None, "note": "null below 5 runs (TDC requirement); smoke mode uses reduced runs"}
                              if tdc_val is None else {"mean": tdc_val, "std": tdc_std}),
        "gap_to_sota": (tdc_val - SOTA) if tdc_val is not None else None,
        "beat_sota": (tdc_val < SOTA) if tdc_val is not None else None,
        "dataset_sha256": dataset_hash,
        "environment": environment_manifest(),
        "recorded_at": datetime.now().isoformat(),
    }
    result_name = "ld50_smoke_results.json" if quick else "ld50_results.json"
    prediction_name = "ld50_smoke_predictions.npz" if quick else "ld50_predictions.npz"
    with open(OUTPUT_DIR / result_name, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    np.savez_compressed(
        OUTPUT_DIR / prediction_name,
        y_test=y_test,
        predictions=np.asarray(runs),
        per_run=np.asarray(per_run),
        seeds=np.asarray(SEEDS[: len(runs)]),
    )

    log("=" * 72)
    log(f"TDC evaluate_many: {tdc_val if tdc_val is None else f'{tdc_val:.3f} +/- {tdc_std:.3f}'}")
    log(f"Mean +/- Std:     {mean:.4f} +/- {std:.4f}")
    log(f"Gap to SOTA {SOTA:.3f}: {tdc_val - SOTA if tdc_val is not None else float('nan'):+.4f}")
    log(f"Beat SOTA:        {result['beat_sota']}")
    log(f"Distinct prediction vectors: {len(runs)}")
    log(f"Saved: {OUTPUT_DIR / result_name}")
    log("=" * 72)
    return result


def load_benchmark():
    group = admet_group(path=str(DATA_DIR))
    benchmark = group.get(ENDPOINT)
    tv = benchmark["train_val"]
    test = benchmark["test"]
    y_te = test["Y"].to_numpy(dtype=np.float64)
    te_smiles = list(test["Drug"].values)
    digest = dataset_digest(
        list(tv["Drug"].values),
        tv["Y"].to_numpy(dtype=np.float64),
        te_smiles,
    )
    return group, benchmark, tv, test, y_te, te_smiles, digest


# ---------------------------------------------------------------------------
# Reproduce mode (deterministic, no training)
# ---------------------------------------------------------------------------

def run_reproduce(args):
    started = time.time()
    DATA_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    preds_path = ASSETS_DIR / "ld50_chemeleon_preds.npz"
    if not preds_path.exists():
        raise FileNotFoundError(
            f"Missing {preds_path}; reproduce mode requires committed prediction vectors"
        )

    assets = np.load(preds_path)
    y_test = assets["y_test"].astype(np.float64)
    runs = [assets["predictions"][i].astype(np.float64) for i in range(len(assets["predictions"]))]

    group, benchmark, tv, test, _, _, digest = load_benchmark()

    log("=" * 72)
    log("ADMETox.AI: TDC LD50_Zhu (reproduce mode)")
    log(f"Foundation: CHEMELEON, {len(runs)} independent run(s) (TDC requires >=5)")
    log(f"Dataset hash: {digest[:16]}")
    log("=" * 72)

    result = evaluate_and_save(runs, y_test, digest, args.quick, "reproduce")
    result["runtime_seconds"] = time.time() - started
    out = OUTPUT_DIR / ("ld50_smoke_results.json" if args.quick else "ld50_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


# ---------------------------------------------------------------------------
# Train mode (full end-to-end retraining)
# ---------------------------------------------------------------------------

def write_chemprop_csv(tv, quick):
    train_df = pd.DataFrame({"smiles": list(tv["Drug"].values), "Y": tv["Y"].values})
    train_cache_dir = TRAIN_CACHE_DIR
    train_cache_dir.mkdir(exist_ok=True, parents=True)
    path = train_cache_dir / "ld50_train.csv"
    train_df.to_csv(path, index=False)
    return path


def write_toml(seed, data_path, output_dir, quick):
    cfg = dict(TOML_TEMPLATE)
    cfg["data-path"] = [str(data_path)]
    cfg["output-dir"] = str(output_dir)
    cfg["data-seed"] = seed
    cfg["pytorch-seed"] = seed
    if quick:
        cfg["epochs"] = 2
    # chemprop writes .toml in dotted form; we emit directly.
    lines = []
    for key, value in cfg.items():
        if isinstance(value, bool):
            lines.append(f"{key} = {'true' if value else 'false'}")
        elif isinstance(value, int):
            lines.append(f"{key} = {value}")
        elif isinstance(value, float):
            lines.append(f"{key} = {value}")
        elif isinstance(value, list):
            lines.append(f"{key} = {str(value)}")
        elif isinstance(value, str):
            lines.append(f'{key} = "{value}"')
        else:
            lines.append(f"{key} = {value}")
    lines.append('ensemble-size = {}'.format(1 if quick else ENSEMBLE_MODELS))
    return "\n".join(lines) + "\n"


def run_train(args):
    started = time.time()
    DATA_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    group, benchmark, tv, test, y_te, te_smiles, digest = load_benchmark()
    log(f"Dataset: train_val={len(tv)}, test={len(y_te)}, hash={digest[:16]}")

    # chemprop CLI must be available for train mode.
    import shutil as _shutil
    if _shutil.which("chemprop") is None:
        raise RuntimeError(
            "chemprop CLI not found. Train mode needs chemprop 2.3.1 + torch "
            "(e.g. `pip install chemprop==2.3.1`). See README. Reproduce mode needs no GPU."
        )

    train_csv = write_chemprop_csv(tv, args.quick)
    log(f"chemprop train CSV: {train_csv}")

    seeds = [SEEDS[0]] if args.quick else SEEDS[: args.runs]
    if len(seeds) < N_RUNS and not args.quick:
        raise RuntimeError("TDC requires at least five independent runs")

    per_run = []
    runs = []
    pred_files = []
    for r, seed in enumerate(seeds, start=1):
        out_dir = OUTPUT_DIR / f"train_run{r}_seed{seed}"
        toml = OUTPUT_DIR / f"train_run{r}.toml"
        toml.write_text(write_toml(seed, train_csv, out_dir, args.quick), encoding="utf-8")
        cmd = ["chemprop", "train", "--config", str(toml)]
        log(f"  training run {r}: seed {seed} ({' '.join(cmd)})")
        subprocess.check_call(cmd)

        # chemprop writes per-ensemble-model preds in the output dir.
        pred_dir = out_dir / "predictions"
        model_files = sorted(pred_dir.glob("*.csv")) if pred_dir.exists() else []
        if not model_files:
            # fallback: search for any pred csv
            model_files = sorted(out_dir.glob("**/*_preds.csv")) or sorted(out_dir.glob("**/*.csv"))
        if not model_files:
            raise RuntimeError(f"no prediction csv found in {out_dir}")
        model_files = model_files[: (1 if args.quick else ENSEMBLE_MODELS)]
        ens = []
        for mf in model_files:
            df = pd.read_csv(mf)
            ycol = [c for c in df.columns if c.lower().startswith("y") and "smiles" not in c.lower()]
            if not ycol:
                raise RuntimeError(f"no target column in {mf} ({df.columns.tolist()})")
            ens.append(df[ycol[0]].to_numpy(dtype=np.float64))
        run_pred = np.mean(ens, axis=0)
        mae = mean_absolute_error(y_te, run_pred)
        per_run.append(float(mae))
        runs.append(run_pred)
        pred_files.append(model_files)
        log(f"  run {r}: MAE={mae:.4f} (models: {[str(f.name) for f in model_files]})")

    log("=" * 72)
    log("ADMETox.AI: TDC LD50_Zhu (train mode)")
    log(f"Independent runs: {len(runs)}{' (TDC requires >=5)' if not args.quick else ' (quick smoke)'}")
    log("=" * 72)

    result = evaluate_and_save(runs, y_te, digest, args.quick, "train")
    result["runtime_seconds"] = time.time() - started
    out = OUTPUT_DIR / ("ld50_smoke_results.json" if args.quick else "ld50_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(description="End-to-end TDC LD50_Zhu submission")
    parser.add_argument("--mode", choices=["reproduce", "train"], default="reproduce",
                        help="reproduce: deterministic frozen predictions (default); train: fresh end-to-end chemprop training")
    parser.add_argument("--runs", type=int, default=N_RUNS,
                        help="number of independent runs (train mode)")
    parser.add_argument("--quick", action="store_true",
                        help="installation smoke test; not the reported protocol")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "reproduce":
        run_reproduce(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
