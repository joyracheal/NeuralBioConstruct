"""

CLI training and demo runner for NeuralBioConstruct.

Features:
- Loads processed dataset from data/processed/processed_dataset.npz
- Writes a default config to configs/train_config.yaml if none exists
- Trains using k-fold CV with early stopping, saves best model per fold
- Optionally runs optimization demo (CRISPR simulations) for top organisms

Usage examples:
  python train.py --mode train --config configs/train_config.yaml
  python train.py --mode demo --config configs/train_config.yaml

"""

import argparse
import os
import json
from pathlib import Path
from copy import deepcopy
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

# local imports (assumes repo structure)
from models.neural_optimizer import MarsHabitatRegressor, train_epoch, validate_epoch, DEVICE, TARGETS, evaluate_edit_mc

# ----------------------
# Default config YAML (written if no config found)
# ----------------------
DEFAULT_CONFIG = {
    "data": {
        "processed_npz": "data/processed/processed_dataset.npz"
    },
    "training": {
        "k_folds": 5,
        "batch_size": 32,
        "epochs": 200,
        "patience": 20,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "augment_factor": 20
    },
    "model": {
        "embed_dim": 48,
        "n_heads": 4,
        "ff_hidden": 128,
        "dropout": 0.2
    },
    "saving": {
        "models_dir": "models/saved_models",
        "results_dir": "results"
    },
    "demo": {
        "mc_samples": 40,
        "edits": [
            {"biomineralization_genes": {"mult": 1.25}},
            {"biomineralization_genes": {"mult": 1.5}},
            {"has_pacC_mutation": "toggle"}
        ]
    }
}


# ----------------------
# utility: ensure paths
# ----------------------
ROOT = Path(__file__).resolve().parents[0]
CONFIG_DIR = ROOT / "configs"
CONFIG_DIR.mkdir(parents=True, exist_ok=True)

MODELS_DIR = ROOT / "models" / "saved_models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ----------------------
# Simple dataset wrapper (reads processed npz)
# ----------------------
class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, Xg, Xe, Y):
        self.Xg = torch.tensor(Xg, dtype=torch.float32)
        self.Xe = torch.tensor(Xe, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)
    def __len__(self):
        return self.Xg.shape[0]
    def __getitem__(self, idx):
        return self.Xg[idx], self.Xe[idx], self.Y[idx]


# ----------------------
# helper: load processed data
# ----------------------
def load_processed_npz(path: str):
    npz = np.load(path, allow_pickle=True)
    Xg = npz["Xg"]
    Xe = npz["Xe"]
    Y = npz["Y"]
    meta = {k: npz[k].tolist() for k in npz.files if k not in ("Xg","Xe","Y")}
    return Xg, Xe, Y, meta


# ----------------------
# training orchestration
# ----------------------
from sklearn.model_selection import KFold

def run_training(cfg):
    # load data
    Xg, Xe, Y, meta = load_processed_npz(cfg["data"]["processed_npz"])

    k = cfg["training"]["k_folds"]
    batch_size = cfg["training"]["batch_size"]
    epochs = cfg["training"]["epochs"]
    patience = cfg["training"]["patience"]
    lr = cfg["training"]["lr"]
    weight_decay = cfg["training"]["weight_decay"]

    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    fold = 0
    all_fold_metrics = []

    for train_idx, val_idx in kf.split(range(Xg.shape[0])):
        fold += 1
        print(f"Starting fold {fold}/{k}")
        Xg_train, Xe_train, Y_train = Xg[train_idx], Xe[train_idx], Y[train_idx]
        Xg_val, Xe_val, Y_val = Xg[val_idx], Xe[val_idx], Y[val_idx]

        train_ds = SimpleDataset(Xg_train, Xe_train, Y_train)
        val_ds = SimpleDataset(Xg_val, Xe_val, Y_val)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        model = MarsHabitatRegressor(n_genes=Xg.shape[1], n_env=Xe.shape[1],
                                     embed_dim=cfg["model"]["embed_dim"],
                                     n_heads=cfg["model"]["n_heads"],
                                     ff_hidden=cfg["model"]["ff_hidden"],
                                     dropout=cfg["model"]["dropout"]).to(DEVICE)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=8)

        best_val = float('inf')
        best_state = None
        patience_ctr = 0

        for epoch in range(1, epochs+1):
            t0 = time.time()
            train_loss = train_epoch(model, train_loader, optimizer)
            val_res = validate_epoch(model, val_loader)
            if val_res is None:
                print("No validation data? Skipping")
                break
            val_loss, preds_mean, preds_var, y_std = val_res
            scheduler.step(val_loss)
            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_state = deepcopy(model.state_dict())
                patience_ctr = 0
            else:
                patience_ctr += 1

            if epoch % 10 == 0 or epoch == 1:
                print(f"Epoch {epoch} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | time={time.time()-t0:.1f}s")

            if patience_ctr >= patience:
                print(f"Early stopping at epoch {epoch} (patience={patience})")
                break

        # save best model for fold
        fold_model_path = MODELS_DIR / f"best_model_fold{fold}.pth"
        torch.save(best_state, fold_model_path)
        print(f"Saved fold {fold} best model to {fold_model_path}")

        # compute simple RMSE per target (preds_mean is standardized) -> convert using meta if available
        target_means = np.array(meta.get("target_means", [0]*Y.shape[1]))
        target_stds = np.array(meta.get("target_stds", [1]*Y.shape[1]))
        preds_real = preds_mean * target_stds + target_means
        y_real = y_std * target_stds + target_means
        rmses = np.sqrt(((preds_real - y_real)**2).mean(axis=0))
        fold_metrics = dict(zip(TARGETS, [float(r) for r in rmses]))
        all_fold_metrics.append(fold_metrics)
        print(json.dumps({"fold": fold, "rmses": fold_metrics}, indent=2))

    # aggregate folds
    agg = {t: float(np.mean([fm[t] for fm in all_fold_metrics])) for t in TARGETS}
    results_path = Path(cfg["saving"]["results_dir"]) / "performance_metrics.json"
    Path(cfg["saving"]["results_dir"]).mkdir(parents=True, exist_ok=True)
    (Path(cfg["saving"]["results_dir"]) / "fold_metrics.json").write_text(json.dumps(all_fold_metrics, indent=2))
    (Path(cfg["saving"]["results_dir"]) / "agg_metrics.json").write_text(json.dumps(agg, indent=2))
    print("K-Fold training complete. Aggregated RMSE:", agg)
    return agg


# ----------------------
# demo: evaluate edits on a single sample (first sample by default)
# ----------------------
def run_demo(cfg):
    # load data and metadata
    Xg, Xe, Y, meta = load_processed_npz(cfg["data"]["processed_npz"])
    gene_means = meta.get("gene_means")
    gene_stds = meta.get("gene_stds")
    target_means = meta.get("target_means")
    target_stds = meta.get("target_stds")

    # load a saved model (we pick fold 1 model)
    mpath = Path(cfg["saving"]["models_dir"]) / "best_model_fold1.pth"
    if not mpath.exists():
        print(f"Model {mpath} not found. Train first or change path in config.")
        return
    model = MarsHabitatRegressor(n_genes=Xg.shape[1], n_env=Xe.shape[1],
                                 embed_dim=cfg["model"]["embed_dim"],
                                 n_heads=cfg["model"]["n_heads"],
                                 ff_hidden=cfg["model"]["ff_hidden"],
                                 dropout=cfg["model"]["dropout"]).to(DEVICE)
    model.load_state_dict(torch.load(mpath, map_location=DEVICE))

    # pick first sample as base
    idx = 0
    gene_vec_std = Xg[idx]
    env_vec_std = Xe[idx]

    results = {}
    for edit in cfg["demo"]["edits"]:
        res = evaluate_edit_mc(model, gene_vec_std, env_vec_std, edit, gene_means, gene_stds, target_means, target_stds, mc_samples=cfg["demo"]["mc_samples"]) 
        results[str(edit)] = res

    out_path = Path(cfg["saving"]["results_dir"]) / "demo_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Demo results written to {out_path}")


# ----------------------
# CLI handling
# ----------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(CONFIG_DIR / "train_config.yaml"), help="Path to JSON config (YAML optional)")
    parser.add_argument("--mode", choices=["train","demo"], default="train")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        # write default as JSON for simplicity
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(json.dumps(DEFAULT_CONFIG, indent=2))
        print(f"Wrote default config to {cfg_path}. Edit it and re-run.")

    cfg = json.loads(cfg_path.read_text())

    if args.mode == "train":
        run_training(cfg)
    elif args.mode == "demo":
        run_demo(cfg)

    print("Done.")
