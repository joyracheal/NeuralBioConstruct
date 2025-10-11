"""
Purpose:
- Read nasa_experimental_data.csv and mars_environment.json (new industry schema)
- Accept either a single environment dict or a list of env dicts
- Extract standardized environmental fields needed by the model pipeline
- Cross-join organisms x environments and perform controlled augmentation
- Save processed arrays and normalization stats to data/processed/

Run:
    python create_data_files.py

"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import sys

RSEED = 42
np.random.seed(RSEED)

ROOT = Path(__file__).resolve().parents[0]
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

CSV_FILE = DATA_DIR / "nasa_experimental_data.csv"
ENV_FILE = DATA_DIR / "mars_environment.json"

# Configuration: how many augmentations per organism+env
AUG_PER_SAMPLE = 20
NOISE_SCALE = 0.02

# Feature contract (must match models/neural_optimizer.py)
GENE_FEATURES = [
    "has_pacC_C2437A","has_pacC_mutation","has_mrpA","has_nif_cluster","has_rbcL",
    "chitin_cell_wall","biomineralization_genes","calcium_binding_score"
]

# We will produce these env features (model expects these exact names)
ENV_FEATURES = [
    "CO2_ppm","temp_avg_c","radiation_mSv_per_day","microgravity_factor","regolith_iron_pct","dust_storm_frequency"
]

TARGETS = ["survival_rate","growth_rate_mm_day","CaCO3_production_mg","structure_strength_MPa","debris_integration"]

# ----------------------
# Helpers to read/validate input files
# ----------------------

def load_orgs(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Organism CSV not found at {csv_path}")
    df = pd.read_csv(csv_path)
    missing = set(GENE_FEATURES + TARGETS) - set(df.columns)
    if missing:
        raise ValueError(f"Organism CSV missing expected columns: {missing}")
    return df


def load_envs(env_path: Path):
    if not env_path.exists():
        raise FileNotFoundError(f"Environment JSON not found at {env_path}")
    with open(env_path, "r") as fh:
        data = json.load(fh)
    # Accept either a list of env dicts or a single env dict with top-level schema
    if isinstance(data, list):
        env_list = data
    elif isinstance(data, dict):
        # If top-level contains 'external_environment' -> treat as single complex profile
        if "external_environment" in data:
            env_list = [data]
        # else maybe user wrote a list-like dict: wrap
        else:
            env_list = [data]
    else:
        raise ValueError("mars_environment.json must be a JSON object or list of objects")
    return env_list


# ----------------------
# Map nested schema to flat env features
# ----------------------

def extract_env_features(env_obj: dict) -> dict:
    """Given one environment object (the full schema), extract the flat fields used by the model.

    Expected paths:
      env_obj['external_environment']['atmospheric']['CO2_percent'] -> CO2_ppm (approx)
      env_obj['external_environment']['temperature']['avg_celsius'] -> temp_avg_c
      env_obj['external_environment']['radiation']['avg_dose_mGy_day'] -> radiation_mSv_per_day
      For regolith iron percent use soil.composition.Fe2O3 (as proxy)
      microgravity_factor is derived from simulation_parameters.gravity_m_s2 (planet gravity relative to Earth ~3.71/9.81)
      dust storm frequency -> approximate from dust.abrasion_level or set default
    """
    out = {}
    # defensive get
    ext = env_obj.get("external_environment", env_obj)

    # CO2: convert percent -> ppm (percent * 10000)
    atm = ext.get("atmospheric", {})
    co2_pct = atm.get("CO2_percent")
    if co2_pct is None:
        raise KeyError("CO2_percent not found in environment atmospheric data")
    out["CO2_ppm"] = float(co2_pct * 10000.0)

    # temperature
    temp = ext.get("temperature", {})
    temp_avg = temp.get("avg_celsius") or temp.get("average_celsius")
    if temp_avg is None:
        raise KeyError("avg_celsius not found in environment temperature data")
    out["temp_avg_c"] = float(temp_avg)

    # radiation: use avg_dose_mGy_day (treat mGy ~= mSv here)
    rad = ext.get("radiation", {})
    rad_val = rad.get("avg_dose_mGy_day") or rad.get("average_dose_mGy_per_day") or rad.get("avg_dose_mGy_per_day")
    if rad_val is None:
        # fallback to a coarse mapping if only 'level' present
        level = rad.get("level", "high")
        rad_val = {"low": 0.1, "medium": 0.3, "high": 0.64}.get(level, 0.64)
    out["radiation_mSv_per_day"] = float(rad_val)

    # microgravity factor from simulation_parameters.gravity_m_s2
    sim = env_obj.get("simulation_parameters", {})
    g = sim.get("gravity_m_s2") or sim.get("gravity")
    if g is None:
        # if not present, fall back to planet Mars gravity
        g = 3.71
    out["microgravity_factor"] = float(g / 9.81)

    # regolith iron proxy: soil.composition.Fe2O3 percent
    soil = ext.get("soil", {})
    comp = soil.get("composition", {})
    fe_pct = comp.get("Fe2O3") or comp.get("FeO_percent") or comp.get("FeO")
    if fe_pct is None:
        fe_pct = 15.0  # reasonable default
    out["regolith_iron_pct"] = float(fe_pct)

    # dust storm frequency: derive a proxy from dust.abrasion_level or dust.tendency
    dust = ext.get("dust", {})
    abrasion = dust.get("abrasion_level", "severe")
    dust_map = {"low": 0.05, "medium": 0.2, "severe": 0.7}
    out["dust_storm_frequency"] = float(dust_map.get(abrasion, 0.7))

    return out


# ----------------------
# Augmentation: combine organisms x envs
# ----------------------

def build_augmented_df(org_df: pd.DataFrame, env_list: list, aug_per_sample=AUG_PER_SAMPLE, noise_scale=NOISE_SCALE):
    rows = []
    for _, row in org_df.iterrows():
        base = row.to_dict()
        for env_obj in env_list:
            env_flat = extract_env_features(env_obj)
            for _ in range(aug_per_sample):
                sample = base.copy()
                sample["env_name"] = env_obj.get("environment_profile", {}).get("id", env_obj.get("env_name", "mars_profile"))
                # attach env features with small multiplicative/additive noise
                sample["CO2_ppm"] = float(env_flat["CO2_ppm"] * np.random.normal(1.0, noise_scale))
                sample["temp_avg_c"] = float(env_flat["temp_avg_c"] + np.random.normal(0.0, max(0.5, abs(env_flat["temp_avg_c"] * 0.02))))
                sample["radiation_mSv_per_day"] = float(env_flat["radiation_mSv_per_day"] * np.random.normal(1.0, noise_scale))
                sample["microgravity_factor"] = float(max(0.0, env_flat["microgravity_factor"] + np.random.normal(0.0, 0.02)))
                sample["regolith_iron_pct"] = float(env_flat["regolith_iron_pct"] * np.random.normal(1.0, noise_scale))
                sample["dust_storm_frequency"] = float(max(0.0, env_flat["dust_storm_frequency"] + np.random.normal(0.0, 0.01)))
                rows.append(sample)
    return pd.DataFrame(rows)


# ----------------------
# Build arrays and standardize
# ----------------------

def build_arrays(df_aug: pd.DataFrame):
    Xg = df_aug[GENE_FEATURES].astype(float).values
    Xe = df_aug[["CO2_ppm","temp_avg_c","radiation_mSv_per_day","microgravity_factor","regolith_iron_pct","dust_storm_frequency"]].astype(float).values
    Y = df_aug[TARGETS].astype(float).values
    return Xg, Xe, Y


def standardize_and_save(Xg, Xe, Y):
    # compute stats and standardize
    gene_mean = Xg.mean(axis=0); gene_std = Xg.std(axis=0) + 1e-8
    env_mean = Xe.mean(axis=0); env_std = Xe.std(axis=0) + 1e-8
    targ_mean = Y.mean(axis=0); targ_std = Y.std(axis=0) + 1e-8

    Xg_s = (Xg - gene_mean) / gene_std
    Xe_s = (Xe - env_mean) / env_std
    Y_s = (Y - targ_mean) / targ_std

    np.savez_compressed(PROCESSED_DIR / "processed_dataset.npz",
                        Xg=Xg_s, Xe=Xe_s, Y=Y_s,
                        gene_means=gene_mean.tolist(), gene_stds=gene_std.tolist(),
                        env_means=env_mean.tolist(), env_stds=env_std.tolist(),
                        target_means=targ_mean.tolist(), target_stds=targ_std.tolist())

    norm_json = {
        "gene_means": gene_mean.tolist(), "gene_stds": gene_std.tolist(),
        "env_means": env_mean.tolist(), "env_stds": env_std.tolist(),
        "target_means": targ_mean.tolist(), "target_stds": targ_std.tolist()
    }
    (PROCESSED_DIR / "normalization.json").write_text(json.dumps(norm_json, indent=2))
    print("Wrote processed .npz and normalization.json to:", PROCESSED_DIR)


# ----------------------
# Main
# ----------------------

def main():
    print("Loading organism CSV from:", CSV_FILE)
    org_df = load_orgs(CSV_FILE)
    print("Loading environment JSON from:", ENV_FILE)
    env_list = load_envs(ENV_FILE)
    print(f"Found {len(env_list)} environment profiles. Building augmented dataset...")
    df_aug = build_augmented_df(org_df, env_list, AUG_PER_SAMPLE, NOISE_SCALE)
    print("Augmented dataset size:", df_aug.shape)
    # save expanded dataframe for debugging / inspectors
    (PROCESSED_DIR / "expanded_dataframe.csv").write_text(df_aug.to_csv(index=False))
    Xg, Xe, Y = build_arrays(df_aug)
    standardize_and_save(Xg, Xe, Y)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("Error during data processing:", str(e))
        raise
