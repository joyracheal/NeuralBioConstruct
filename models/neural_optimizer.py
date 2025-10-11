"""
Neural optimizer module for NeuralBioConstruct.
Contains:
- MarsHabitatRegressor: compact transformer-like regressor with heteroscedastic heads
- train / validate utilities
- simulate_crispr_edit: apply design-space edits to gene vectors
- evaluate_edits_with_uncertainty: get mean +/- CI via MC-dropout
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy

# Targets (same ordering as data processing)
TARGETS = ["survival_rate","growth_rate_mm_day","CaCO3_production_mg","structure_strength_MPa","debris_integration"]

# Hardware Device configuration
torch.set_num_threads(4)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"using device:{DEVICE}")

def positive_output(x):
    return F.softplus(x)

class MarsHabitatRegressor(nn.Module):
    def __init__(self, n_genes:int, n_env:int, embed_dim=48, n_heads=4, ff_hidden=128, dropout=0.2):
        super().__init__()
        self.n_genes = n_genes
        self.n_env = n_env
        self.seq_len = n_genes + n_env
        self.embed_dim = embed_dim

        self.tokenizer = nn.Linear(1, embed_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, self.seq_len, embed_dim) * 0.01)

        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=n_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(nn.Linear(embed_dim, ff_hidden), nn.GELU(), nn.Linear(ff_hidden, embed_dim))
        self.ln2 = nn.LayerNorm(embed_dim)

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)

        # heads output (mean, logvar) for each standardized target dimension
        self.heads = nn.ModuleDict({t: nn.Linear(embed_dim, 2) for t in TARGETS})

    def forward(self, gene_vec, env_vec):
        # gene_vec: [B, n_genes], env_vec: [B, n_env]
        x = torch.cat([gene_vec, env_vec], dim=1).unsqueeze(-1)          # [B, seq_len, 1]
        tokens = self.tokenizer(x)                                      # [B, seq_len, embed_dim]
        tokens = tokens + self.pos_emb

        attn_out, _ = self.attn(tokens, tokens, tokens)
        tokens = self.ln1(tokens + self.dropout(attn_out))
        ff_out = self.ff(tokens)
        tokens = self.ln2(tokens + self.dropout(ff_out))

        pooled = self.pool(tokens.transpose(1, 2)).squeeze(-1)          # [B, embed_dim]

        out = {}
        for k, h in self.heads.items():
            raw = h(pooled)
            mean = raw[:, 0]
            logvar = raw[:, 1]
            out[k] = (mean, logvar)
        return out

# Heteroscedastic NLL (on standardized scale)
def hetero_nll(y_true, y_pred_mean, y_pred_logvar):
    inv_var = torch.exp(-y_pred_logvar)
    negloglik = 0.5 * (inv_var * (y_true - y_pred_mean)**2 + y_pred_logvar + math.log(2*math.pi))
    return negloglik.mean()

def multitask_loss(y_true, outputs):
    losses = []
    for i, t in enumerate(TARGETS):
        mean, logvar = outputs[t]
        losses.append(hetero_nll(y_true[:, i], mean, logvar))
    return torch.stack(losses).mean()

# Training & validation loops (single epoch each)
def train_epoch(model, loader, optimizer, clip=5.0):
    model.train()
    total_loss = 0.0
    count = 0
    for Xg, Xe, Y in loader:
        Xg = Xg.to(DEVICE); Xe = Xe.to(DEVICE); Y = Y.to(DEVICE)
        optimizer.zero_grad()
        out = model(Xg, Xe)
        loss = multitask_loss(Y, out)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        total_loss += loss.item() * Xg.size(0)
        count += Xg.size(0)
    return total_loss / max(1, count)

def validate_epoch(model, loader):
    model.eval()
    total_loss = 0.0
    count = 0
    preds_mean = []
    preds_var = []
    ys = []
    with torch.no_grad():
        for Xg, Xe, Y in loader:
            Xg = Xg.to(DEVICE); Xe = Xe.to(DEVICE); Y = Y.to(DEVICE)
            out = model(Xg, Xe)
            loss = multitask_loss(Y, out)
            total_loss += loss.item() * Xg.size(0)
            count += Xg.size(0)
            pm = torch.stack([out[t][0] for t in TARGETS], dim=1).cpu().numpy()
            pv = torch.stack([out[t][1] for t in TARGETS], dim=1).cpu().numpy()
            preds_mean.append(pm); preds_var.append(np.exp(pv)); ys.append(Y.cpu().numpy())
    if count == 0:
        return None
    return total_loss / count, np.vstack(preds_mean), np.vstack(preds_var), np.vstack(ys)

# CRISPR simulation utilities
def simulate_crispr_edit(gene_vec_std: np.ndarray, edit_map: dict, gene_means=None, gene_stds=None):
    """
    gene_vec_std: [n_genes] standardized gene vector
    edit_map: dictionary mapping gene_name -> edit operation:
        - if gene is binary: use {"geneA": "toggle"} or {"geneA": 1} to set value
        - if gene is continuous (e.g., biomineralization_genes): use multiplier {"biomineralization_genes": 1.2}
    gene_means/stds: if provided, we accept gene_vec_std in standardized space and convert back
    Returns: gene_vec_std_edited (np array)
    """
    # Work in de-standardized space to apply multiplicative edits correctly
    if gene_means is None or gene_stds is None:
        # assume gene_vec_std is in raw space
        g_raw = gene_vec_std.copy()
        is_std = False
    else:
        g_raw = gene_vec_std * np.array(gene_stds) + np.array(gene_means)
        is_std = True

    # mapping of expected gene order must match create_data_files.GENE_FEATURES external contract
    GENE_ORDER = ["has_pacC_C2437A","has_pacC_mutation","has_mrpA","has_nif_cluster","has_rbcL","chitin_cell_wall","biomineralization_genes","calcium_binding_score"]
    g_raw = g_raw.copy()
    for k, v in edit_map.items():
        if k not in GENE_ORDER:
            continue
        idx = GENE_ORDER.index(k)
        if isinstance(v, str) and v == "toggle":
            g_raw[idx] = 1.0 if (g_raw[idx] == 0.0) else 0.0
        elif isinstance(v, (int, float)):
            # if it's a multiplier > 0 treat as scale, else absolute set
            if v > 2 or v < 0.5:
                # treat as absolute set
                g_raw[idx] = float(v)
            else:
                g_raw[idx] = g_raw[idx] * float(v)
        elif isinstance(v, dict) and v.get("mult", None) is not None:
            g_raw[idx] = g_raw[idx] * float(v["mult"])

    if is_std:
        return (g_raw - np.array(gene_means)) / np.array(gene_stds)
    else:
        return g_raw

def evaluate_edit_mc(model, gene_vec_std, env_vec_std, edit_map, gene_means, gene_stds, target_means, target_stds, mc_samples=40):
    """
    Apply edit_map to the gene vector and estimate mean & 95% CI of targets using MC-dropout.
    Returns unstandardized predicted means and 95% CI as dict.
    """
    # produce multiple stochastic passes with dropout on
    model.train()  # enable dropout
    preds = []
    with torch.no_grad():
        for _ in range(mc_samples):
            # apply edit in standardized space (function handles conversion)
            g_edited_std = simulate_crispr_edit(gene_vec_std, edit_map, gene_means, gene_stds)
            g_t = torch.tensor(g_edited_std, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            e_t = torch.tensor(env_vec_std, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            out = model(g_t, e_t)
            pm = torch.stack([out[t][0] for t in TARGETS], dim=1).cpu().numpy().squeeze(0)  # standardized means
            preds.append(pm)
    preds = np.stack(preds, axis=0)  # [S, n_targets]
    mean_std = preds.mean(axis=0)
    std_std = preds.var(axis=0) + 1e-8
    # convert back to real units
    mean_real = mean_std * np.array(target_stds) + np.array(target_means)
    se = np.sqrt(std_std) * np.array(target_stds)
    # 95% CI approx
    ci95_low = mean_real - 1.96 * se
    ci95_high = mean_real + 1.96 * se
    result = {}
    for i, t in enumerate(TARGETS):
        result[t] = {"mean": float(mean_real[i]), "ci95": [float(ci95_low[i]), float(ci95_high[i])]}
    return result
