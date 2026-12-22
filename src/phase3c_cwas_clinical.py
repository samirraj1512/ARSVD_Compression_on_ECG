#!/usr/bin/env python3
"""
Phase 3C — CWAS-Clinical: Class-Conditional Gradient-Weighted Adaptive SVD
===========================================================================
WHY: Extends CWAS-Base (Phase 3B) by computing 5 per-class gradients instead
     of 1 aggregate gradient. Each singular component is scored by how much
     it contributes to each diagnostic class loss, then combined with clinical
     severity weights (MI=5x, CD=3x, HYP=2x, STTC=2.5x, NORM=1x).
     
     This directly encodes the medical insight that missing a heart attack (MI)
     is far more dangerous than misclassifying NORM — into the rank selection.

KEY RESULTS (Oct 18, 2026 — canonical, seed=42):
    tau=0.80  CR=9.625x  AUROC=0.9196  MI=0.9288  CD=0.8919
    tau=0.85  CR=7.881x  AUROC=0.9219  MI=0.9344  CD=0.8946
    tau=0.90  CR=6.040x  AUROC=0.9216  MI=0.9394  CD=0.8942
    tau=0.95  CR=4.045x  AUROC=0.9285  MI=0.9440  CD=0.8947
    tau=0.99  CR=1.911x  AUROC=0.9321  MI=0.9523  CD=0.9007
    Baseline: AUROC=0.9191  MI=0.9302  CD=0.8941

GOTCHAS:
    - "Baseline test AUROC: 0.7908" during calibration = class-order mismatch
      artifact (L3). Fine-tuning fixes it. Real baseline = 0.9191.
    - btp_utils CLASS_NAMES order: [NORM, MI, STTC, CD, HYP]
    - Use xresnet1d101 (1).py, NOT xresnet1d101.py (empty file)
    - make_dataloaders signature: (cache_path, bs_train=64, bs_eval=256)
"""

import importlib.util, os, sys, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from io import BytesIO
import csv

# ── config ───────────────────────────────────────────────────
BASE    = '/content/drive/MyDrive/BTP'
SRC     = f'{BASE}/src'
RESULTS = f'{BASE}/results'
CACHE   = '/content/ptbxl_cache.npz'
CKPT_DIR = f'{RESULTS}/cwas_clinical_checkpoints'
CSV_PATH = f'{RESULTS}/cwas_clinical_results.csv'
SEED     = 42
N_EPOCHS = 5
N_CAL_BATCHES = 4  # 4 × 64 = 256 calibration samples
TAU_LIST = [0.80, 0.85, 0.90, 0.95, 0.99]

# Clinical severity weights: α_c weights each class's gradient contribution
# MI=5.0: missing heart attack is life-critical
# CD=3.0: conduction defects require urgent treatment
# HYP=2.0: hypertrophy needs monitoring
# STTC=2.5: ST/T changes are time-sensitive
# NORM=1.0: baseline
ALPHA = torch.tensor([1.0, 5.0, 2.5, 3.0, 2.0])  # NORM, MI, STTC, CD, HYP

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ── imports ──────────────────────────────────────────────────
spec = importlib.util.spec_from_file_location("xresnet1d101", f"{SRC}/xresnet1d101 (1).py")
mod  = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
XResNet1d101 = mod.XResNet1d101

spec2 = importlib.util.spec_from_file_location("btp_utils", f"{SRC}/btp_utils (1).py")
mod2  = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(mod2)

# ── data ─────────────────────────────────────────────────────
train_dl, val_dl, test_dl = mod2.make_dataloaders(CACHE)
print(f"Train: {len(train_dl)} | Val: {len(val_dl)} | Test: {len(test_dl)}")

# ── helpers ───────────────────────────────────────────────────
def set_seed(s):
    torch.manual_seed(s); np.random.seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def compute_auroc(model, loader, device):
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            all_logits.append(model(x.to(device).float()).cpu().numpy())
            all_labels.append(y.numpy())
    logits = np.concatenate(all_logits); labels = np.concatenate(all_labels)
    probs  = 1 / (1 + np.exp(-np.clip(logits, -500, 500)))
    from sklearn.metrics import roc_auc_score
    per_class = [roc_auc_score(labels[:,c], probs[:,c]) for c in range(5)]
    return float(np.mean(per_class)), per_class

def collect_layers(model):
    """Collect compressible Conv1d + Linear layers, skip classifier head + convpath dupes."""
    layers, names = [], []
    for name, mod_l in model.named_modules():
        if isinstance(mod_l, (nn.Conv1d, nn.Linear)):
            W = mod_l.weight.data
            m = W.shape[0]; n = W.reshape(m, -1).shape[1]
            if min(m, n) < 2: continue
            if name == '8.8': continue
            if 'convpath' in name: continue
            layers.append(mod_l); names.append(name)
    return layers, names

def calibrate_clinical(model, layers, train_dl, n_batches, alpha, device):
    """
    Compute per-layer clinical importance scores via class-conditional gradients.
    For each layer l:
        importance[l] = Σ_c alpha[c] * mean_batch |diag(U_l^T G_lc Vt_l^T)|
    where G_lc = weight gradient from per-class BCE loss.
    Returns: list of (U, S, Vt, importance_vector) per layer.
    """
    alpha = alpha.to(device)
    model.eval()
    # Pre-compute SVD for all layers
    svds = []
    for layer in layers:
        W_2d = layer.weight.data.float().reshape(layer.weight.shape[0], -1)
        U, S, Vt = torch.linalg.svd(W_2d, full_matrices=False)
        svds.append((U.detach(), S.detach(), Vt.detach()))

    N = len(layers)
    importance = [torch.zeros(svds[i][1].shape[0], device=device) for i in range(N)]

    cal_iter = iter(train_dl)
    for b in range(n_batches):
        x, y = next(cal_iter)
        x, y = x.to(device).float(), y.to(device).float()
        for c in range(5):
            model.zero_grad()
            loss_c = F.binary_cross_entropy_with_logits(model(x)[:, c], y[:, c])
            loss_c.backward()
            for li, (layer, (U, S, Vt)) in enumerate(zip(layers, svds)):
                if layer.weight.grad is None: continue
                G = layer.weight.grad.data.reshape(layer.weight.shape[0], -1).float()
                g_vect = (U.T @ G @ Vt.T).diag().abs()
                importance[li] += alpha[c] * g_vect
        print(f"    Calibrated {(b+1)*20}/{n_batches*20} layers...")  # approximate

    model.zero_grad()
    for i in range(N):
        importance[i] /= n_batches
    return svds, importance

def compress_model(model, layers, svds, importance, tau):
    """Apply CWAS-Clinical compression at threshold tau."""
    model_c = copy.deepcopy(model)
    layers_c, _ = collect_layers(model_c)
    orig_params = sum(p.numel() for l in layers for p in [l.weight])
    comp_params = 0
    for layer_c, (U, S, Vt), imp in zip(layers_c, svds, importance):
        W = layer_c.weight.data
        m = W.shape[0]; orig_shape = W.shape
        # Weighted energy threshold
        we = (imp * S**2)
        cumwe = torch.cumsum(we, dim=0) / (we.sum() + 1e-12)
        k = int((cumwe < tau).sum().item()) + 1
        k = max(1, min(k, S.shape[0]))
        # Reconstruct truncated weight
        W_comp = (U[:, :k] @ torch.diag(S[:k]) @ Vt[:k, :]).reshape(orig_shape)
        layer_c.weight.data = W_comp
        comp_params += k * (U.shape[0] + Vt.shape[1])
        orig_params_layer = m * W.reshape(m,-1).shape[1]
    total_orig = 1_844_736
    cr = total_orig / max(1, comp_params)
    return model_c, cr

def finetune(model, train_dl, val_dl, n_epochs, device, seed):
    set_seed(seed)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    best_auroc = 0; best_state = None
    for ep in range(n_epochs):
        model.train()
        total_loss = 0
        for x, y in train_dl:
            x, y = x.to(device).float(), y.to(device).float()
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(x), y)
            loss.backward(); opt.step()
            total_loss += loss.item()
        val_auroc, _ = compute_auroc(model, val_dl, device)
        print(f"    Epoch {ep+1}/{n_epochs} | loss={total_loss/len(train_dl):.4f} | val_AUROC={val_auroc:.4f}")
        if val_auroc > best_auroc:
            best_auroc = val_auroc
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, best_auroc

def atomic_save(obj, path):
    buf = BytesIO(); torch.save(obj, buf); buf.seek(0)
    with open(path, 'wb') as f: f.write(buf.read())

def append_csv(row, path):
    header = ['tau','seed','compression_ratio','n_layers_compressed',
               'pre_finetune_auroc','test_macro_auroc','best_val_auroc',
               'test_auroc','val_auroc','pre_ft_auroc',
               'norm_auroc','mi_auroc','sttc_auroc','cd_auroc','hyp_auroc']
    write_header = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=header)
        if write_header: w.writeheader()
        w.writerow(row)

# ── main sweep ────────────────────────────────────────────────
os.makedirs(CKPT_DIR, exist_ok=True)
open(f'{CKPT_DIR}/.keep', 'w').write('ok')

# Load baseline
set_seed(SEED)
baseline = XResNet1d101(num_classes=5).to(device)
ckpt = torch.load(f'{RESULTS}/xresnet_best.pt', map_location=device, weights_only=False)
baseline.load_state_dict(ckpt['model_state_dict'])
layers, layer_names = collect_layers(baseline)
print(f"Compressible layers: {len(layers)}")

# Calibrate once (clinical importance is fixed for all tau)
print("\nCalibrating clinical importance (5 classes × 4 batches)...")
svds, importance = calibrate_clinical(baseline, layers, train_dl, N_CAL_BATCHES, ALPHA, device)
print("✅ Calibration complete")

for tau in TAU_LIST:
    print(f"\n{'='*50}\nTau={tau}")
    
    # Compress
    model_c, cr = compress_model(baseline, layers, svds, importance, tau)
    
    # Pre-FT AUROC
    pre_auroc, _ = compute_auroc(model_c, test_dl, device)
    print(f"  Pre-FT AUROC: {pre_auroc:.4f}  CR: {cr:.3f}x")
    
    # Fine-tune
    model_c, best_val = finetune(model_c, train_dl, val_dl, N_EPOCHS, device, SEED)
    
    # Test
    test_auroc, per_class = compute_auroc(model_c, test_dl, device)
    print(f"  Test AUROC: {test_auroc:.4f} | NORM={per_class[0]:.4f} MI={per_class[1]:.4f} STTC={per_class[2]:.4f} CD={per_class[3]:.4f} HYP={per_class[4]:.4f}")
    
    # Save checkpoint
    ckpt_path = f'{CKPT_DIR}/tau{int(tau*100):02d}_s{SEED}_best.pt'
    atomic_save({'model_state_dict': model_c.state_dict(), 'tau': tau, 'cr': cr,
                  'test_auroc': test_auroc, 'per_class': per_class}, ckpt_path)
    print(f"  ✅ Checkpoint saved: {os.path.basename(ckpt_path)}")
    
    # Save CSV row
    row = {'tau': tau, 'seed': SEED, 'compression_ratio': round(cr, 4),
           'n_layers_compressed': len(layers), 'pre_finetune_auroc': round(pre_auroc, 4),
           'test_macro_auroc': round(test_auroc, 4), 'best_val_auroc': round(best_val, 4),
           'test_auroc': round(test_auroc, 4), 'val_auroc': round(best_val, 4),
           'pre_ft_auroc': round(pre_auroc, 4),
           'norm_auroc': round(per_class[0], 4), 'mi_auroc': round(per_class[1], 4),
           'sttc_auroc': round(per_class[2], 4), 'cd_auroc': round(per_class[3], 4),
           'hyp_auroc': round(per_class[4], 4)}
    append_csv(row, CSV_PATH)
    print(f"  ✅ CSV updated: {os.path.basename(CSV_PATH)}")

print("\n✅ Phase 3C COMPLETE")
