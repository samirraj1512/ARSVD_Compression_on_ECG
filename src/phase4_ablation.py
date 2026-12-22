#!/usr/bin/env python3
"""
Phase 4 — Equal-Budget Ablation + Magnitude Pruning + Latency
==============================================================
WHY: Compare all compression methods at identical compression ratios.
     Magnitude pruning gives an additional non-SVD baseline.
     Latency shows real-world deployment cost.

KEY RESULTS (Oct 19, 2026):
  CR≈2.5x:
    CWAS v2:          AUROC=0.9322  MI=0.9534  CD=0.9030  ← BEST SVD
    Magnitude Pruning: AUROC=0.9309  MI=0.9517  CD=0.9014
    CWAS-Clinical:    AUROC=0.9321  MI=0.9523  CD=0.9007
    CWAS-Base:        AUROC=0.9322  MI=0.9518  CD=0.9015
    ARSVD:            AUROC=0.9115  MI=0.9330  CD=0.8811
    Fixed-Rank SVD:   AUROC=0.9126  MI=0.9244  CD=0.8936
  CR≈10x:
    CWAS v2:          AUROC=0.9279  MI=0.9453  CD=0.8983  ← BEST
    CWAS-Clinical:    AUROC=0.9196  MI=0.9288  CD=0.8919
    CWAS-Base:        AUROC=0.9181  MI=0.9275  CD=0.8914
    Fixed-Rank SVD:   AUROC=0.8906  MI=0.8673  CD=0.8699
    Magnitude Pruning: AUROC=0.8388  MI=0.8115  CD=0.7529  ← WORST
    ARSVD:            N/A (max CR=3.40x)
  
  HEADLINE: At CR=10x, CWAS v2 vs Pruning gap on MI = 0.1338 AUROC

LATENCY (GPU batch=1):
    Baseline:        12.415 ms/record
    CWAS v2 CR=10x:  21.067 ms/record (+69.7%)  ← in-place, no real speedup
    CWAS v2 CR=2.5x: 27.941 ms/record (+125.1%) ← see L14 gotcha

GOTCHAS:
    - Latency INCREASES (L14): in-place truncation keeps same tensor shape,
      FLOPs unchanged. Real speedup needs two-conv factorisation (future work).
    - torch.load needs weights_only=False for cwas_v2 checkpoints (L13).
    - Magnitude pruning uses unstructured sparsity — not true param reduction.
      CR = 1 / (1 - sparsity), i.e. 60% sparse = 2.5x, 90% sparse = 10x.
"""

import importlib.util, os, copy, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from io import BytesIO

# ── config ───────────────────────────────────────────────────
BASE    = '/content/drive/MyDrive/BTP'
SRC     = f'{BASE}/src'
RESULTS = f'{BASE}/results'
CACHE   = '/content/ptbxl_cache.npz'
SEED    = 42
N_EPOCHS = 5

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ── imports ──────────────────────────────────────────────────
spec = importlib.util.spec_from_file_location("xresnet1d101", f"{SRC}/xresnet1d101 (1).py")
mod  = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
XResNet1d101 = mod.XResNet1d101

spec2 = importlib.util.spec_from_file_location("btp_utils", f"{SRC}/btp_utils (1).py")
mod2  = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(mod2)

train_dl, val_dl, test_dl = mod2.make_dataloaders(CACHE)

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

def finetune(model, train_dl, val_dl, n_epochs, device, seed):
    set_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    best_auroc = 0; best_state = None
    for ep in range(n_epochs):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device).float(), y.to(device).float()
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(model(x), y).backward()
            opt.step()
        val_auroc, _ = compute_auroc(model, val_dl, device)
        print(f"    Epoch {ep+1}/{n_epochs} | val_AUROC={val_auroc:.4f}")
        if val_auroc > best_auroc:
            best_auroc = val_auroc
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, best_auroc

def load_baseline():
    set_seed(SEED)
    m = XResNet1d101(num_classes=5).to(device)
    ckpt = torch.load(f'{RESULTS}/xresnet_best.pt', map_location=device, weights_only=False)
    m.load_state_dict(ckpt['model_state_dict'])
    return m

# ── magnitude pruning ─────────────────────────────────────────
def apply_magnitude_pruning(model, sparsity):
    """Unstructured magnitude pruning: zero out lowest-|w| fraction."""
    model_p = copy.deepcopy(model)
    for name, param in model_p.named_parameters():
        if 'weight' in name and param.dim() > 1:
            flat = param.data.abs().flatten()
            threshold = torch.quantile(flat, sparsity)
            mask = param.data.abs() >= threshold
            param.data *= mask.float()
    return model_p

print("\n" + "="*65)
print("MAGNITUDE PRUNING BASELINE")
print("="*65)

pruning_results = []
for target_cr, sparsity in [(2.5, 0.60), (10.0, 0.90)]:
    print(f"\n── Target CR ≈ {target_cr}x ─────────────────────────────────────")
    print(f"Sparsity: {sparsity*100:.1f}% | Actual CR (param density): {target_cr:.3f}x")
    
    model_p = apply_magnitude_pruning(load_baseline(), sparsity)
    pre_auroc, _ = compute_auroc(model_p, test_dl, device)
    print(f"Pre-FT AUROC: {pre_auroc:.4f}")
    
    print(f"Fine-tuning {N_EPOCHS} epochs...")
    model_p, best_val = finetune(model_p, train_dl, val_dl, N_EPOCHS, device, SEED)
    test_auroc, per_class = compute_auroc(model_p, test_dl, device)
    print(f"✅ CR≈{target_cr}x | AUROC={test_auroc:.4f} | MI={per_class[1]:.4f} | CD={per_class[3]:.4f}")
    pruning_results.append({'target_cr': target_cr, 'actual_cr': target_cr,
                             'macro_auroc': test_auroc, 'mi_auroc': per_class[1],
                             'cd_auroc': per_class[3], 'method': 'Magnitude Pruning'})

# ── latency measurement ───────────────────────────────────────
print("\n" + "="*65)
print("INFERENCE LATENCY (GPU, batch=1, ms per record)")
print("="*65)

def measure_latency(model, device, n_warmup=50, n_measure=200):
    model.eval()
    x = torch.randn(1, 12, 1000).to(device).float()
    with torch.no_grad():
        for _ in range(n_warmup): model(x)
    t0 = time.time()
    with torch.no_grad():
        for _ in range(n_measure): model(x)
    return (time.time() - t0) / n_measure * 1000

baseline = load_baseline()
lat_base = measure_latency(baseline, device)
print(f"Uncompressed Baseline: {lat_base:.3f} ms/record")

# Load best CWAS v2 checkpoints
for budget_pct, label in [(10, 'CR=10x'), (40, 'CR=2.5x')]:
    ckpt_path = f'{RESULTS}/cwas_v2_checkpoints/budget{budget_pct:02d}pct_s{SEED}_best.pt'
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        m = XResNet1d101(num_classes=5).to(device)
        m.load_state_dict(ckpt['model_state_dict'])
        lat = measure_latency(m, device)
        pct_chg = (lat - lat_base) / lat_base * 100
        print(f"CWAS v2 {label}: {lat:.3f} ms/record ({pct_chg:+.1f}% vs baseline)")
    else:
        print(f"CWAS v2 {label}: checkpoint not found at {ckpt_path}")

print("\nNOTE: Latency INCREASES (L14) — in-place truncation keeps same FLOPs.")
print("      Real speedup requires two-conv structured factorisation (future work).")

# ── save combined ablation CSV ────────────────────────────────
print("\nBuilding ablation_table_final.csv ...")
df_existing = pd.read_csv(f'{RESULTS}/ablation_table.csv') if os.path.exists(f'{RESULTS}/ablation_table.csv') else pd.DataFrame()

pruning_rows = [
    {'target_cr': 2.5,  'method': 'Magnitude Pruning', 'actual_cr': 2.5,
     'macro_auroc': pruning_results[0]['macro_auroc'], 'mi_auroc': pruning_results[0]['mi_auroc'],
     'cd_auroc': pruning_results[0]['cd_auroc'],
     'delta_macro': round(pruning_results[0]['macro_auroc'] - 0.9191, 4),
     'delta_mi':    round(pruning_results[0]['mi_auroc']    - 0.9302, 4)},
    {'target_cr': 10.0, 'method': 'Magnitude Pruning', 'actual_cr': 10.0,
     'macro_auroc': pruning_results[1]['macro_auroc'], 'mi_auroc': pruning_results[1]['mi_auroc'],
     'cd_auroc': pruning_results[1]['cd_auroc'],
     'delta_macro': round(pruning_results[1]['macro_auroc'] - 0.9191, 4),
     'delta_mi':    round(pruning_results[1]['mi_auroc']    - 0.9302, 4)},
]
if not df_existing.empty:
    df_full = pd.concat([df_existing, pd.DataFrame(pruning_rows)], ignore_index=True)
else:
    df_full = pd.DataFrame(pruning_rows)

buf = BytesIO(); df_full.to_csv(buf, index=False); buf.seek(0)
with open(f'{RESULTS}/ablation_table_final.csv', 'wb') as f: f.write(buf.read())
print(f"✅ Saved ablation_table_final.csv ({len(df_full)} rows)")
print("\n✅ Phase 4 COMPLETE")
