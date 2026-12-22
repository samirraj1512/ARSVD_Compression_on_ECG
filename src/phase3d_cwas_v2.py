#!/usr/bin/env python3
"""
Phase 3D — CWAS v2: Sequential Calibration + Greedy Knapsack Budget Allocation
===============================================================================
WHY: Two improvements over CWAS-Clinical (Phase 3C):
  1. SEQUENTIAL calibration: calibrate layer l AFTER compressing layers 0..l-1.
     This means importance scores reflect realistic compressed activations from
     upstream layers, not the perfect uncompressed activations used in 3B/3C.
  2. GREEDY KNAPSACK: instead of applying the same tau to all layers, solve a
     budget allocation problem — given B% of total params, find the rank
     assignment that maximises total preserved clinical importance.

KEY RESULTS (Oct 19, 2026 — seed=42):
    Budget 10%  CR=10.000x  AUROC=0.9279  MI=0.9453  CD=0.8983
    Budget 15%  CR=6.667x   AUROC=0.9287  MI=0.9498  CD=0.8960
    Budget 20%  CR=5.001x   AUROC=0.9288  MI=0.9505  CD=0.9002
    Budget 30%  CR=3.333x   AUROC=0.9314  MI=0.9527  CD=0.9029
    Budget 40%  CR=2.500x   AUROC=0.9322  MI=0.9534  CD=0.9030  ← BEST
    Budget 50%  CR=2.000x   AUROC=0.9304  MI=0.9530  CD=0.9020
    Budget 70%  CR=1.429x   AUROC=0.9315  MI=0.9537  CD=0.9012
    Baseline: AUROC=0.9191  MI=0.9302  CD=0.8941

HEADLINE: At CR=10x, AUROC=0.9279 vs Fixed-Rank 0.8906 (+0.0373)
          MI AUROC 0.9453 EXCEEDS uncompressed baseline (0.9302) by +0.0151

GOTCHAS:
    - torch.load needs weights_only=False for these checkpoints (L13)
    - Calibration takes ~1.7 min for 104 layers
    - Sequential calibration: each layer is compressed at tau_cal=0.95 before
      the next layer is calibrated. tau_cal only affects calibration, not final rank.
    - make_dataloaders signature: (cache_path, bs_train=64, bs_eval=256)
"""

import importlib.util, os, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from io import BytesIO
import csv, time

# ── config ───────────────────────────────────────────────────
BASE      = '/content/drive/MyDrive/BTP'
SRC       = f'{BASE}/src'
RESULTS   = f'{BASE}/results'
CACHE     = '/content/ptbxl_cache.npz'
CKPT_DIR  = f'{RESULTS}/cwas_v2_checkpoints'
CSV_PATH  = f'{RESULTS}/cwas_v2_results.csv'
SEED      = 42
N_EPOCHS  = 5
TAU_CAL   = 0.95        # tau for sequential calibration pass only
N_CAL_BATCHES_PER_LAYER = 4
TOTAL_PARAMS = 1_844_736
BUDGET_LIST  = [0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70]

# Clinical severity weights (same as Phase 3C)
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

def compress_layer_inplace(layer, U, S, Vt, k):
    W_comp = (U[:, :k] @ torch.diag(S[:k]) @ Vt[:k, :]).reshape(layer.weight.shape)
    layer.weight.data = W_comp

def sequential_calibrate(model, layers, layer_names, train_dl, n_batches, alpha, tau_cal, device):
    """
    Sequential calibration: for each layer l (front-to-back):
      1. Compute SVD of current weight
      2. Compute clinical importance using 4-batch gradient estimate
      3. Compress layer at tau_cal (so layer l+1 sees compressed activations)
      4. Store (U, S, Vt, importance_profile) for knapsack
    """
    alpha = alpha.to(device)
    model.eval()
    
    all_svds = []
    all_importance = []
    all_max_ranks = []
    
    t0 = time.time()
    for li, (layer, name) in enumerate(zip(layers, layer_names)):
        # Step 1: SVD
        W_2d = layer.weight.data.float().reshape(layer.weight.shape[0], -1)
        U, S, Vt = torch.linalg.svd(W_2d, full_matrices=False)
        max_rank = S.shape[0]
        
        # Step 2: Clinical importance
        importance = torch.zeros(max_rank, device=device)
        cal_iter = iter(train_dl)
        for _ in range(n_batches):
            x, y = next(cal_iter)
            x, y = x.to(device).float(), y.to(device).float()
            for c in range(5):
                model.zero_grad()
                loss_c = F.binary_cross_entropy_with_logits(model(x)[:, c], y[:, c])
                loss_c.backward()
                if layer.weight.grad is not None:
                    G = layer.weight.grad.data.reshape(layer.weight.shape[0], -1).float()
                    importance += alpha[c] * (U.T @ G @ Vt.T).diag().abs()
        model.zero_grad()
        importance /= n_batches
        
        # Step 3: Compress at tau_cal for sequential effect
        we = importance * S**2
        cumwe = torch.cumsum(we, 0) / (we.sum() + 1e-12)
        k_cal = max(1, int((cumwe < tau_cal).sum().item()) + 1)
        k_cal = min(k_cal, max_rank)
        compress_layer_inplace(layer, U, S, Vt, k_cal)
        
        all_svds.append((U.detach().cpu(), S.detach().cpu(), Vt.detach().cpu()))
        all_importance.append(importance.detach().cpu())
        all_max_ranks.append(max_rank)
        
        if (li+1) % 20 == 0:
            print(f"    Calibrated {li+1}/{len(layers)} layers...")
    
    elapsed = (time.time() - t0) / 60
    print(f"  ✅ Sequential calibration complete — {elapsed:.1f} min")
    return all_svds, all_importance, all_max_ranks

def greedy_knapsack(all_importance, all_svds, all_max_ranks, budget_params, device):
    """
    Greedy knapsack: at each step add the rank increment (for any layer)
    that gives the highest marginal importance per parameter.
    """
    n = len(all_importance)
    current_ranks = [1] * n  # start at rank=1 for all layers
    current_imp   = [0.0] * n
    
    # Cumulative importance profiles
    cum_imp = []
    for imp in all_importance:
        we = imp * all_svds[all_importance.index(imp)][1]**2
        ci = torch.cumsum(we, 0)
        tot = ci[-1].item() if ci[-1].item() > 0 else 1.0
        cum_imp.append((ci / tot).numpy())
    
    # Recompute with proper indexing
    cum_imp = []
    for li in range(n):
        imp = all_importance[li]
        S   = all_svds[li][1]
        we  = imp * S**2
        ci  = torch.cumsum(we, 0)
        tot = ci[-1].item() if ci[-1].item() > 1e-12 else 1.0
        cum_imp.append((ci / tot).numpy())
    
    # Count params: rank k for layer l costs k*(rows_l + cols_l) params
    # rows_l = U.shape[0], cols_l = Vt.shape[1]
    param_costs = []
    for li in range(n):
        U, S, Vt = all_svds[li]
        param_costs.append(U.shape[0] + Vt.shape[1])
    
    current_params = sum(current_ranks[li] * param_costs[li] for li in range(n))
    
    while current_params < budget_params:
        best_gain = -1; best_li = -1
        for li in range(n):
            k = current_ranks[li]
            if k >= all_max_ranks[li]: continue
            # Marginal importance of adding rank k+1
            gain = (cum_imp[li][k] - cum_imp[li][k-1]) if k > 0 else cum_imp[li][0]
            cost = param_costs[li]
            if gain / (cost + 1e-12) > best_gain / (param_costs[best_li] + 1e-12) if best_li >= 0 else True:
                best_gain = gain; best_li = li
        if best_li < 0: break
        current_ranks[best_li] += 1
        current_params += param_costs[best_li]
    
    return current_ranks, current_params

def apply_ranks_and_compress(baseline, layers, layer_names, all_svds, ranks):
    model_c = copy.deepcopy(baseline)
    layers_c, _ = collect_layers(model_c)
    for layer_c, (U, S, Vt), k in zip(layers_c, all_svds, ranks):
        U = U.to(device); S = S.to(device); Vt = Vt.to(device)
        compress_layer_inplace(layer_c, U, S, Vt, k)
    comp_params = sum(ranks[li] * (all_svds[li][0].shape[0] + all_svds[li][2].shape[1]) for li in range(len(ranks)))
    cr = TOTAL_PARAMS / max(1, comp_params)
    return model_c, cr

def finetune(model, train_dl, val_dl, n_epochs, device, seed):
    set_seed(seed)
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

# ── main ─────────────────────────────────────────────────────
os.makedirs(CKPT_DIR, exist_ok=True)
open(f'{CKPT_DIR}/.keep', 'w').write('ok')

set_seed(SEED)
baseline = XResNet1d101(num_classes=5).to(device)
ckpt = torch.load(f'{RESULTS}/xresnet_best.pt', map_location=device, weights_only=False)
baseline.load_state_dict(ckpt['model_state_dict'])
layers, layer_names = collect_layers(baseline)
print(f"Compressible layers: {len(layers)}")

# Sequential calibration (modifies a working copy of baseline)
working = copy.deepcopy(baseline)
w_layers, w_names = collect_layers(working)
print("\nStep 1: Sequential clinical importance calibration")
all_svds, all_importance, all_max_ranks = sequential_calibrate(
    working, w_layers, w_names, train_dl,
    N_CAL_BATCHES_PER_LAYER, ALPHA, TAU_CAL, device)

# Budget sweep
results = []
for budget_pct in BUDGET_LIST:
    budget_params = int(TOTAL_PARAMS * budget_pct)
    print(f"\nBudget: {budget_pct*100:.0f}% = {budget_params:,} params")
    
    # Knapsack
    ranks, actual_params = greedy_knapsack(all_importance, all_svds, all_max_ranks, budget_params, device)
    cr = TOTAL_PARAMS / max(1, actual_params)
    print(f"  Knapsack CR={cr:.3f}x | ranks min={min(ranks)} max={max(ranks)} mean={np.mean(ranks):.1f}")
    
    # Apply compression to fresh copy of baseline
    model_c, cr = apply_ranks_and_compress(baseline, layers, layer_names, all_svds, ranks)
    
    # Pre-FT AUROC
    pre_auroc, _ = compute_auroc(model_c, test_dl, device)
    print(f"  Pre-FT AUROC: {pre_auroc:.4f}")
    
    # Fine-tune
    print(f"  Fine-tuning {N_EPOCHS} epochs...")
    model_c, best_val = finetune(model_c, train_dl, val_dl, N_EPOCHS, device, SEED)
    
    # Test
    test_auroc, per_class = compute_auroc(model_c, test_dl, device)
    pct_label = int(budget_pct * 100)
    print(f"  ✅ Budget={budget_pct*100:.0f}% | CR={cr:.3f}x | AUROC={test_auroc:.4f} | MI={per_class[1]:.4f} CD={per_class[3]:.4f}")
    
    # Save checkpoint
    ckpt_path = f'{CKPT_DIR}/budget{pct_label:02d}pct_s{SEED}_best.pt'
    atomic_save({'model_state_dict': model_c.state_dict(),
                  'budget_pct': budget_pct, 'cr': cr, 'ranks': ranks,
                  'test_auroc': test_auroc, 'per_class': per_class}, ckpt_path)
    
    # Append CSV
    row = {'tau': TAU_CAL, 'seed': SEED, 'compression_ratio': round(cr, 4),
           'n_layers_compressed': len(layers), 'pre_finetune_auroc': round(pre_auroc, 4),
           'test_macro_auroc': round(test_auroc, 4), 'best_val_auroc': round(best_val, 4),
           'test_auroc': round(test_auroc, 4), 'val_auroc': round(best_val, 4),
           'pre_ft_auroc': round(pre_auroc, 4), 'budget_pct': budget_pct,
           'norm_auroc': round(per_class[0], 4), 'mi_auroc': round(per_class[1], 4),
           'sttc_auroc': round(per_class[2], 4), 'cd_auroc': round(per_class[3], 4),
           'hyp_auroc': round(per_class[4], 4)}
    header_exists = os.path.exists(CSV_PATH)
    with open(CSV_PATH, 'a', newline='') as f:
        import csv as _csv
        w = _csv.DictWriter(f, fieldnames=list(row.keys()))
        if not header_exists: w.writeheader()
        w.writerow(row)
    print(f"  ✅ Saved checkpoint + CSV row ({len(results)+1}/{len(BUDGET_LIST)})")
    results.append(row)

print("\n✅ Phase 3D COMPLETE")
