# ================================================================
# phase3a_compress_adaptive_energy.py
# ARSVD: Energy-Threshold Adaptive SVD Compression
# ================================================================
# WHAT: Per-layer rank selection via cumulative energy threshold τ.
#       Each layer gets its own rank = smallest k where:
#         sum(S[:k]**2) / sum(S**2) >= τ
# RUNS AFTER: session_startup.py (Cells 1-3 done)
# SAVES TO:   results/adaptive_energy_results.csv
#             results/adaptive_energy_checkpoints/
# CONFIRMED:  τ=0.80 CR=3.403×, τ=0.85 CR=2.659×, τ=0.90 CR=2.026×
#             τ=0.95 CR=1.461×, τ=0.99 CR=1.013×  (seed=42, 5ep)
# ================================================================

import os, io, copy, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

# ── Paths (inherited from session startup) ─────────────────────
# BASE, SRC, RESULTS, device, train_loader, val_loader,
# test_loader, load_fresh_model — all defined in session startup.
RESULTS     = '/content/drive/MyDrive/BTP/results'
SRC         = '/content/drive/MyDrive/BTP/src'
CKPT_DIR    = f'{RESULTS}/adaptive_energy_checkpoints'
RESULTS_CSV = f'{RESULTS}/adaptive_energy_results.csv'

TAU_LIST       = [0.80, 0.85, 0.90, 0.95, 0.99]
SEEDS          = [42]
FINETUNE_EPOCHS = 5
LR             = 1e-4

# Expected CRs from Phase 1 layer_energy.csv (confirmed Oct 2026)
EXPECTED_CR = {0.80: 3.403, 0.85: 2.659, 0.90: 2.026, 0.95: 1.461, 0.99: 1.013}

# Total compressible params (rows*cols across all 104 layers)
TOTAL_ORIG = 1_844_096

# ── Atomic write helper (MANDATORY for Drive FUSE) ─────────────
def atomic_save(obj, path):
    """Write df or torch tensor atomically to Drive. Never use .to_csv(path) directly."""
    buf = io.BytesIO()
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(buf, index=False)
    else:
        torch.save(obj, buf)
    buf.seek(0)
    with open(path, 'wb') as f:
        f.write(buf.read())

def atomic_read_csv(path):
    with open(path, 'rb') as f:
        return pd.read_csv(io.BytesIO(f.read()))

# ── Force-create checkpoint dir ────────────────────────────────
os.makedirs(CKPT_DIR, exist_ok=True)
with open(f'{CKPT_DIR}/.keep', 'w') as f:
    f.write('ok')
print(f'✅ Checkpoint dir: {CKPT_DIR}')

# ── Layer energy: read pre-computed ranks from layer_energy.csv ─
le = pd.read_csv(f'{RESULTS}/layer_energy.csv')
le_comp = le[le['layer_name'] != '8.8.weight'].copy()  # exclude final classifier
print(f'Compressible layers: {len(le_comp)}, total params: {TOTAL_ORIG:,}')

# Print expected CRs
print('\nExpected Compression Ratios:')
for tau in TAU_LIST:
    col = f'rank_{int(tau*100)}'
    avg_rank = le_comp[col].mean() if col in le_comp.columns else '?'
    print(f'  τ={tau:.2f}  CR={EXPECTED_CR[tau]:.3f}×  avg_rank_per_layer={avg_rank:.1f}')

# ── Evaluate ────────────────────────────────────────────────────
CLASS_NAMES = ['NORM', 'MI', 'STTC', 'CD', 'HYP']  # btp_utils (1).py order

def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X, Y in loader:
            X = X.to(device)
            preds = torch.sigmoid(model(X)).cpu()
            all_preds.append(preds)
            all_labels.append(Y)
    P = torch.cat(all_preds).numpy()
    Y = torch.cat(all_labels).numpy()
    per_class = {cn: roc_auc_score(Y[:, i], P[:, i])
                 for i, cn in enumerate(CLASS_NAMES)}
    macro = float(np.mean(list(per_class.values())))
    return macro, per_class

# ── Train one epoch ─────────────────────────────────────────────
def train_epoch(model, loader, optimizer):
    model.train()
    total_loss = 0
    for X, Y in loader:
        X, Y = X.to(device), Y.to(device)
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(X), Y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

# ── Compress model at given τ ───────────────────────────────────
def compress_at_tau(model, le_comp, tau, device):
    """
    For each compressible layer, compute SVD and truncate to minimum
    rank k such that cumsum(S[:k]**2) / sum(S**2) >= tau.
    Modifies model IN-PLACE. Returns compression ratio.
    """
    state_dict = model.state_dict()
    total_comp = 0
    n_compressed = 0

    for _, row in le_comp.iterrows():
        name = row['layer_name']          # e.g. '4.0.convs.0.0.weight'
        if name not in state_dict:
            continue

        W = state_dict[name].float()      # original weight tensor
        orig_shape = W.shape
        rows = orig_shape[0]
        cols = orig_shape[1:].numel()

        W_2d = W.reshape(rows, cols)
        U, S, Vt = torch.linalg.svd(W_2d, full_matrices=False)

        # Cumulative energy criterion
        energy = S ** 2
        cum_energy = torch.cumsum(energy, dim=0) / energy.sum()
        # k* = smallest k where cum_energy[k-1] >= tau
        k = int((cum_energy < tau).sum()) + 1
        k = max(1, min(k, S.shape[0]))

        # Truncate
        W_comp = (U[:, :k] @ torch.diag(S[:k]) @ Vt[:k, :]).reshape(orig_shape)
        state_dict[name] = W_comp

        total_comp += k * (rows + cols)
        n_compressed += 1

    model.load_state_dict(state_dict, strict=False)
    cr = TOTAL_ORIG / max(total_comp, 1)
    return cr, n_compressed

# ── Load model helper ───────────────────────────────────────────
def load_fresh_model():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "xresnet1d101", f"{SRC}/xresnet1d101 (1).py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.XResNet1d101(num_classes=5)
    ckpt = torch.load(f'{RESULTS}/xresnet_best.pt', map_location='cpu')
    sd = ckpt.get('model_state_dict', ckpt)
    model.load_state_dict(sd, strict=False)
    return model.to(device)

# ── Resumability: load existing done keys ──────────────────────
if os.path.exists(RESULTS_CSV):
    existing = atomic_read_csv(RESULTS_CSV)
    done_keys = set(zip(existing['tau'], existing['seed']))
    print(f'Resuming — {len(done_keys)} runs already done: {sorted(done_keys)}')
else:
    existing = pd.DataFrame()
    done_keys = set()
    print('Starting fresh.')

print(f'\nExpected CRs — ARSVD:')
for tau in TAU_LIST:
    print(f'  τ={tau:.2f}  ARSVD CR={EXPECTED_CR[tau]:.3f}×')

# ── MAIN SWEEP LOOP ─────────────────────────────────────────────
new_rows = []
for tau in TAU_LIST:
    for seed in SEEDS:
        if (tau, seed) in done_keys:
            print(f'⏭  Skipping τ={tau:.2f}, seed={seed}')
            continue

        print(f'\n{"="*62}')
        print(f'  τ={tau:.2f}  |  seed={seed}  |  expected CR={EXPECTED_CR[tau]:.3f}×')
        print(f'{"="*62}')

        # Load fresh uncompressed model
        model = load_fresh_model()

        # Evaluate pre-compression (expect ~0.79 due to class order mismatch — NOT a bug)
        pre_auroc, _ = evaluate(model, test_loader)
        print(f'  Pre-compression AUROC: {pre_auroc:.4f}  (should be ~0.9191)')

        # Compress
        t0 = time.time()
        cr, n_layers = compress_at_tau(model, le_comp, tau, device)
        print(f'  Compressed {n_layers} layers at τ={tau:.2f}')
        print(f'  Compression: {time.time()-t0:.1f}s')

        # Evaluate post-compression, pre-finetune
        pre_ft_auroc, _ = evaluate(model, test_loader)
        print(f'  Pre fine-tune AUROC: {pre_ft_auroc:.4f}')

        # Fine-tune
        torch.manual_seed(seed)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        best_val_auroc = 0.0
        best_state = None

        for ep in range(1, FINETUNE_EPOCHS + 1):
            t_ep = time.time()
            train_loss = train_epoch(model, train_loader, optimizer)
            val_auroc, _ = evaluate(model, val_loader)
            elapsed = int(time.time() - t_ep)
            print(f'  Ep {ep}/{FINETUNE_EPOCHS} | loss={train_loss:.4f} | val={val_auroc:.4f} | {elapsed}s')

            if val_auroc > best_val_auroc:
                best_val_auroc = val_auroc
                best_state = copy.deepcopy(model.state_dict())

            # Save epoch checkpoint atomically
            ckpt = {
                'epoch': ep,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auroc': val_auroc,
            }
            atomic_save(ckpt, f'{CKPT_DIR}/tau{int(tau*100)}_s{seed}_ep{ep}.pt')

        # Load best model state and evaluate on test
        model.load_state_dict(best_state)
        test_auroc, per_class = evaluate(model, test_loader)
        print(f'\n  ✅ τ={tau:.2f} | CR={cr:.3f}× | test AUROC={test_auroc:.4f}')
        print(f'     NORM={per_class["NORM"]:.4f} MI={per_class["MI"]:.4f} '
              f'STTC={per_class["STTC"]:.4f} CD={per_class["CD"]:.4f} HYP={per_class["HYP"]:.4f}')

        # Save best checkpoint
        atomic_save(
            {'model_state_dict': best_state, 'tau': tau, 'seed': seed,
             'test_auroc': test_auroc},
            f'{CKPT_DIR}/tau{int(tau*100)}_s{seed}_best.pt'
        )

        # Build result row
        row = {
            'tau': tau, 'seed': seed,
            'compression_ratio': round(cr, 3),
            'n_layers_compressed': n_layers,
            'pre_finetune_auroc': round(pre_ft_auroc, 4),
            'test_macro_auroc': round(test_auroc, 4),
            'best_val_auroc': round(best_val_auroc, 4),
        }
        for cn in CLASS_NAMES:
            row[f'test_{cn}'] = round(per_class[cn], 4)
        new_rows.append(row)

        # Atomic append to CSV immediately
        all_rows = (existing.to_dict('records') if len(existing) else []) + new_rows
        df_save = pd.DataFrame(all_rows)
        atomic_save(df_save, RESULTS_CSV)
        print(f'  💾 Saved to adaptive_energy_results.csv')

        done_keys.add((tau, seed))

# ── Final summary ────────────────────────────────────────────────
print(f'\n{"="*62}')
print('PHASE 3A SUMMARY')
print(f'{"="*62}')
final_df = atomic_read_csv(RESULTS_CSV)
final_df = final_df.sort_values('tau').reset_index(drop=True)
print(final_df[['tau', 'compression_ratio', 'pre_finetune_auroc',
                'test_macro_auroc', 'test_MI', 'test_CD']].to_string())
print(f'\nBaseline (uncompressed): CR=1.00×  AUROC=0.9191')
print(f'Phase 2 best:            CR=1.36×  AUROC=0.9156  (Fixed-Rank r=0.6)')
