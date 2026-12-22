# ================================================================
# drive_update_all.py
# ONE-SHOT DRIVE UPDATE — run this in a single Colab session
# to fill ALL gaps identified after Phase 3B completion.
#
# WHAT THIS DOES (in order):
#   STEP 1: Mount Drive, setup paths
#   STEP 2: Save phase3a, phase3b, session_startup scripts to Drive
#   STEP 3: Recover Phase 3A τ=0.80 and τ=0.85 AUROCs from checkpoints
#   STEP 4: Regenerate pareto_all_phases.png with complete data
#   STEP 5: Drive clutter cleanup (~380MB of numbered duplicates)
#
# REQUIRES: GPU session (for Step 3 model loading + eval)
# TIME: ~20 min total (dominated by session startup + 2 eval passes)
#
# AFTER THIS RUNS, Drive will be fully updated and consistent.
# ================================================================

# ================================================================
# ██  STEP 0 — Session startup (run first, ~20 min copy + cache)
# ================================================================
# Paste and run session_startup.py here first, then continue below.
# (train_loader, val_loader, test_loader, load_fresh_model, device,
#  RESULTS, SRC all come from session startup)

import os, io, importlib.util
import numpy as np, pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

RESULTS = '/content/drive/MyDrive/BTP/results'
SRC     = '/content/drive/MyDrive/BTP/src'
BASE    = '/content/drive/MyDrive/BTP'

CLASS_NAMES = ['NORM', 'MI', 'STTC', 'CD', 'HYP']

def atomic_save(obj, path):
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

def evaluate(model, loader):
    model.eval()
    all_p, all_y = [], []
    with torch.no_grad():
        for x, y in loader:
            all_p.append(torch.sigmoid(model(x.to(device))).cpu())
            all_y.append(y)
    P = torch.cat(all_p).numpy()
    Y = torch.cat(all_y).numpy()
    per_class = {cn: roc_auc_score(Y[:, i], P[:, i])
                 for i, cn in enumerate(CLASS_NAMES)}
    return float(np.mean(list(per_class.values()))), per_class

print("✅ Helpers loaded. Running Steps 1-5...")


# ================================================================
# ██  STEP 1 — Save all scripts to Drive BTP/src/
# ================================================================
# Reads the .py files from wherever you placed them and writes
# atomically to Drive. Adjust paths if files are elsewhere.

print("\n" + "="*60)
print("STEP 1: Saving scripts to Drive BTP/src/")
print("="*60)

# Scripts to save: (source_path, destination_filename)
# Adjust source paths to wherever you stored the files.
# If running from Colab, upload the .py files first or inline them.

SCRIPTS_TO_SAVE = {
    'session_startup.py':                   'session_startup.py',
    'phase1_spectra_analysis.py':           'phase1_spectra_analysis.py',
    'phase3a_compress_adaptive_energy.py':  'phase3a_compress_adaptive_energy.py',
    'phase3b_cwas_base.py':                 'phase3b_cwas_base.py',
}

# Option A: If you uploaded files to Colab /content/:
for src_name, dst_name in SCRIPTS_TO_SAVE.items():
    src_path = f'/content/{src_name}'
    dst_path = f'{SRC}/{dst_name}'
    if os.path.exists(src_path):
        with open(src_path, 'rb') as f:
            content = f.read()
        with open(dst_path, 'wb') as f:
            f.write(content)
        size_kb = len(content) / 1024
        print(f'  ✅ Saved {dst_name} ({size_kb:.1f} KB) → {dst_path}')
    else:
        print(f'  ⚠️  {src_name} not found at {src_path}')
        print(f'      Upload the file to Colab first, then re-run this step.')

# Option B: If scripts are already in Drive at a different location,
# change src_path accordingly.

# Verify
print("\n  Current BTP/src/ contents:")
for f in sorted(os.listdir(SRC)):
    size = os.path.getsize(f'{SRC}/{f}') / 1024
    print(f'    {f:<45} {size:>7.1f} KB')


# ================================================================
# ██  STEP 2 — Recover Phase 3A τ=0.80 and τ=0.85
# ================================================================
# Checkpoints exist from Phase 3A run but AUROCs were not saved to
# CSV due to Drive FUSE write bug. Load each best.pt and eval.

print("\n" + "="*60)
print("STEP 2: Recovering Phase 3A τ=0.80 and τ=0.85")
print("="*60)

CKPT_3A   = f'{RESULTS}/adaptive_energy_checkpoints'
CSV_3A    = f'{RESULTS}/adaptive_energy_results.csv'

# Known CRs from Phase 3A terminal output (confirmed Oct 2026)
KNOWN_3A_CR = {0.80: 3.403, 0.85: 2.659}

# Load existing CSV
existing_3a = atomic_read_csv(CSV_3A)
done_taus_3a = set(existing_3a['tau'].tolist())
print(f'  Already in CSV: τ = {sorted(done_taus_3a)}')

recovered_rows = []
for tau in [0.80, 0.85]:
    if tau in done_taus_3a:
        print(f'  ✅ τ={tau:.2f} already in CSV — skipping')
        continue

    ckpt_path = f'{CKPT_3A}/tau{int(tau*100)}_s42_best.pt'
    if not os.path.exists(ckpt_path):
        print(f'  ❌ Checkpoint not found: {ckpt_path}')
        print(f'     Cannot recover τ={tau:.2f}')
        continue

    print(f'\n  Loading τ={tau:.2f} from {os.path.basename(ckpt_path)}...')
    ckpt = torch.load(ckpt_path, map_location='cpu')
    sd   = ckpt.get('model_state_dict', ckpt)

    # Load into fresh model
    model = load_fresh_model()
    model.load_state_dict(sd, strict=False)
    model = model.to(device)

    test_auroc, per_class = evaluate(model, test_loader)
    cr = KNOWN_3A_CR[tau]

    print(f'  ✅ τ={tau:.2f} | CR={cr:.3f}× | AUROC={test_auroc:.4f}')
    print(f'     NORM={per_class["NORM"]:.4f} MI={per_class["MI"]:.4f} '
          f'STTC={per_class["STTC"]:.4f} CD={per_class["CD"]:.4f} HYP={per_class["HYP"]:.4f}')

    row = {
        'tau': tau, 'seed': 42,
        'compression_ratio': cr,
        'n_layers_compressed': 105,
        'pre_finetune_auroc': None,   # not available (interrupted before capture)
        'test_macro_auroc': round(test_auroc, 4),
        'best_val_auroc': None,
    }
    for cn in CLASS_NAMES:
        row[f'test_{cn}'] = round(per_class[cn], 4)
    recovered_rows.append(row)
    del model

# Merge, sort, and atomic-save
if recovered_rows:
    all_3a = pd.concat(
        [existing_3a, pd.DataFrame(recovered_rows)], ignore_index=True
    ).sort_values('tau').reset_index(drop=True)
    atomic_save(all_3a, CSV_3A)
    print(f'\n  ✅ adaptive_energy_results.csv rebuilt ({len(all_3a)} rows)')
else:
    all_3a = existing_3a.sort_values('tau').reset_index(drop=True)
    print('\n  No new rows to add.')

print('\n  === PHASE 3A — Complete ===')
print(all_3a[['tau', 'compression_ratio', 'test_macro_auroc', 'test_MI', 'test_CD']].to_string(index=False))


# ================================================================
# ██  STEP 3 — Regenerate pareto_all_phases.png (complete data)
# ================================================================
# Now all_3a has 5 rows. Replot with Phase 2 (9pts) + 3A (5pts) + 3B (5pts).

print("\n" + "="*60)
print("STEP 3: Regenerating pareto_all_phases.png")
print("="*60)

df2  = atomic_read_csv(f'{RESULTS}/fixed_rank_results.csv')
df3a = atomic_read_csv(f'{RESULTS}/adaptive_energy_results.csv').sort_values('tau')
df3b = atomic_read_csv(f'{RESULTS}/cwas_base_results.csv').sort_values('tau')

print(f'  Phase 2  rows: {len(df2)}')
print(f'  Phase 3A rows: {len(df3a)}')
print(f'  Phase 3B rows: {len(df3b)}')

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# ── Panel 1: Macro AUROC vs CR ──────────────────────────────────
ax = axes[0]
ax.plot(df2['compression_ratio'],  df2['test_macro_auroc'],
        'o-', color='steelblue', lw=2, ms=7, label='Phase 2: Fixed-Rank SVD')
ax.plot(df3a['compression_ratio'], df3a['test_macro_auroc'],
        's--', color='darkorange', lw=2, ms=7, label='Phase 3A: ARSVD (Energy-Threshold)')
ax.plot(df3b['compression_ratio'], df3b['test_macro_auroc'],
        '^-', color='crimson', lw=2, ms=8, label='Phase 3B: CWAS-Base (Gradient-Weighted)')

ax.axhline(0.9191, ls=':', color='gray', lw=1.5, label='Uncompressed Baseline (0.9191)')

# Annotate τ values
for _, r in df3a.iterrows():
    ax.annotate(f"τ={r['tau']:.2f}",
                (r['compression_ratio'], r['test_macro_auroc']),
                xytext=(4, -12), textcoords='offset points',
                fontsize=7, color='darkorange')
for _, r in df3b.iterrows():
    ax.annotate(f"τ={r['tau']:.2f}",
                (r['compression_ratio'], r['test_macro_auroc']),
                xytext=(4, 4), textcoords='offset points',
                fontsize=7, color='crimson')

ax.set_xlabel('Compression Ratio (×)', fontsize=13)
ax.set_ylabel('Test Macro AUROC', fontsize=13)
ax.set_title('CWAS vs Baselines — Pareto Frontier\n(PTB-XL 5-class, XResNet1d101)', fontsize=13)
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
ax.set_ylim([0.88, 0.940])

# ── Panel 2: MI AUROC (clinically critical class) ───────────────
ax2 = axes[1]
ax2.plot(df2['compression_ratio'],  df2['test_MI'],
         'o-', color='steelblue', lw=2, ms=7, label='Phase 2 — MI')
ax2.plot(df3a['compression_ratio'], df3a['test_MI'],
         's--', color='darkorange', lw=2, ms=7, label='Phase 3A — MI')
ax2.plot(df3b['compression_ratio'], df3b['test_MI'],
         '^-', color='crimson', lw=2, ms=8, label='Phase 3B — MI')
ax2.plot(df2['compression_ratio'],  df2['test_CD'],
         'o--', color='lightsteelblue', lw=1.5, ms=6, alpha=0.8, label='Phase 2 — CD')
ax2.plot(df3a['compression_ratio'], df3a['test_CD'],
         's:', color='moccasin', lw=1.5, ms=6, alpha=0.8, label='Phase 3A — CD')
ax2.plot(df3b['compression_ratio'], df3b['test_CD'],
         '^:', color='lightcoral', lw=1.5, ms=6, alpha=0.8, label='Phase 3B — CD')
ax2.axhline(0.9302, ls=':', color='steelblue', lw=1.2, alpha=0.5, label='Baseline MI (0.9302)')
ax2.axhline(0.8941, ls=':', color='gray',      lw=1.2, alpha=0.5, label='Baseline CD (0.8941)')

ax2.set_xlabel('Compression Ratio (×)', fontsize=13)
ax2.set_ylabel('Test AUROC', fontsize=13)
ax2.set_title('Clinically Critical Classes — MI & CD\nvs Compression Ratio', fontsize=13)
ax2.legend(fontsize=8, ncol=2)
ax2.grid(alpha=0.3)
ax2.set_ylim([0.86, 0.965])

fig.suptitle('BTP: CWAS vs Baselines — Phase 2 + Phase 3A + Phase 3B',
             fontsize=14, y=1.01)
fig.tight_layout()

buf = io.BytesIO()
fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
buf.seek(0)
with open(f'{RESULTS}/pareto_all_phases.png', 'wb') as f:
    f.write(buf.read())
print(f'  ✅ Saved: pareto_all_phases.png')
print(f'     Phase 2: {len(df2)} pts | Phase 3A: {len(df3a)} pts | Phase 3B: {len(df3b)} pts')
plt.show()


# ================================================================
# ██  STEP 4 — Drive clutter cleanup (~380 MB)
# ================================================================
# Deletes numbered duplicate .pt files. The originals (no number)
# are SAFE. Verify sizes below before proceeding.

print("\n" + "="*60)
print("STEP 4: Drive cleanup — verifying before deleting")
print("="*60)

# First verify originals exist and are the right size
originals = {
    f'{RESULTS}/xresnet_best.pt':              7.5e6,   # ~7.5MB
    f'{RESULTS}/xresnet1d101_pretrained.pth':  22.0e6,  # ~22MB
    f'{RESULTS}/xresnet_finetune_full.pt':     7.5e6,   # ~7.5MB (same as best)
}

print('\n  Verifying originals:')
safe_to_delete = True
for path, expected_min_size in originals.items():
    if os.path.exists(path):
        size = os.path.getsize(path)
        ok = size >= expected_min_size
        status = '✅' if ok else '⚠️ TOO SMALL'
        print(f'  {status} {os.path.basename(path)}: {size/1e6:.1f} MB')
        if not ok:
            safe_to_delete = False
    else:
        print(f'  ❌ MISSING: {os.path.basename(path)}')
        safe_to_delete = False

if not safe_to_delete:
    print('\n  ⛔ Originals not verified — SKIPPING DELETE for safety.')
    print('     Investigate the missing/small files before deleting duplicates.')
else:
    print('\n  Originals verified ✅ — proceeding with cleanup...')

    to_delete = [
        # xresnet_best numbered duplicates (1) through (11)
        *[f'{RESULTS}/xresnet_best ({i}).pt' for i in range(1, 12)],
        # xresnet1d101_pretrained numbered duplicates
        f'{RESULTS}/xresnet1d101_pretrained (1).pth',
        f'{RESULTS}/xresnet1d101_pretrained (2).pth',
        # xresnet_finetune_full numbered duplicates (2) through (13)
        *[f'{RESULTS}/xresnet_finetune_full ({i}).pt' for i in range(2, 14)],
        # stale CSV duplicate
        f'{RESULTS}/fixed_rank_results (1).csv',
        # src duplicates
        f'{SRC}/btp_utils (2).py',
        f'{SRC}/xresnet1d101 (2).py',
    ]

    total_freed = 0
    deleted = 0
    for path in to_delete:
        try:
            size = os.path.getsize(path) if os.path.exists(path) else 0
            os.remove(path)
            print(f'  🗑️  Deleted {os.path.basename(path)} ({size/1e6:.1f} MB)')
            total_freed += size
            deleted += 1
        except FileNotFoundError:
            print(f'  ⚠️  Not found (already gone): {os.path.basename(path)}')
        except Exception as e:
            print(f'  ❌  Error deleting {os.path.basename(path)}: {e}')

    print(f'\n  ✅ Cleanup done: {deleted} files deleted, ~{total_freed/1e6:.0f} MB freed')


# ================================================================
# ██  FINAL SUMMARY
# ================================================================
print("\n" + "="*60)
print("ALL STEPS COMPLETE — Drive Status Summary")
print("="*60)

print('\n📁 BTP/results/ key files:')
key_files = [
    'xresnet_best.pt', 'layer_energy.csv', 'normalization_stats.npz',
    'fixed_rank_results.csv', 'pareto_curve_fixed.png',
    'adaptive_energy_results.csv', 'cwas_base_results.csv',
    'pareto_all_phases.png',
]
for fname in key_files:
    path = f'{RESULTS}/{fname}'
    if os.path.exists(path):
        size = os.path.getsize(path) / 1024
        print(f'  ✅ {fname:<45} {size:>8.1f} KB')
    else:
        print(f'  ❌ MISSING: {fname}')

print('\n📁 BTP/src/ key files:')
key_src = [
    'btp_utils (1).py', 'xresnet1d101 (1).py',
    'session_startup.py', 'phase2_compress_fixed.py',
    'phase3a_compress_adaptive_energy.py', 'phase3b_cwas_base.py',
]
for fname in key_src:
    path = f'{SRC}/{fname}'
    if os.path.exists(path):
        size = os.path.getsize(path) / 1024
        print(f'  ✅ {fname:<45} {size:>8.1f} KB')
    else:
        print(f'  ❌ MISSING: {fname}')

print('\n📊 Results summary:')
for csv_name, phase in [
    ('fixed_rank_results.csv', 'Phase 2'),
    ('adaptive_energy_results.csv', 'Phase 3A'),
    ('cwas_base_results.csv', 'Phase 3B'),
]:
    try:
        df = atomic_read_csv(f'{RESULTS}/{csv_name}')
        print(f'  {phase}: {len(df)} rows in {csv_name}')
    except:
        print(f'  {phase}: ❌ {csv_name} missing or unreadable')

print('\n✅ Drive is fully updated. Ready for Phase 3C when you are.')
