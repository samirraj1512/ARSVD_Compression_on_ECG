# ================================================================
# session_startup.py
# BTP Standard Session Startup — run at the start of EVERY session
# Confirmed working as of Oct 13, 2026
# ================================================================
# ORDER: run this ENTIRE file as Cell 1 before any phase script.
# TIME:  ~15-25 min (copy step) + ~5 min (cache) on first run.
#        ~5 min on subsequent runs (data already local).
# ================================================================

import subprocess
subprocess.run(['pip', 'install', 'wfdb', '-q'])

from google.colab import drive
drive.mount('/content/drive')

import os, sys, io, time, importlib.util, copy, gc
import numpy as np, pandas as pd
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

# ── 1. Paths ──────────────────────────────────────────────────────
BASE       = '/content/drive/MyDrive/BTP'
DATA       = '/content/drive/MyDrive/PTB-XL_extracted/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3'
SRC        = f'{BASE}/src'
RESULTS    = f'{BASE}/results'
LOCAL_DATA = '/content/ptbxl'          # fast local SSD copy
CACHE      = '/content/ptbxl_cache.npz'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')
assert device.type == 'cuda', \
    "❌ No GPU! Go to Runtime → Change runtime type → T4 GPU → Save → re-run."
print(f'✅ GPU: {torch.cuda.get_device_name(0)}')

# ── 2. Copy PTB-XL to local SSD (MANDATORY every new runtime) ────
# WHY: wfdb reads from Drive FUSE = ~300ms/file × 21K = 4+ hours.
#      Local SSD reads = ~0.5ms/file. Copy once, then fast.
# NOTE: /content/ survives kernel restarts but resets on runtime disconnect.
need_copy = not os.path.exists(f'{LOCAL_DATA}/ptbxl_database.csv')
if need_copy:
    print('\n📦 Copying PTB-XL to local SSD (15-25 min, once per runtime)...')
    os.makedirs(LOCAL_DATA, exist_ok=True)
    subprocess.run(['cp', f'{DATA}/ptbxl_database.csv', f'{LOCAL_DATA}/ptbxl_database.csv'],
                   check=True)
    subprocess.run(['cp', f'{DATA}/scp_statements.csv', f'{LOCAL_DATA}/scp_statements.csv'],
                   check=True)
    r = subprocess.run(['cp', '-r', f'{DATA}/records100', f'{LOCAL_DATA}/records100'],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(f'  ⚠️ cp stderr: {r.stderr[:300]}')
    n_subdirs = len([d for d in os.listdir(f'{LOCAL_DATA}/records100')
                     if os.path.isdir(f'{LOCAL_DATA}/records100/{d}')])
    print(f'  ✅ Copy done. records100 subdirs: {n_subdirs}')
else:
    n_subdirs = len([d for d in os.listdir(f'{LOCAL_DATA}/records100')
                     if os.path.isdir(f'{LOCAL_DATA}/records100/{d}')])
    print(f'✅ Local data already present at {LOCAL_DATA}')
    print(f'   records100 subdirs: {n_subdirs}')

# ── 3. Load btp_utils (1).py ─────────────────────────────────────
# WHY (1).py: this is the CONFIRMED CORRECT 6.7KB version.
#   btp_utils.py (5.9KB) is older/incomplete — do NOT use.
#   btp_utils (2).py is 0KB empty/corrupted — do NOT use.
spec = importlib.util.spec_from_file_location("btp_utils", f"{SRC}/btp_utils (1).py")
btp  = importlib.util.module_from_spec(spec)
spec.loader.exec_module(btp)
print('✅ btp_utils (1).py loaded')

# ── 4. Build cache if not present ────────────────────────────────
# Cache format: signals[N,12,1000], labels[N,5], folds[N int8]
# Label rule: conf>=100.0 AND scp_df.diagnostic==1
# Records kept: ~17,220/21,799 (those with ≥1 valid label)
# Split: train(folds 1-8)=13,800 | val(fold 9)=1,709 | test(fold 10)=1,711
# CLASS_NAMES order in cache: [NORM, MI, STTC, CD, HYP]  ← different from dataset.py
if not os.path.exists(CACHE):
    print('\n🔄 Building cache (~3-8 min from local SSD)...')
    btp.build_dataset_cache()
    print(f'✅ Cache built: {CACHE}')
else:
    c = np.load(CACHE)
    print(f'✅ Cache exists: signals={c["signals"].shape}, '
          f'labels={c["labels"].shape}, folds={c["folds"].shape}')

# ── 5. DataLoaders ────────────────────────────────────────────────
# NOTE: make_dataloaders hardcodes num_workers=4 → triggers warning
#       but this is harmless. Do NOT try to suppress it.
train_loader, val_loader, test_loader = btp.make_dataloaders(
    CACHE, bs_train=64, bs_eval=256
)
print(f'✅ DataLoaders: Train={len(train_loader)} '
      f'Val={len(val_loader)} Test={len(test_loader)} batches')

# ── 6. Load XResNet1d101 ─────────────────────────────────────────
# WHY (1).py: xresnet1d101.py is 0.1KB essentially empty — do NOT use.
#             xresnet1d101 (2).py is a duplicate of (1) — use (1).
# CONSTRUCTOR: num_classes=5  (NOT n_classes=5 — that raises TypeError)
spec2 = importlib.util.spec_from_file_location(
    "xresnet1d101", f"{SRC}/xresnet1d101 (1).py"
)
mod2 = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(mod2)
XResNet1d101 = mod2.XResNet1d101
print(f'✅ XResNet1d101 loaded from xresnet1d101 (1).py')

def load_fresh_model():
    """
    Load uncompressed baseline model fresh from xresnet_best.pt.
    Call this at the start of EACH (tau, seed) iteration to ensure
    fair comparison across all runs.
    PRE-COMPRESSION AUROC will be ~0.79 (NOT a bug):
      xresnet_best.pt was trained with dataset.py class order [NORM,MI,CD,HYP,STTC]
      but cache uses btp_utils order [NORM,MI,STTC,CD,HYP] — 3 classes swapped.
      Fine-tuning (5 epochs) re-adapts the model → final AUROC is valid.
    """
    model = XResNet1d101(num_classes=5)
    ckpt  = torch.load(f'{RESULTS}/xresnet_best.pt', map_location='cpu')
    sd    = ckpt.get('model_state_dict', ckpt)
    model.load_state_dict(sd, strict=False)
    return model.to(device)

# Sanity check
_m = load_fresh_model()
n_params = sum(p.numel() for p in _m.parameters())
del _m
print(f'✅ Baseline model — {n_params:,} params')

print('\n🚀 Session ready. Proceed with Phase script.')
print(f'   BASE    = {BASE}')
print(f'   SRC     = {SRC}')
print(f'   RESULTS = {RESULTS}')
print(f'   device  = {device}')
