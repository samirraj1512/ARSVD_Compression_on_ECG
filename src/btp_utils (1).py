# ════════════════════════════════════════════════════════════════
# btp_utils.py — BTP Utility Scripts
# Import at start of any Colab session:
#   import sys; sys.path.insert(0, "/content/drive/MyDrive/BTP/src")
#   from btp_utils import *; session_health_check()
# ════════════════════════════════════════════════════════════════

import os, io, numpy as np, pandas as pd, torch
from torch.utils.data import Dataset, DataLoader

BASE    = "/content/drive/MyDrive/BTP"
DATA    = "/content/drive/MyDrive/PTB-XL_extracted/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
RESULTS = f"{BASE}/results"
CACHE   = "/content/ptbxl_cache.npz"


# ── 1. SAFE SAVE TO DRIVE ────────────────────────────────────────
def save_to_drive(obj, path, mode="torch"):
    """Atomic write via in-memory buffer — avoids Drive FUSE corruption."""
    buf = io.BytesIO()
    if mode == "torch":   torch.save(obj, buf)
    elif mode == "csv":   obj.to_csv(buf, index=False)
    elif mode == "bytes": buf.write(obj)
    buf.seek(0)
    with open(path, "wb") as f: f.write(buf.read())
    print(f"Saved: {path} ({os.path.getsize(path)/1024:.1f} KB)")


# ── 2. SESSION HEALTH CHECK ──────────────────────────────────────
def session_health_check():
    print("="*55)
    print(f"PyTorch : {torch.__version__}")
    cuda_ok = torch.cuda.is_available()
    print(f"CUDA    : {cuda_ok} | {torch.cuda.get_device_name(0) if cuda_ok else 'CPU only'}")
    print(f"Drive   : {'OK' if os.path.exists('/content/drive/MyDrive') else 'NOT MOUNTED'}")
    print(f"BASE    : {'OK' if os.path.exists(BASE) else 'MISSING'}")
    print(f"DATA    : {'OK' if os.path.exists(DATA) else 'MISSING'}")
    ckpt = f"{RESULTS}/xresnet_best.pt"
    if os.path.exists(ckpt): print(f"Baseline: OK ({os.path.getsize(ckpt)/1e6:.1f} MB)")
    else: print("Baseline: MISSING")
    csv = f"{RESULTS}/fixed_rank_results.csv"
    if os.path.exists(csv):
        df = pd.read_csv(csv)
        print(f"Phase2 CSV: OK ({len(df)} rows)")
    print(f"Cache   : {'EXISTS — fast training ready' if os.path.exists(CACHE) else 'NOT BUILT — run build_dataset_cache()'}")
    print("="*55)


# ── 3. DATASET CACHE (build once per session) ────────────────────
def build_dataset_cache(force=False):
    import ast, wfdb
    from scipy.signal import butter, sosfiltfilt
    if os.path.exists(CACHE) and not force:
        print(f"Cache exists: {CACHE}")
        return CACHE
    print("Building cache (~5-10 min) ...")
    _n = np.load(f"{RESULTS}/normalization_stats.npz")
    mean, std = _n["mean"][:, None], _n["std"][:, None]
    db = pd.read_csv(f"{DATA}/ptbxl_database.csv", index_col="ecg_id")
    scp_df = pd.read_csv(f"{DATA}/scp_statements.csv", index_col=0)
    scp_df = scp_df[scp_df.diagnostic == 1]
    SC = ["NORM","MI","STTC","CD","HYP"]
    scp_map = {c: row["diagnostic_class"] for c, row in scp_df.iterrows()
               if isinstance(row.get("diagnostic_class",""), str) and row["diagnostic_class"] in SC}
    def preprocess(x):
        x = x.T.astype(np.float32); x = np.nan_to_num(x)
        sos = butter(5, 0.5, btype="high", fs=100, output="sos")
        x = sosfiltfilt(sos, x, axis=-1).astype(np.float32)
        pl = np.stack([np.convolve(l, np.ones(2)/2, "same") for l in x])
        return ((x - pl - mean) / (std + 1e-8)).astype(np.float32)
    sigs, labs, folds = [], [], []
    for i, (_, row) in enumerate(db.iterrows()):
        try:
            codes = ast.literal_eval(row.scp_codes)
            label = np.zeros(5, dtype=np.float32)
            for code, conf in codes.items():
                if conf >= 100.0 and code in scp_map:
                    label[SC.index(scp_map[code])] = 1.0
            if label.sum() == 0: continue
            rec = wfdb.rdrecord(f"{DATA}/{row.filename_lr}")
            sigs.append(preprocess(rec.p_signal))
            labs.append(label); folds.append(int(row.strat_fold))
        except Exception: continue
        if (i+1) % 3000 == 0: print(f"  {i+1}/{len(db)} records ...")
    np.savez_compressed(CACHE, signals=np.stack(sigs),
                        labels=np.stack(labs), folds=np.array(folds, dtype=np.int8))
    print(f"Cache built: {len(sigs)} records -> {CACHE}")
    return CACHE


# ── 4. CACHED DATASET + DATALOADERS ─────────────────────────────
class CachedPTBXL(Dataset):
    def __init__(self, cache_path, folds):
        data = np.load(cache_path)
        mask = np.isin(data["folds"], folds)
        self.signals = data["signals"][mask]
        self.labels  = data["labels"][mask]
        print(f"  Fold {sorted(folds)}: {len(self.signals)} records")
    def __len__(self): return len(self.signals)
    def __getitem__(self, i):
        return torch.from_numpy(self.signals[i]), torch.from_numpy(self.labels[i])

def make_dataloaders(cache_path, bs_train=64, bs_eval=256):
    tr  = CachedPTBXL(cache_path, list(range(1,9)))
    val = CachedPTBXL(cache_path, [9])
    tst = CachedPTBXL(cache_path, [10])
    tr_dl  = DataLoader(tr,  batch_size=bs_train, shuffle=True,  num_workers=4, pin_memory=True)
    val_dl = DataLoader(val, batch_size=bs_eval,  shuffle=False, num_workers=4)
    tst_dl = DataLoader(tst, batch_size=bs_eval,  shuffle=False, num_workers=4)
    print(f"Batches: Train={len(tr_dl)} Val={len(val_dl)} Test={len(tst_dl)}")
    return tr_dl, val_dl, tst_dl


# ── 5. GITHUB PUSH (end of project only) ────────────────────────
def github_push(token, commit_msg="BTP project update"):
    import subprocess
    repo = f"https://{token}@github.com/samirraj1512/ARSVD_Compression_on_ECG.git"
    cmds = [
        f"git clone {repo} /content/repo",
        f"cp -r {BASE}/src/* /content/repo/src/",
        "cd /content/repo && git add -A",
        f'cd /content/repo && git commit -m "{commit_msg}"',
        "cd /content/repo && git push",
    ]
    for cmd in cmds:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        print(r.stdout or r.stderr)


# ── 6. PRINT INTERVIEW NOTES ─────────────────────────────────────
def print_interview_prep():
    path = "/content/drive/MyDrive/BTP/README_INTERVIEW_PREP.md"
    if os.path.exists(path):
        with open(path) as f: print(f.read())
    else:
        print("File not found on Drive. Check BTP folder.")
