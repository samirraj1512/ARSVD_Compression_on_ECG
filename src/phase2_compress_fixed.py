
# Phase 2 — Fixed-Rank Compression Sweep
# Project: CWAS on PTB-XL ECG Classification
# Run on Google Colab with T4/A100 GPU + Drive mounted
# 
# FIXES APPLIED:
#   - DATA path includes full subfolder name
#   - diagnostic_class (not diagnostic_superclass)
#   - .float() cast on inputs in evaluate() and finetune()
#   - No folds= keyword arg in PTBXLDataset calls
#
# NOTE: This uses wfdb direct Drive reads (~2.5 hr/ratio).
#       For Phase 3+, use the dataset cache trick instead.
#       See phase3_cache_and_compress.py for the fast version.

import subprocess
subprocess.run(["pip", "install", "wfdb", "-q"])

from google.colab import drive
drive.mount("/content/drive")

import os, sys, io, ast, warnings
import numpy as np, pandas as pd, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import roc_auc_score
import wfdb

warnings.filterwarnings("ignore")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE     = "/content/drive/MyDrive/BTP"
DATA     = "/content/drive/MyDrive/PTB-XL_extracted/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
RESULTS  = f"{BASE}/results"
CKPT_DIR = f"{RESULTS}/fixed_rank_checkpoints"
CSV_OUT  = f"{RESULTS}/fixed_rank_results.csv"
BASELINE = f"{RESULTS}/xresnet_best.pt"
NORM_NPZ = f"{RESULTS}/normalization_stats.npz"
os.makedirs(CKPT_DIR, exist_ok=True)

# ── MODEL ──────────────────────────────────────────────────────────
class ConvLayer(nn.Sequential):
    def __init__(self, ni, nf, ks=1, stride=1, act=True):
        layers = [nn.Conv1d(ni, nf, kernel_size=ks, stride=stride, padding=ks//2, bias=False), nn.BatchNorm1d(nf)]
        if act: layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)

class ResBlock(nn.Module):
    SQUEEZE, EXPAND = 64, 256
    def __init__(self, ni, stride=1):
        super().__init__()
        sq, ex = self.SQUEEZE, self.EXPAND
        _convs = nn.Sequential(ConvLayer(ni, sq, ks=1), ConvLayer(sq, sq, ks=5, stride=stride), ConvLayer(sq, ex, ks=1, act=False))
        self.convs = _convs
        self.convpath = nn.Sequential(_convs)
        shortcut = []
        if stride != 1: shortcut.append(nn.AvgPool1d(2, ceil_mode=True))
        if ni != ex: shortcut.append(ConvLayer(ni, ex, ks=1, act=False))
        self.idpath = nn.Sequential(*shortcut)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x): return self.act(self.convpath(x) + self.idpath(x))

class AdaptiveConcatPool1d(nn.Module):
    def forward(self, x): return torch.cat([x.max(dim=-1).values.unsqueeze(-1), x.mean(dim=-1).unsqueeze(-1)], dim=1)

def _make_group(n, first_ni, first_stride):
    return nn.Sequential(*[ResBlock(first_ni if i==0 else 256, first_stride if i==0 else 1) for i in range(n)])

def build_xresnet1d101(n_classes=5):
    return nn.Sequential(
        ConvLayer(12,32,ks=5), ConvLayer(32,32,ks=5), ConvLayer(32,64,ks=5), nn.MaxPool1d(3,stride=2,padding=1),
        _make_group(3,64,1), _make_group(4,256,2), _make_group(23,256,2), _make_group(3,256,2),
        nn.Sequential(AdaptiveConcatPool1d(), nn.Flatten(), nn.BatchNorm1d(512), nn.Dropout(0.25),
                      nn.Linear(512,128), nn.ReLU(inplace=True), nn.BatchNorm1d(128), nn.Dropout(0.5), nn.Linear(128,n_classes)))

def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device)
    model = build_xresnet1d101().to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model, ckpt.get("epoch",-1), ckpt.get("val_auc",-1)

# ── DATASET ─────────────────────────────────────────────────────────
_norm = np.load(NORM_NPZ)
NORM_MEAN = torch.tensor(_norm["mean"], dtype=torch.float32)
NORM_STD  = torch.tensor(_norm["std"],  dtype=torch.float32)
SUPERCLASSES = ["NORM","MI","STTC","CD","HYP"]

def preprocess_signal_inline(x, fs=100):
    x = x.T.astype(np.float32); x = np.nan_to_num(x)
    sos = butter(5, 0.5, btype="high", fs=fs, output="sos")
    x = sosfiltfilt(sos, x, axis=-1).astype(np.float32)
    pl = np.stack([np.convolve(lead, np.ones(2)/2, "same") for lead in x])
    return x - pl

class PTBXLDataset(Dataset):
    def __init__(self, db_path, data_path, folds, norm_mean, norm_std):
        db = pd.read_csv(os.path.join(db_path,"ptbxl_database.csv"), index_col="ecg_id")
        scp_df = pd.read_csv(os.path.join(db_path,"scp_statements.csv"), index_col=0)
        scp_df = scp_df[scp_df.diagnostic==1]
        scp_to_super = {code: row["diagnostic_class"] for code,row in scp_df.iterrows()
                        if isinstance(row.get("diagnostic_class",""),str) and row["diagnostic_class"] in SUPERCLASSES}
        self.data_path=data_path; self.norm_mean=norm_mean; self.norm_std=norm_std; self.records=[]
        for ecg_id,row in db[db.strat_fold.isin(folds)].iterrows():
            try: codes=ast.literal_eval(row.scp_codes)
            except: continue
            label=np.zeros(5,dtype=np.float32)
            for code,conf in codes.items():
                if conf>=100.0 and code in scp_to_super: label[SUPERCLASSES.index(scp_to_super[code])]=1.0
            if label.sum()==0: continue
            self.records.append((os.path.join(data_path,row.filename_lr),label))
        print(f"  Fold {sorted(folds)}: {len(self.records)} records")
    def __len__(self): return len(self.records)
    def __getitem__(self,i):
        path,label=self.records[i]
        try:
            rec=wfdb.rdrecord(path); sig=preprocess_signal_inline(rec.p_signal)
            sig=torch.tensor(sig,dtype=torch.float32)
            sig=(sig-self.norm_mean[:,None])/(self.norm_std[:,None]+1e-8)
        except: sig=torch.zeros(12,1000,dtype=torch.float32)
        return sig,torch.tensor(label)

# ── COMPRESSION ─────────────────────────────────────────────────────
EXCLUDE_KEYS = {"8.8.weight"}

def apply_fixed_rank_compression(model, rank_ratio):
    stats={}
    for name,param in model.named_parameters():
        if not name.endswith(".weight") or ".convpath." in name or name in EXCLUDE_KEYS or param.dim()<2: continue
        orig=param.data.shape; W=param.data.reshape(orig[0],-1).float()
        m,n=W.shape; max_r=min(m,n); k=max(1,round(rank_ratio*max_r))
        U,S,Vt=torch.linalg.svd(W.cpu(),full_matrices=False)
        et=(S**2).sum().item(); ek=(S[:k]**2).sum().item()
        W_approx=((U[:,:k]*S[:k])@Vt[:k,:]).to(param.device).to(param.dtype)
        with torch.no_grad(): param.data.copy_(W_approx.reshape(orig))
        stats[name]={"k":k,"max_rank":max_r,"energy_kept":ek/(et+1e-12)}
    return stats

# ── TRAIN / EVAL ────────────────────────────────────────────────────
def evaluate(model, loader, device):
    model.eval(); all_p,all_l=[],[]
    with torch.no_grad():
        for x,y in loader:
            all_p.append(torch.sigmoid(model(x.to(device).float())).cpu().numpy()); all_l.append(y.numpy())
    p=np.concatenate(all_p); l=np.concatenate(all_l)
    pc=[roc_auc_score(l[:,i],p[:,i]) for i in range(5)]
    return float(np.mean(pc)),pc

def finetune(model, tr_dl, val_dl, n_epochs, lr, ckpt_dir, device):
    opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=1e-5)
    loss_fn=nn.BCEWithLogitsLoss(); best_val,best_state=-1,None
    for ep in range(1,n_epochs+1):
        model.train(); tot,nb=0.0,0
        for x,y in tr_dl:
            x,y=x.to(device).float(),y.to(device); opt.zero_grad()
            loss=loss_fn(model(x),y); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); tot+=loss.item(); nb+=1
        val_macro,_=evaluate(model,val_dl,device)
        print(f"  ep {ep:02d}  loss={tot/nb:.4f}  val_AUROC={val_macro:.4f}")
        buf=io.BytesIO(); torch.save({"epoch":ep,"val_auc":val_macro,"model_state_dict":model.state_dict(),"optimizer_state_dict":opt.state_dict()},buf)
        buf.seek(0)
        with open(f"{ckpt_dir}/ep{ep:02d}.pt","wb") as f: f.write(buf.read())
        if val_macro>best_val: best_val=val_macro; best_state={k:v.clone() for k,v in model.state_dict().items()}
    return best_state,best_val

# ── SWEEP ───────────────────────────────────────────────────────────
RANK_RATIOS=[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]; SEEDS=[42]; N_EPOCHS=5; LR=1e-4

_m,_ep,_auc=load_checkpoint(BASELINE,device)
print(f"Checkpoint: epoch {_ep}, val AUROC {_auc:.4f}"); del _m

tr_ds=PTBXLDataset(DATA,DATA,list(range(1,9)),NORM_MEAN,NORM_STD)
val_ds=PTBXLDataset(DATA,DATA,[9],NORM_MEAN,NORM_STD)
test_ds=PTBXLDataset(DATA,DATA,[10],NORM_MEAN,NORM_STD)
tr_dl=DataLoader(tr_ds,batch_size=64,shuffle=True,num_workers=2,pin_memory=True)
val_dl=DataLoader(val_ds,batch_size=128,shuffle=False,num_workers=2)
test_dl=DataLoader(test_ds,batch_size=128,shuffle=False,num_workers=2)

results_df=pd.read_csv(CSV_OUT) if os.path.exists(CSV_OUT) else pd.DataFrame()
for seed in SEEDS:
    for ratio in RANK_RATIOS:
        if len(results_df)>0 and ((results_df.rank_ratio==ratio)&(results_df.seed==seed)).any():
            print(f"skip ratio={ratio} seed={seed}"); continue
        print(f"\n=== RATIO={ratio} SEED={seed} ===")
        torch.manual_seed(seed); np.random.seed(seed)
        model,_,_=load_checkpoint(BASELINE,device)
        stats=apply_fixed_rank_compression(model,ratio)
        avg_e=np.mean([v["energy_kept"] for v in stats.values()])
        print(f"  Compressed {len(stats)} layers | avg energy kept={avg_e*100:.1f}%")
        pre_macro,pre_pc=evaluate(model,test_dl,device)
        print(f"  Pre-FT AUROC: {pre_macro:.4f}")
        run_dir=f"{CKPT_DIR}/r{int(ratio*100):02d}_s{seed}"; os.makedirs(run_dir,exist_ok=True)
        best_state,best_val=finetune(model,tr_dl,val_dl,N_EPOCHS,LR,run_dir,device)
        model.load_state_dict(best_state)
        test_macro,test_pc=evaluate(model,test_dl,device)
        print(f"  Post-FT AUROC: {test_macro:.4f}")
        row={"rank_ratio":ratio,"seed":seed,"n_layers_compressed":len(stats),"avg_energy_kept":round(avg_e,4),
             "pre_finetune_auroc":round(pre_macro,4),"test_macro_auroc":round(test_macro,4),"best_val_auroc":round(best_val,4),
             **{f"test_{c}":round(auc,4) for c,auc in zip(SUPERCLASSES,test_pc)}}
        results_df=pd.concat([results_df,pd.DataFrame([row])],ignore_index=True)
        buf=io.BytesIO(); results_df.to_csv(buf,index=False); buf.seek(0)
        with open(CSV_OUT,"wb") as f: f.write(buf.read())
        print(f"  Saved CSV ({len(results_df)} rows)")

print("\nDone!"); print(results_df[["rank_ratio","pre_finetune_auroc","test_macro_auroc"]].to_string(index=False))
