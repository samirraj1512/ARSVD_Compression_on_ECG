#!/usr/bin/env python3
"""
Phase 4 — Per-layer × Per-class Importance Heatmap
===================================================
WHY: Interpretability figure for the paper.
     Shows which network layers are tuned to which diagnostic classes.
     Proves that natural gradient importance != clinical severity,
     which is the core motivation for CWAS-Clinical.

KEY FINDINGS (Oct 19, 2026):
  - CD has a STRONG hotspot at layers 60-80 (Group 6, blocks 6.12-6.17):
    CD_norm=1.000, dominance=+0.68-0.70
  - MI is DIFFUSE — no single hotspot (dominance=+0.032 max)
  - Gradient importance order: CD(0.092) > HYP(0.040) > NORM(0.038) >
    STTC(0.035) > MI(0.021)  ← CONTRADICTS clinical severity order
    This contradiction motivates clinical alpha weights in CWAS-Clinical.
  - Most compressible: 6.13.convs.0.0 (max_importance=0.006)

OUTPUTS:
  results/layer_class_importance_heatmap.png  — publishable figure
  results/layer_class_importance.npy          — raw [104 x 5] matrix
"""

import importlib.util, os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from io import BytesIO

# ── config ───────────────────────────────────────────────────
BASE    = '/content/drive/MyDrive/BTP'
SRC     = f'{BASE}/src'
RESULTS = f'{BASE}/results'
CACHE   = '/content/ptbxl_cache.npz'
N_CAL_BATCHES = 4
CLASS_NAMES   = ['NORM', 'MI', 'STTC', 'CD', 'HYP']  # btp_utils cache order

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ── imports ──────────────────────────────────────────────────
spec = importlib.util.spec_from_file_location("xresnet1d101", f"{SRC}/xresnet1d101 (1).py")
mod  = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
XResNet1d101 = mod.XResNet1d101

spec2 = importlib.util.spec_from_file_location("btp_utils", f"{SRC}/btp_utils (1).py")
mod2  = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(mod2)

# ── load model + data ─────────────────────────────────────────
model = XResNet1d101(num_classes=5).to(device)
ckpt  = torch.load(f'{RESULTS}/xresnet_best.pt', map_location=device, weights_only=False)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
print("✅ Model loaded")

train_dl, val_dl, test_dl = mod2.make_dataloaders(CACHE)
print(f"Train batches: {len(train_dl)}")

# ── collect compressible layers ───────────────────────────────
import torch.nn as nn
layers, layer_names = [], []
for name, mod_l in model.named_modules():
    if isinstance(mod_l, (nn.Conv1d, nn.Linear)):
        W = mod_l.weight.data
        m = W.shape[0]; n = W.reshape(m, -1).shape[1]
        if min(m, n) < 2: continue
        if name == '8.8': continue
        if 'convpath' in name: continue
        layers.append(mod_l); layer_names.append(name)
print(f"Compressible layers: {len(layers)}")

# ── pre-compute SVD ───────────────────────────────────────────
print("Computing SVD for all layers...", end=' ', flush=True)
Us, Vts = [], []
for layer in layers:
    W_2d = layer.weight.data.float().reshape(layer.weight.shape[0], -1)
    U, S, Vt = torch.linalg.svd(W_2d, full_matrices=False)
    Us.append(U.detach()); Vts.append(Vt.detach())
print("done")

# ── calibration ───────────────────────────────────────────────
N_layers  = len(layers)
N_classes = 5
importance_raw = np.zeros((N_layers, N_classes), dtype=np.float64)
cal_iter = iter(train_dl)

for batch_idx in range(N_CAL_BATCHES):
    x, y = next(cal_iter)
    x, y = x.to(device).float(), y.to(device).float()
    for c in range(N_classes):
        model.zero_grad()
        loss_c = F.binary_cross_entropy_with_logits(model(x)[:, c], y[:, c])
        loss_c.backward()
        for li, (layer, U, Vt) in enumerate(zip(layers, Us, Vts)):
            if layer.weight.grad is None: continue
            G = layer.weight.grad.data.reshape(layer.weight.shape[0], -1).float()
            importance_raw[li, c] += (U.T @ G @ Vt.T).diag().abs().sum().item()
    print(f"  Batch {batch_idx+1}/{N_CAL_BATCHES} done")

model.zero_grad()
importance_raw /= N_CAL_BATCHES
print(f"✅ Calibration done — shape: {importance_raw.shape}")

# ── normalise ─────────────────────────────────────────────────
importance_norm = importance_raw / (importance_raw.max(axis=1, keepdims=True) + 1e-12)
np.save(f'{RESULTS}/layer_class_importance.npy', importance_raw)
print("✅ Raw matrix saved")

# ── group labels ─────────────────────────────────────────────
def get_group(name):
    top = name.split('.')[0]
    if not top.isdigit(): return '?'
    top = int(top)
    if top in (0,1,2): return 'Stem'
    if top == 3:        return 'Grp3'
    if top == 4:        return 'Grp4'
    if top == 5:        return 'Grp5'
    if top == 6:        return 'Grp6'
    if top == 7:        return 'Grp7'
    if top == 8:        return 'Head'
    return '?'

groups = [get_group(n) for n in layer_names]
group_boundaries = []
prev_g = None
for i, g in enumerate(groups):
    if g != prev_g: group_boundaries.append((i, g)); prev_g = g

# ── plot ──────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(22, 6),
                         gridspec_kw={'width_ratios': [3, 1]})

ax = axes[0]
im = ax.imshow(importance_norm.T, aspect='auto', cmap='YlOrRd',
               vmin=0, vmax=1, interpolation='nearest')
ax.set_yticks(range(N_classes)); ax.set_yticklabels(CLASS_NAMES, fontsize=13, fontweight='bold')
ax.set_xticks(range(0, N_layers, 10)); ax.set_xticklabels(range(0, N_layers, 10), fontsize=9)
ax.set_xlabel('Layer index (grouped by model section)', fontsize=12)
ax.set_ylabel('Diagnostic Class', fontsize=12)
ax.set_title('Per-layer × Per-class Clinical Importance\n'
             '(row-normalised: relative class preference per layer)',
             fontsize=12, fontweight='bold', pad=30)

for idx, (pos, label) in enumerate(group_boundaries):
    ax.axvline(pos - 0.5, color='white', linewidth=2.0, alpha=0.9)
    next_pos = group_boundaries[idx+1][0] if idx+1 < len(group_boundaries) else N_layers
    ax.annotate(label, xy=((pos+next_pos)/2, -0.5), xycoords=('data','axes fraction'),
                xytext=(0, 20), textcoords='offset points',
                ha='center', va='bottom', fontsize=9, color='navy',
                fontweight='bold', annotation_clip=False)

fig.colorbar(im, ax=ax, fraction=0.015, pad=0.02).set_label(
    'Relative importance (normalised per layer)', fontsize=9)

# Highlight CD hotspot
cd_row = CLASS_NAMES.index('CD')
rect = plt.Rectangle((59.5, cd_row-0.5), 20, 1,
                      linewidth=2, edgecolor='cyan', facecolor='none', linestyle='--')
ax.add_patch(rect)
ax.annotate('CD hotspot\n(layers 60-80)', xy=(70, cd_row),
            xytext=(80, 1.5), fontsize=8, color='cyan', fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='cyan', lw=1.5))

ax2 = axes[1]
mean_raw = importance_raw.mean(axis=0)
colors = ['#4CAF50', '#F44336', '#2196F3', '#FF9800', '#9C27B0']
bars = ax2.barh(CLASS_NAMES, mean_raw, color=colors, edgecolor='white', height=0.6)
ax2.set_xlabel('Mean gradient importance\n(avg over all layers)', fontsize=10)
ax2.set_title('Class-level\nImportance', fontsize=12, fontweight='bold', pad=30)
ax2.tick_params(axis='y', labelsize=12); ax2.grid(axis='x', alpha=0.3)
for bar, val in zip(bars, mean_raw):
    ax2.text(bar.get_width()+mean_raw.max()*0.02, bar.get_y()+bar.get_height()/2,
             f'{val:.4f}', va='center', fontsize=10)
alpha_weights = {'NORM':1.0,'MI':5.0,'STTC':2.5,'CD':3.0,'HYP':2.0}
for i, cls in enumerate(CLASS_NAMES):
    ax2.text(mean_raw.max()*1.55, i, f'α={alpha_weights[cls]}×',
             va='center', ha='left', fontsize=9, color='dimgray')
ax2.set_xlim(0, mean_raw.max()*1.8)

plt.subplots_adjust(top=0.82, bottom=0.12, left=0.05, right=0.97, wspace=0.25)
fig.suptitle('CWAS-Clinical: Layer Importance Decomposition by Diagnostic Class\n'
             'XResNet1d101 (104 layers) | PTB-XL 5-class | 256 calibration samples',
             fontsize=13, fontweight='bold', y=0.97)

buf = BytesIO()
fig.savefig(buf, dpi=150, bbox_inches='tight', facecolor='white')
buf.seek(0)
with open(f'{RESULTS}/layer_class_importance_heatmap.png', 'wb') as f: f.write(buf.read())
print("✅ Saved: layer_class_importance_heatmap.png")
plt.show()

# ── summary ───────────────────────────────────────────────────
print("\n── Most MI-dominant layers (top 5) ──────────────────")
mi_dom = importance_norm[:,CLASS_NAMES.index('MI')] - importance_norm.mean(axis=1)
for rank, li in enumerate(np.argsort(mi_dom)[::-1][:5]):
    print(f"  #{rank+1}  Layer {li:3d}  {layer_names[li]:35s}  MI_norm={importance_norm[li,1]:.3f}  dominance={mi_dom[li]:+.3f}")

print("\n── Most CD-dominant layers (top 5) ──────────────────")
cd_dom = importance_norm[:,CLASS_NAMES.index('CD')] - importance_norm.mean(axis=1)
for rank, li in enumerate(np.argsort(cd_dom)[::-1][:5]):
    print(f"  #{rank+1}  Layer {li:3d}  {layer_names[li]:35s}  CD_norm={importance_norm[li,3]:.3f}  dominance={cd_dom[li]:+.3f}")

print("\n── Most compressible (lowest max importance, top 5) ──")
for li in np.argsort(importance_raw.max(axis=1))[:5]:
    print(f"  Layer {li:3d}  {layer_names[li]:35s}  max={importance_raw.max(axis=1)[li]:.4f}")

print("\n✅ Phase 4 Heatmap COMPLETE")
