"""
phase1_spectra_analysis.py
==========================
Phase 1: Mathematical Profiling — Singular Value Spectra of XResNet1d101

PURPOSE:
  For every compressible layer in the trained baseline model, compute the SVD
  and record the singular value spectrum + cumulative energy curve.
  Outputs:
    - results/layer_energy.csv   (per-layer rank statistics)
    - results/spectra_plots/     (one PNG per layer: spectrum + cumulative energy)

NOTE:
  layer_energy.csv and spectra_plots/ already exist on Drive from the original
  run. This script is here for REPRODUCIBILITY — it documents exactly how
  those files were generated. You do NOT need to re-run it unless you want to
  regenerate the plots.

PREREQUISITE:
  Run session_startup.py first. It provides:
    DRIVE, SRC, RESULTS, model, train_dl, val_dl, test_dl
  (all as globals in the Colab notebook namespace)

USAGE:
  Paste into a new Colab cell and run AFTER session_startup.py has completed.
"""

import os
import math
from io import BytesIO

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for Colab)
import matplotlib.pyplot as plt

# ── globals expected from session_startup.py ──────────────────────────────────
# DRIVE, SRC, RESULTS, model  (already defined in notebook namespace)

RESULTS = f"{DRIVE}/results"            # e.g. /content/drive/MyDrive/BTP/results
PLOT_DIR = f"{RESULTS}/spectra_plots"
os.makedirs(PLOT_DIR, exist_ok=True)
# force-flush the directory on Drive FUSE
open(f"{PLOT_DIR}/.keep", "w").write("ok")

# Energy thresholds we track per layer (matches Phase 3A/3B sweep)
THRESHOLDS = [0.80, 0.85, 0.90, 0.95, 0.99]


# ── helpers ───────────────────────────────────────────────────────────────────

def layer_to_2d(weight: torch.Tensor):
    """
    Flatten a weight tensor to a 2D matrix for SVD.
      Conv1d [C_out, C_in, K] → [C_out, C_in*K]    (Denton 2014 matricization)
      Linear [out, in]         → [out, in]            (no reshape needed)
    Returns (W_2d, original_shape).
    """
    shape = weight.shape
    if weight.dim() == 3:                          # Conv1d
        W_2d = weight.reshape(shape[0], -1)
    elif weight.dim() == 2:                        # Linear
        W_2d = weight
    else:
        raise ValueError(f"Unsupported weight dim: {weight.dim()}")
    return W_2d.float(), shape


def compute_svd_stats(W_2d: torch.Tensor):
    """
    Full (economy) SVD + cumulative energy fractions.
    Returns: U, S, Vt, cumulative_energy  (all CPU tensors / numpy arrays).
    """
    U, S, Vt = torch.linalg.svd(W_2d, full_matrices=False)
    energy = S ** 2
    cum_energy = torch.cumsum(energy, dim=0) / energy.sum()
    return U, S.cpu().numpy(), Vt, cum_energy.cpu().numpy()


def rank_at_threshold(cum_energy: np.ndarray, tau: float) -> int:
    """
    Minimum k such that cum_energy[k-1] >= tau.
    Returns k in [1, len(cum_energy)].
    """
    hits = np.where(cum_energy >= tau)[0]
    return int(hits[0]) + 1 if len(hits) > 0 else len(cum_energy)


def compression_ratio_for_rank(rows: int, cols: int, k: int,
                                total_orig_params: int) -> float:
    """
    Single-layer CR contribution used in the overall model CR.
    CR = total_orig / total_compressed  but here we compute the per-layer
    compressed param count: k*(rows + cols).
    Returned value is the *layer-level* CR = rows*cols / (k*(rows+cols)).
    """
    orig = rows * cols
    comp = k * (rows + cols)
    return orig / comp if comp > 0 else float("inf")


def plot_layer_spectra(name: str, S: np.ndarray, cum_energy: np.ndarray,
                       save_path: str):
    """
    Two-panel plot:
      Left  — singular values (log scale) vs component index
      Right — cumulative energy vs component index, with threshold lines
    """
    max_rank = len(S)
    idx = np.arange(1, max_rank + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Layer: {name}  (rank={max_rank})", fontsize=11)

    # --- Left: singular value spectrum ---
    ax1.semilogy(idx, S, linewidth=1.2)
    ax1.set_xlabel("Component index")
    ax1.set_ylabel("Singular value (log scale)")
    ax1.set_title("Singular Value Spectrum")
    ax1.grid(True, which="both", alpha=0.3)

    # --- Right: cumulative energy ---
    ax2.plot(idx, cum_energy * 100, linewidth=1.2)
    colors = ["#e41a1c", "#ff7f00", "#4daf4a", "#377eb8", "#984ea3"]
    for tau, col in zip(THRESHOLDS, colors):
        k = rank_at_threshold(cum_energy, tau)
        ax2.axhline(y=tau * 100, color=col, linestyle="--",
                    linewidth=0.8, alpha=0.7, label=f"τ={tau:.0%} → k={k}")
        ax2.axvline(x=k, color=col, linestyle=":", linewidth=0.8, alpha=0.5)
    ax2.set_xlabel("Component index")
    ax2.set_ylabel("Cumulative energy (%)")
    ax2.set_title("Cumulative Energy")
    ax2.legend(fontsize=7, loc="lower right")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=90, bbox_inches="tight")
    plt.close(fig)


# ── main analysis loop ────────────────────────────────────────────────────────

def run_phase1_spectra(model, results_dir: str, plot_dir: str):
    """
    Iterate over all compressible layers in `model`, compute SVD stats,
    save plots, and return a DataFrame with per-layer statistics.
    """
    model.eval()
    rows_list = []
    seen_names = set()           # deduplicate convpath aliases

    for full_name, module in model.named_modules():
        # Only process Conv1d and Linear (same set as Phase 2/3)
        if not isinstance(module, (torch.nn.Conv1d, torch.nn.Linear)):
            continue

        # Skip the final classifier layer (8.8.weight — max_rank=5, CR<1)
        if "8.8" in full_name:
            print(f"  [SKIP] {full_name}  — classifier layer (rank=5)")
            continue

        # Deduplicate: XResNet1d101 exposes some layers under both
        # `convpath.*` and `convs.*` names — same tensor, so skip duplicates
        weight = module.weight.detach().cpu()
        tensor_id = id(weight.storage())
        if tensor_id in seen_names:
            continue
        seen_names.add(tensor_id)

        layer_type = "Conv1d" if isinstance(module, torch.nn.Conv1d) else "Linear"
        shape_str = "×".join(str(d) for d in weight.shape)

        try:
            W_2d, orig_shape = layer_to_2d(weight)
            rows, cols = W_2d.shape
            max_rank = min(rows, cols)

            if max_rank < 2:
                print(f"  [SKIP] {full_name}  — trivial rank={max_rank}")
                continue

            U, S, Vt, cum_energy = compute_svd_stats(W_2d)

            # Rank at each threshold
            rank_at = {tau: rank_at_threshold(cum_energy, tau)
                       for tau in THRESHOLDS}

            # Per-layer CR for each threshold
            cr_at = {tau: compression_ratio_for_rank(rows, cols, rank_at[tau])
                     for tau in THRESHOLDS}

            # Save the plot
            safe_name = full_name.replace(".", "_").replace(" ", "_")
            plot_path = f"{plot_dir}/{safe_name}.png"
            plot_layer_spectra(full_name, S, cum_energy, plot_path)

            rows_list.append({
                "layer_name":    full_name,
                "layer_type":    layer_type,
                "shape":         shape_str,
                "rows":          rows,
                "cols":          cols,
                "max_rank":      max_rank,
                "sigma_max":     float(S[0]),
                "sigma_min":     float(S[-1]),
                "sigma_ratio":   float(S[0] / S[-1]) if S[-1] > 0 else float("inf"),
                # Rank at each threshold
                "rank_80":  rank_at[0.80],  "comp_ratio_80":  round(cr_at[0.80], 4),
                "rank_85":  rank_at[0.85],  "comp_ratio_85":  round(cr_at[0.85], 4),
                "rank_90":  rank_at[0.90],  "comp_ratio_90":  round(cr_at[0.90], 4),
                "rank_95":  rank_at[0.95],  "comp_ratio_95":  round(cr_at[0.95], 4),
                "rank_99":  rank_at[0.99],  "comp_ratio_99":  round(cr_at[0.99], 4),
            })

            print(f"  ✅ {full_name:<50s}  shape={shape_str:<18s}  "
                  f"rank={max_rank:4d}  σmax/σmin={S[0]/S[-1]:.1f}  "
                  f"k@90%={rank_at[0.90]}")

        except Exception as e:
            print(f"  ❌ {full_name}: {e}")

    df = pd.DataFrame(rows_list)
    return df


# ── run & save ────────────────────────────────────────────────────────────────

print("=" * 60)
print("PHASE 1 — Singular Value Spectra Analysis")
print("=" * 60)
print(f"  Model loaded: {sum(p.numel() for p in model.parameters()):,} total params")
print(f"  Output CSV:   {RESULTS}/layer_energy.csv")
print(f"  Output plots: {PLOT_DIR}/")
print()

df_energy = run_phase1_spectra(model, RESULTS, PLOT_DIR)

print()
print(f"Analysed {len(df_energy)} compressible layers.")
print(df_energy[["layer_name", "layer_type", "max_rank",
                  "rank_80", "rank_90", "rank_99"]].to_string(index=False))

# ── atomic write to Drive FUSE ────────────────────────────────────────────────
# Direct .to_csv(path) on Drive FUSE silently drops rows on disconnect.
# BytesIO → open('wb') is atomic and safe.
csv_path = f"{RESULTS}/layer_energy.csv"
buf = BytesIO()
df_energy.to_csv(buf, index=False)
buf.seek(0)
with open(csv_path, "wb") as f:
    f.write(buf.read())

print(f"\n✅ Saved: {csv_path}  ({len(df_energy)} rows)")
print(f"✅ Plots saved to: {PLOT_DIR}/  ({len(df_energy)} PNGs)")

# ── quick summary stats ───────────────────────────────────────────────────────
print("\n=== Summary: Rank retained at τ=0.90 ===")
print(f"  Mean   rank@90% / max_rank : "
      f"{(df_energy.rank_90 / df_energy.max_rank).mean():.3f}")
print(f"  Median rank@90% / max_rank : "
      f"{(df_energy.rank_90 / df_energy.max_rank).median():.3f}")
print(f"  Min    rank@90% / max_rank : "
      f"{(df_energy.rank_90 / df_energy.max_rank).min():.3f}")
print(f"  Max    rank@90% / max_rank : "
      f"{(df_energy.rank_90 / df_energy.max_rank).max():.3f}")
print(f"\n  σmax/σmin range : "
      f"{df_energy.sigma_ratio.min():.1f} – {df_energy.sigma_ratio.max():.1f}")
print("\nPhase 1 complete ✅")
