# CWAS — All Experimental Results
*Last updated: Oct 19, 2026 — ALL phases 0-4 complete*
*Drive path: BTP/README_RESULTS.md*
*This file is a Drive-side backup of key results. Master docs are local.*

---

## Baseline (Phase 0)
- Test Macro AUROC: **0.9191**
- Val AUROC: 0.9252
- Per-class: NORM=0.9455, MI=0.9302, STTC=0.9281, CD=0.8941, HYP=0.8974
- Checkpoint: `results/xresnet_best.pt`

---

## Phase 2 — Fixed-Rank SVD
| r | CR | AUROC |
|---|---|---|
| 0.1 | ~8.62× | 0.8906 |
| 0.3 | ~2.73× | 0.9126 |
| **0.6** | **~1.36×** | **0.9156 ← sweet spot** |
| 0.9 | ~1.03× | 0.9142 |

---

## Phase 3A — ARSVD (Energy-Threshold)
| τ | CR | AUROC | MI | CD |
|---|---|---|---|---|
| 0.80 | 3.403× | 0.9095 | — | — |
| **0.95** | **1.461×** | **0.9324** | 0.9503 | 0.9051 |
| 0.99 | 1.013× | 0.9321 | 0.9519 | 0.9050 |

---

## Phase 3B — CWAS-Base (Gradient-Weighted)
| τ | CR | AUROC | MI | CD |
|---|---|---|---|---|
| **0.80** | **9.807×** | **0.9181** | 0.9275 | 0.8914 |
| 0.95 | 4.122× | 0.9281 | 0.9458 | 0.8931 |
| 0.99 | 1.920× | 0.9322 | 0.9518 | 0.9015 |

---

## Phase 3C — CWAS-Clinical (Class-Conditional, α=[1,5,2.5,3,2])
| τ | CR | AUROC | MI | CD |
|---|---|---|---|---|
| **0.80** | **9.625×** | **0.9196** | 0.9288 | 0.8919 |
| 0.95 | 4.045× | 0.9285 | 0.9440 | 0.8947 |
| 0.99 | 1.911× | 0.9321 | 0.9523 | 0.9007 |

---

## Phase 3D — CWAS v2 (Sequential + Knapsack)
| Budget | CR | AUROC | MI | CD |
|---|---|---|---|---|
| 10% | 10.000× | 0.9279 | 0.9453 | 0.8983 |
| 20% | 5.001× | 0.9288 | 0.9505 | 0.9002 |
| **40%** | **2.500×** | **0.9322** | **0.9534** | **0.9030** |
| 70% | 1.429× | 0.9315 | 0.9537 | 0.9012 |

---

## Phase 4 — Equal Budget Ablation

### CR ≈ 2.5×
| Method | Actual CR | AUROC | MI | CD |
|---|---|---|---|---|
| Baseline | 1.0× | 0.9191 | 0.9302 | 0.8941 |
| Magnitude Pruning | 2.500× | 0.9309 | 0.9517 | 0.9014 |
| Fixed-Rank SVD | 2.728× | 0.9126 | 0.9244 | 0.8936 |
| ARSVD | 2.659× | 0.9115 | 0.9330 | 0.8811 |
| CWAS-Base | 1.920× | 0.9322 | 0.9518 | 0.9015 |
| CWAS-Clinical | 1.911× | 0.9321 | 0.9523 | 0.9007 |
| **CWAS v2** | **2.500×** | **0.9322** | **0.9534** | **0.9030 ← BEST** |

### CR ≈ 10×
| Method | Actual CR | AUROC | MI | CD |
|---|---|---|---|---|
| Baseline | 1.0× | 0.9191 | 0.9302 | 0.8941 |
| **Magnitude Pruning** | **10.0×** | **0.8388** | **0.8115** | **0.7529 ← WORST** |
| Fixed-Rank SVD | 8.616× | 0.8906 | 0.8673 | 0.8699 |
| ARSVD | N/A | — | — | — |
| CWAS-Base | 9.807× | 0.9181 | 0.9275 | 0.8914 |
| CWAS-Clinical | 9.625× | 0.9196 | 0.9288 | 0.8919 |
| **CWAS v2** | **10.000×** | **0.9279** | **0.9453** | **0.8983 ← BEST** |

**HEADLINE: CWAS v2 vs Magnitude Pruning on MI @ CR=10×: 0.9453 vs 0.8115 = +0.1338 gap**
**CWAS v2 MI AUROC EXCEEDS uncompressed baseline (0.9302) by +0.0151**

---

## Phase 4 — Inference Latency (GPU batch=1)
| Model | ms/record | vs Baseline |
|---|---|---|
| Uncompressed Baseline | 12.415 | — |
| CWAS v2 CR=10× | 21.067 | +69.7% |
| CWAS v2 CR=2.5× | 27.941 | +125.1% |

⚠️ Latency INCREASES (L14): in-place truncation keeps same FLOPs.
Real speedup needs two-conv factorisation (future work, note in paper).

---

## Heatmap Key Findings (Per-layer × Per-class Importance)
- CD hotspot: layers 60-80 (blocks 6.12-6.17), CD_norm=1.000, dominance=+0.68
- MI is diffuse: max dominance=+0.032 (no hotspot)
- Gradient order: CD(0.092) > HYP(0.040) > NORM(0.038) > STTC(0.035) > MI(0.021)
- CONTRADICTS clinical order → justifies manual alpha weights in CWAS-Clinical

---

## Drive File Inventory (BTP/results/)
- xresnet_best.pt                    — baseline checkpoint
- fixed_rank_results.csv             — Phase 2 (9 rows)
- adaptive_energy_results.csv        — Phase 3A (5 rows)
- cwas_base_results.csv              — Phase 3B (5 rows)
- cwas_clinical_results.csv          — Phase 3C (5 rows)
- cwas_v2_results.csv                — Phase 3D (7 rows)
- ablation_table.csv                 — Phase 4 SVD-only ablation
- ablation_table_final.csv           — Phase 4 SVD + pruning (11 rows)
- all_results_summary.csv            — Master summary all phases
- pareto_frontier_final.png          — Final Pareto (all 5 methods)
- layer_class_importance_heatmap.png — Interpretability heatmap
- layer_class_importance.npy         — Raw [104x5] importance matrix
- cwas_v2_checkpoints/               — 7 checkpoints (budget10-70pct_s42_best.pt)
- cwas_clinical_checkpoints/         — 5 checkpoints (tau80-99_s42_best.pt)
- cwas_base_checkpoints/             — 5 checkpoints
- adaptive_energy_checkpoints/       — 5 checkpoints

## CSV Column Naming Convention
| CSV | AUROC col | Per-class cols |
|---|---|---|
| fixed_rank / adaptive_energy / cwas_base | test_macro_auroc | test_NORM/MI/STTC/CD/HYP |
| cwas_clinical / cwas_v2 | test_auroc | norm/mi/sttc/cd/hyp_auroc |
| all_results_summary | test_macro_auroc | norm/mi/sttc/cd/hyp_auroc |

## Critical Gotchas
- L13: torch.load cwas_v2 checkpoints → use weights_only=False (PyTorch 2.6)
- L14: Latency increases after in-place truncation (same FLOPs) — disclose in paper
- L3: Pre-FT AUROC ~0.61 is class-order mismatch artifact (not a bug)
- L6: xresnet1d101.py is EMPTY — always use xresnet1d101 (1).py
- make_dataloaders signature: (cache_path, bs_train=64, bs_eval=256)
