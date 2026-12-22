# Adaptive-Rank SVD ECG Classification

## PTB-XL compression experiments

The BTP studies rank allocation in XResNet1d101 for five-label ECG classification on PTB-XL. The Colab workflow starts in [session_startup.py](src/session_startup.py). The phase scripts in [src](src/) cover spectral analysis, fixed-rank and energy-threshold SVD, gradient-weighted CWAS, and the final ablation.

The [final comparison table](results/ablation_table_final.csv), [Pareto plot](results/pareto_frontier_final.png), and [layer-by-class heatmap](results/layer_class_importance_heatmap.png) summarize the experiments. The reported 10× budget describes the initial rank allocation. The scripts reconstruct dense weights for fine-tuning, which allows rank to grow again.

The [checkpoint index](results/checkpoints.csv) lists individual Drive artifacts by path and byte count, including same-name versions. Dataset files are available from the [project data folder](https://drive.google.com/drive/folders/1dXSbNwZMsbZ6MkGj8hDeDDczAie5V680).

## Original baseline prototype

This repository starts with the **uncompressed reference model** for the BTP:

`ECG beat -> 1-D CNN -> trained checkpoint -> later SVD weight compression`

## Dataset format

Prepare each split as an `.npz` file containing:

- `signals`: `float32` array of shape `(num_beats, samples)` or
  `(num_beats, 1, samples)`
- `labels`: integer array of shape `(num_beats,)`, with labels from `0` to
  `num_classes - 1`

For example, later we can create `data/train.npz`, `data/val.npz`, and
`data/test.npz` from segmented MIT-BIH beats.

## Quick smoke test

The following confirms the model, data loader, and training loop work without
requiring an ECG dataset:

```powershell
python train.py --synthetic --epochs 2
```

## Train on prepared ECG data

```powershell
python train.py --train data/train.npz --val data/val.npz --test data/test.npz --epochs 30
```

The best uncompressed checkpoint and training summary are saved under
`artifacts/baseline/`. This single checkpoint should be used by every later
compression method to keep the comparison fair.
