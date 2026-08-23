# Adaptive-Rank SVD ECG Classification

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
