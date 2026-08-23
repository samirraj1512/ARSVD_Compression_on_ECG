import torch
from torch.utils.data import DataLoader

from src.dataset import PTBXL
from src.splits import create_splits


DATA_DIR = r"C:\Users\Samir\Desktop\BTP\Data\PTB-XL"

train_df, val_df, test_df = create_splits(DATA_DIR)

dataset = PTBXL(
    train_df.head(8),
    DATA_DIR
)

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=False
)

ecgs, labels = next(iter(loader))

print("ECG batch shape:", ecgs.shape)
print("Label batch shape:", labels.shape)
print("Labels:")
print(labels)