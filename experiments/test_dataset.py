
from src.dataset import PTBXL, CLASS_NAMES
from src.splits import create_splits


DATA_DIR = "Data/PTB-XL"

train_df, val_df, test_df = create_splits(DATA_DIR)

dataset = PTBXL(train_df, DATA_DIR)

ecg, labels = dataset[0]

print("ECG shape:", ecg.shape)
print("Labels:", labels)

print("Active classes:")
for name, value in zip(CLASS_NAMES, labels):
    if value == 1:
        print(" ", name)
