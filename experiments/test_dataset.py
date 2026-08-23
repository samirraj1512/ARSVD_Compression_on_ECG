from src.dataset import PTBXL, CLASS_NAMES

DATA_DIR = r"C:\Users\Samir\Desktop\BTP\Data\PTB-XL"

dataset = PTBXL(DATA_DIR)

ecg = dataset.load_ecg(1)
labels = dataset.get_labels(1)

print("ECG shape:", ecg.shape)
print("Labels:", labels)

print("Active classes:")
for name, value in zip(CLASS_NAMES, labels):
    if value == 1:
        print(" ", name)