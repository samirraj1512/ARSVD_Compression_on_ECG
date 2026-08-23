import numpy as np
from src.dataset import PTBXL
from src.preprocessing import preprocess_ecg


DATA_DIR = r"C:\Users\Samir\Desktop\BTP\Data\PTB-XL"

dataset = PTBXL(DATA_DIR)

ecg = dataset.load_ecg(1)

print("Original:")
print("Shape:", ecg.shape)
print("Mean:", np.mean(ecg))
print("Std:", np.std(ecg))

processed = preprocess_ecg(ecg)

print("\nProcessed:")
print("Shape:", processed.shape)
print("Mean:", np.mean(processed))
print("Std:", np.std(processed))