
import numpy as np

from src.dataset import PTBXL
from src.preprocessing import preprocess_ecg
from src.splits import create_splits


DATA_DIR = "Data/PTB-XL"


train_df, _, _ = create_splits(DATA_DIR)

dataset = PTBXL(
    train_df,
    DATA_DIR,
    transform=preprocess_ecg
)


# Running statistics for each of the 12 leads
count = 0

mean = np.zeros(
    12,
    dtype=np.float64
)

M2 = np.zeros(
    12,
    dtype=np.float64
)


for i in range(len(dataset)):

    ecg, _ = dataset[i]

    # Dataset returns (12, 1000)
    ecg = ecg.numpy()

    for lead in range(12):

        values = ecg[lead]

        n = len(values)

        batch_mean = np.mean(values)
        batch_var = np.var(values)

        delta = batch_mean - mean[lead]

        total = count + n

        mean[lead] += (
            delta * n / total
        )

        M2[lead] += (
            batch_var * n
            + delta ** 2
            * count
            * n
            / total
        )

    count += 1000


std = np.sqrt(
    M2 / count
)

std[std == 0] = 1.0


np.savez(
    "results/normalization_stats.npz",
    mean=mean,
    std=std
)


print("Training ECGs:", len(dataset))

print("\nMean:")
print(mean)

print("\nStd:")
print(std)
