import ast
import numpy as np
import pandas as pd
import torch
import wfdb

from torch.utils.data import Dataset


CLASS_NAMES = ["NORM", "MI", "CD", "HYP", "STTC"]


class PTBXL(Dataset):
    def __init__(self, df, data_dir, transform=None):
        self.df = df
        self.data_dir = data_dir
        self.transform = transform

        self.scp = pd.read_csv(
            f"{data_dir}/scp_statements.csv",
            index_col=0
        )

    def __len__(self):
        return len(self.df)

    def get_labels(self, ecg_id):
        codes = ast.literal_eval(self.df.loc[ecg_id, "scp_codes"])

        labels = np.zeros(
            len(CLASS_NAMES),
            dtype=np.float32
        )

        for code in codes:
            if code in self.scp.index:
                if self.scp.loc[code, "diagnostic"] == 1:
                    diagnostic_class = self.scp.loc[
                        code, "diagnostic_class"
                    ]

                    if diagnostic_class in CLASS_NAMES:
                        index = CLASS_NAMES.index(
                            diagnostic_class
                        )
                        labels[index] = 1.0

        return labels

    def __getitem__(self, index):
        ecg_id = self.df.index[index]

        filename = self.df.loc[
            ecg_id, "filename_lr"
        ]

        record = wfdb.rdrecord(
            f"{self.data_dir}/{filename}"
        )

        ecg = record.p_signal.astype(
            np.float32
        )

        if self.transform is not None:
            ecg = self.transform(ecg)

        labels = self.get_labels(ecg_id)

        # (1000, 12) → (12, 1000)
        ecg = torch.tensor(
            ecg,
            dtype=torch.float32
        ).transpose(0, 1)

        labels = torch.tensor(
            labels,
            dtype=torch.float32
        )

        return ecg, labels