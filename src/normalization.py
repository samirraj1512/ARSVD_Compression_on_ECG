import numpy as np


class LeadNormalizer:
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, ecgs):
        """
        ecgs: (N, samples, leads)
        """

        self.mean = np.mean(
            ecgs,
            axis=(0, 1)
        )

        self.std = np.std(
            ecgs,
            axis=(0, 1)
        )

        self.std[self.std == 0] = 1.0

    def transform(self, ecg):
        if self.mean is None or self.std is None:
            raise RuntimeError(
                "Normalizer must be fitted first."
            )

        return (
            (ecg - self.mean) / self.std
        ).astype(np.float32)