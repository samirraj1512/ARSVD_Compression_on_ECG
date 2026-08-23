import numpy as np


class LeadNormalizer:
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, ecgs):
        """
        ecgs: numpy array of shape
              (num_ecgs, samples, leads)
        """

        self.mean = np.mean(ecgs, axis=(0, 1))
        self.std = np.std(ecgs, axis=(0, 1))

        self.std[self.std == 0] = 1.0

    def transform(self, ecg):
        return (ecg - self.mean) / self.std

    def fit_transform(self, ecgs):
        self.fit(ecgs)
        return self.transform(ecgs)