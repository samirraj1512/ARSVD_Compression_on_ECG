import numpy as np
from scipy.signal import butter, filtfilt


def highpass_filter(ecg, fs=100, cutoff=0.5, order=5):
    """
    Apply a 5th-order Butterworth high-pass filter
    to each ECG lead.
    
    Input:
        ecg: shape (samples, leads)

    Output:
        filtered ECG: same shape
    """

    b, a = butter(
        order,
        cutoff / (fs / 2),
        btype="highpass"
    )

    return filtfilt(b, a, ecg, axis=0)


def powerline_filter(ecg, window_size=2):
    """
    Remove 50 Hz power-line noise using
    a bidirectional moving-average filter.

    Input:
        ecg: shape (samples, leads)

    Output:
        filtered ECG: same shape
    """

    kernel = np.ones(window_size) / window_size

    filtered = np.zeros_like(ecg)

    for lead in range(ecg.shape[1]):
        smoothed = np.convolve(
            ecg[:, lead],
            kernel,
            mode="same"
        )

        filtered[:, lead] = ecg[:, lead] - smoothed

    return filtered


def preprocess_ecg(ecg, fs=100):
    """
    Apply the ECG preprocessing pipeline.
    """

    ecg = highpass_filter(ecg, fs=fs)
    ecg = powerline_filter(ecg)

    return ecg.astype(np.float32)