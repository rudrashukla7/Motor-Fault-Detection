import numpy as np
from scipy.signal import hilbert

import src.features.extract_features as fe


# Any recording works; 105 is an Inner Race file from the training set.
signal, rpm = fe.load_recording(105)


def window_features(sig):
    envelope = np.abs(hilbert(fe.bandpass_filter(sig)))

    start = 30000
    signal_slice = slice(start, start + fe.WINDOW_SIZE)

    bearing_start = (
        start
        + fe.WINDOW_SIZE // 2
        - fe.BEARING_WINDOW_SIZE // 2
    )

    bearing_slice = slice(
        bearing_start,
        bearing_start + fe.BEARING_WINDOW_SIZE
    )

    return fe.calculate_window_features(
        sig[signal_slice],
        envelope[signal_slice],
        envelope[bearing_slice],
        rpm
    )


base = window_features(signal)
scaled = window_features(signal * 3.0)

gain_dependent = {}

for column in fe.FEATURE_COLUMNS:
    if base[column] is None or scaled[column] is None:
        continue

    difference = abs(scaled[column] - base[column])

    if difference > 1e-6 * (abs(base[column]) + 1e-12):
        gain_dependent[column] = (base[column], scaled[column])

print(f"Features checked: {len(fe.FEATURE_COLUMNS)}")

if gain_dependent:
    print("\nGain-dependent features:")
    for column, (before, after) in gain_dependent.items():
        print(f"  {column}: {before:.6g} -> {after:.6g}")
else:
    print("Gain-dependent features: none")