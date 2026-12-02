# initial Test Split
# Training (motor loads 0 and 1) Files: 97, 98, 105, 106, 118, 119, 130, 131
# Validation (motor load 2) Files: 99, 107, 120, 132
# Testing (motor load 3) Files: 100, 108, 121, 133
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

# Configuration
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "cwru"

OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "processed"
)

TARGET_SAMPLE_RATE = 12000

WINDOW_SIZE = 2048
STRIDE = 1024  # 50% overlap


# Class labels
CLASS_LABELS = {
    "Normal": 0,
    "Inner Race": 1,
    "Ball": 2,
    "Outer Race": 3,
}


# File IDs, ordered by motor load:
# 0 HP, 1 HP, 2 HP, 3 HP
RECORDINGS = {
    "Normal": [97, 98, 99, 100],
    "Inner Race": [105, 106, 107, 108],
    "Ball": [118, 119, 120, 121],
    "Outer Race": [130, 131, 132, 133],
}


# Original sampling rates
SAMPLE_RATES = {
    "Normal": 12000,
    "Inner Race": 12000,
    "Ball": 12000,
    "Outer Race": 12000,
}


# Load and resample recordings
def load_signal(file_id, sample_rate):
    file_path = DATA_DIR / f"{file_id}.mat"

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    mat_data = loadmat(file_path)
    signal_key = f"X{file_id:03d}_DE_time"

    if signal_key not in mat_data:
        raise KeyError(f"{signal_key} not found in {file_path.name}")

    signal = mat_data[signal_key].squeeze().astype(np.float32)

    # Convert normal recordings from 48 kHz to 12 kHz
    if sample_rate != TARGET_SAMPLE_RATE:
        signal = resample_poly(
            signal,
            up=TARGET_SAMPLE_RATE,
            down=sample_rate
        ).astype(np.float32)

    return signal

# Divide recordings into windows
def create_windows(signal):
    windows = []

    for start in range(0, len(signal) - WINDOW_SIZE + 1, STRIDE):
        end = start + WINDOW_SIZE
        window = signal[start:end]
        windows.append(window)

    return np.asarray(windows, dtype=np.float32)


# Build training, validation and test datasets
dataset = {
    "train": {"X": [], "y": [], "source": []},
    "val": {"X": [], "y": [], "source": []},
    "test": {"X": [], "y": [], "source": []},
}

for class_name, file_ids in RECORDINGS.items():
    label = CLASS_LABELS[class_name]
    sample_rate = SAMPLE_RATES[class_name]

    for load_index, file_id in enumerate(file_ids):

        # Split by original recording
        if load_index in [0, 1]:
            split = "train"
        elif load_index == 2:
            split = "val"
        else:
            split = "test"

        print(
            f"\nProcessing {file_id}.mat "
            f"| Class: {class_name} "
            f"| Split: {split}"
        )

        signal = load_signal(file_id, sample_rate)
        windows = create_windows(signal)

        # Add channel dimension for Conv1D: (number of windows, 1, window size)
        windows = windows[:, np.newaxis, :]

        labels = np.full(
            len(windows),
            label,
            dtype=np.int64
        )

        dataset[split]["X"].append(windows)
        dataset[split]["y"].append(labels)

        # Keep track of which recording each window came from
        dataset[split]["source"].append(np.full(len(windows), file_id, dtype=np.int64))

        print(f"  Signal samples: {len(signal)}")
        print(f"  Generated windows: {len(windows)}")


# Combine arrays and save
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for split, contents in dataset.items():

    X = np.concatenate(contents["X"], axis=0)
    y = np.concatenate(contents["y"], axis=0)
    source = np.concatenate(contents["source"], axis=0)

    output_path = OUTPUT_DIR / f"{split}.npz"

    np.savez_compressed(
        output_path,
        X=X,
        y=y,
        source=source
    )

    print(f"\n{split.upper()} DATASET")
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")
    print(f"  Unique labels: {np.unique(y)}")
    print(f"  Source recordings: {np.unique(source)}")
    print(f"  Saved: {output_path}")


print("\nPreprocessing complete!")
