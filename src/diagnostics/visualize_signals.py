
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

# Dataset configuration
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "cwru"

TARGET_SAMPLE_RATE = 12000
DURATION = 0.1  # Seconds to display
file = 0  # Change this to select a different file ID (0-3)

while file <= 3:
    # One representative recording from each class
    FILES = {
        "Normal": {
            "file_id": 97+file,
            "sample_rate": 12000,
        },
        "Inner Race": {
            "file_id": 105+file,
            "sample_rate": 12000,
        },
        "Ball": {
            "file_id": 118+file,
            "sample_rate": 12000,
        },
        "Outer Race": {
            "file_id": 130+file,
            "sample_rate": 12000,
        },
    }

    # Load and prepare vibration signals
    signals = {}

    for class_name, info in FILES.items():

        file_id = info["file_id"]
        original_sample_rate = info["sample_rate"]

        file_path = DATA_DIR / f"{file_id}.mat"

        print(f"\nLoading {file_path.name}...")

        # Load MATLAB file
        mat_data = loadmat(file_path)

        # Find drive-end vibration signal
        signal_key = f"X{file_id:03d}_DE_time"

        if signal_key not in mat_data:
            raise KeyError(f"{signal_key} was not found in {file_path.name}")

        signal = mat_data[signal_key].squeeze()

        # Resample if necessary
        if original_sample_rate != TARGET_SAMPLE_RATE:

            signal = resample_poly(
                signal,
                up=TARGET_SAMPLE_RATE,
                down=original_sample_rate
            )

            print(
                f"Resampled from {original_sample_rate} Hz "
                f"to {TARGET_SAMPLE_RATE} Hz"
            )

        signals[class_name] = signal

        print(f"Samples: {len(signal)}")
        print(f"Mean: {np.mean(signal):.6f}")
        print(f"Standard deviation: {np.std(signal):.6f}")

    # Plot vibration signals
    samples_to_plot = int(DURATION * TARGET_SAMPLE_RATE)

    fig, axes = plt.subplots(
        nrows=4,
        ncols=1,
        figsize=(12, 10)
    )

    for ax, (class_name, signal) in zip(axes, signals.items()):

        # Extract first 0.1 seconds
        segment = signal[:samples_to_plot]

        # Create time axis
        time = np.arange(len(segment)) / TARGET_SAMPLE_RATE

        ax.plot(time, segment)

        ax.set_title(f"{class_name} Bearing Vibration")
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Amplitude")
        ax.grid(True)

    plt.tight_layout()

    # Save figure
    OUTPUT_DIR = Path(__file__).resolve().parent.parent / "results" / "figures"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"raw_vibration_signals_{file}.png"
    plt.savefig(output_path, dpi=300)
    print(f"\nPlot saved to: {output_path}")
    # plt.show()
    file += 1