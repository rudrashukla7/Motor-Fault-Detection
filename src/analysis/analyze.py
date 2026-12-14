
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat
from scipy.signal import welch
from scipy.stats import kurtosis, skew


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "raw" / "cwru"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
ANALYSIS_DIR = RESULTS_DIR / "analysis"


# Dataset configuration
SAMPLE_RATE = 12000

CLASSES = {
    "Normal": [97, 98, 99, 100],
    "Inner Race": [105, 106, 107, 108],
    "Ball": [118, 119, 120, 121],
    "Outer Race": [130, 131, 132, 133]
}

REPRESENTATIVE_FILES = {
    "Normal": 98,
    "Inner Race": 106,
    "Ball": 119,
    "Outer Race": 131
}


# Load drive-end vibration signal
def load_signal(file_id):
    file_path = DATA_DIR / f"{file_id}.mat"

    if not file_path.exists():
        raise FileNotFoundError(f"Missing file: {file_path}")

    data = loadmat(file_path)
    key = f"X{file_id:03d}_DE_time"

    if key not in data:
        raise KeyError(f"Could not find {key} in {file_path.name}")

    signal = np.asarray(data[key]).squeeze()
    return signal.astype(np.float64)

# Calculate time-domain statistics
def calculate_statistics(signal):
    mean = np.mean(signal)
    std = np.std(signal)
    rms = np.sqrt(np.mean(signal ** 2))

    peak = np.max(np.abs(signal))

    return {
        "mean": mean,
        "std": std,
        "rms": rms,
        "min": np.min(signal),
        "max": np.max(signal),
        "peak_to_peak": np.ptp(signal),
        "kurtosis": kurtosis(signal),
        "skewness": skew(signal),
        "crest_factor": peak / rms if rms != 0 else 0
    }


# Calculate frequency-domain statistics
def calculate_frequency_statistics(signal):
    frequencies, power = welch(
        signal,
        fs=SAMPLE_RATE,
        nperseg=min(4096, len(signal))
    )

    dominant_frequency = frequencies[np.argmax(power)]

    spectral_centroid = (
        np.sum(frequencies * power) / np.sum(power)
        if np.sum(power) != 0 else 0
    )

    normalized_power = power / np.sum(power)

    spectral_entropy = -np.sum(
        normalized_power * np.log2(normalized_power + 1e-12)
    )

    return {
        "dominant_frequency": dominant_frequency,
        "spectral_centroid": spectral_centroid,
        "spectral_entropy": spectral_entropy
    }


# Analyze every recording
def analyze_dataset():
    results = []

    for class_name, file_ids in CLASSES.items():
        for file_id in file_ids:
            print(f"Analyzing {file_id}.mat | Class: {class_name}")

            signal = load_signal(file_id)

            time_stats = calculate_statistics(signal)
            frequency_stats = calculate_frequency_statistics(signal)

            result = {
                "file": f"{file_id}.mat",
                "class": class_name,
                "samples": len(signal),
                "duration": len(signal) / SAMPLE_RATE,
                **time_stats,
                **frequency_stats
            }

            results.append(result)

    return results


# Save individual recording statistics
def save_recording_results(results):
    output_path = ANALYSIS_DIR / "recording_statistics.csv"

    with open(output_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved recording statistics: {output_path}")


# Calculate averages for each motor condition
def calculate_class_summary(results):
    metrics = [
        "mean",
        "std",
        "rms",
        "peak_to_peak",
        "kurtosis",
        "skewness",
        "crest_factor",
        "dominant_frequency",
        "spectral_centroid",
        "spectral_entropy"
    ]

    summary = []

    for class_name in CLASSES:
        class_results = [
            result for result in results
            if result["class"] == class_name
        ]

        row = {"class": class_name}

        for metric in metrics:
            values = [result[metric] for result in class_results]
            row[metric] = np.mean(values)

        summary.append(row)

    output_path = ANALYSIS_DIR / "class_summary.csv"

    with open(output_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    print(f"Saved class summary: {output_path}")

    return summary


# Plot representative vibration signals
def plot_waveforms():
    fig, axes = plt.subplots(4, 1, figsize=(12, 10))

    for ax, (class_name, file_id) in zip(
        axes, REPRESENTATIVE_FILES.items()
    ):
        signal = load_signal(file_id)

        display_length = min(5000, len(signal))

        time = np.arange(display_length) / SAMPLE_RATE

        ax.plot(time, signal[:display_length])
        ax.set_title(f"{class_name} - File {file_id}")
        ax.set_ylabel("Amplitude")
        ax.grid(True)

    axes[-1].set_xlabel("Time (seconds)")

    fig.suptitle("Motor Vibration Waveform Comparison")
    fig.tight_layout()

    output_path = FIGURES_DIR / "waveform_comparison.png"
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Saved waveform comparison: {output_path}")


# Plot frequency spectra
def plot_frequency_spectra():
    fig, axes = plt.subplots(4, 1, figsize=(12, 12))

    for ax, (class_name, file_id) in zip(
        axes, REPRESENTATIVE_FILES.items()
    ):
        signal = load_signal(file_id)

        frequencies, power = welch(
            signal,
            fs=SAMPLE_RATE,
            nperseg=4096
        )

        ax.plot(frequencies, 10 * np.log10(power + 1e-12))
        ax.set_title(f"{class_name} - File {file_id}")
        ax.set_ylabel("Power (dB/Hz)")
        ax.set_xlim(0, SAMPLE_RATE / 2)
        ax.grid(True)

    axes[-1].set_xlabel("Frequency (Hz)")

    fig.suptitle("Motor Vibration Frequency Comparison")
    fig.tight_layout()

    output_path = FIGURES_DIR / "frequency_comparison.png"
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Saved frequency comparison: {output_path}")


# Compare RMS values across recordings
def plot_rms_comparison(results):
    class_names = list(CLASSES.keys())

    values = [
        [
            result["rms"]
            for result in results
            if result["class"] == class_name
        ]
        for class_name in class_names
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.boxplot(values, tick_labels=class_names)

    ax.set_title("RMS Vibration Comparison")
    ax.set_ylabel("RMS Amplitude")
    ax.set_xlabel("Motor Condition")
    ax.grid(axis="y")

    fig.tight_layout()

    output_path = FIGURES_DIR / "rms_comparison.png"
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Saved RMS comparison: {output_path}")


# Print dataset summary
def print_summary(results, summary):
    print("\n" + "=" * 65)
    print("MOTOR FAULT DETECTION - DATASET ANALYSIS")
    print("=" * 65)

    print(f"Total recordings: {len(results)}")
    print(f"Total samples: {sum(r['samples'] for r in results):,}")

    print("\nCLASS DISTRIBUTION")

    for class_name, file_ids in CLASSES.items():
        print(f"{class_name:15} | {len(file_ids)} recordings")

    print("\nAVERAGE SIGNAL STATISTICS")

    for row in summary:
        print(f"\n{row['class']}")
        print(f"  RMS:                {row['rms']:.6f}")
        print(f"  Standard deviation: {row['std']:.6f}")
        print(f"  Peak-to-peak:       {row['peak_to_peak']:.6f}")
        print(f"  Kurtosis:           {row['kurtosis']:.4f}")
        print(f"  Dominant frequency: {row['dominant_frequency']:.2f} Hz")
        print(f"  Spectral centroid:  {row['spectral_centroid']:.2f} Hz")

    print("\n" + "=" * 65)
    print("ANALYSIS COMPLETE")
    print("=" * 65)


# Main execution
def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    results = analyze_dataset()

    save_recording_results(results)

    summary = calculate_class_summary(results)

    plot_waveforms()
    plot_frequency_spectra()
    plot_rms_comparison(results)

    print_summary(results, summary)


if __name__ == "__main__":
    main()
