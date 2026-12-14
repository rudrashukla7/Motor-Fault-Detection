from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, hilbert, find_peaks
from scipy.stats import kurtosis, skew

# Approximate RPM from CWRU operating-condition tables.
# Used only when RPM metadata is missing from the MATLAB file.
APPROX_RPM_BY_FILE = {
    # Normal
    97: 1797.0,
    98: 1772.0,
    99: 1750.0,
    100: 1730.0,

    # Inner Race
    105: 1797.0,
    106: 1772.0,
    107: 1750.0,
    108: 1730.0,

    # Ball
    118: 1797.0,
    119: 1772.0,
    120: 1750.0,
    121: 1730.0,

    # Outer Race
    130: 1797.0,
    131: 1772.0,
    132: 1750.0,
    133: 1730.0
}


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "raw" / "cwru"
RESULTS_DIR = ROOT_DIR / "results"


# Dataset configuration
SAMPLE_RATE = 12000

DATASET_FILES = {
    "Normal": [97, 98, 99, 100],
    "Inner Race": [105, 106, 107, 108],
    "Ball": [118, 119, 120, 121],
    "Outer Race": [130, 131, 132, 133]
}


# Envelope analysis configuration
LOW_CUT = 2000
HIGH_CUT = 5000

ENVELOPE_MAX_FREQUENCY = 1000
MAX_HARMONICS = 8

# Drive-end bearing geometry (6205-2RS JEM)
NUMBER_OF_BALLS = 9
BALL_DIAMETER = 0.3126
PITCH_DIAMETER = 1.537
CONTACT_ANGLE = 0


# Peak detection configuration
PEAK_PROMINENCE = 0.05
MAX_DETECTED_PEAKS = 15
FREQUENCY_TOLERANCE = 3.0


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


# Load RPM from MATLAB metadata or CWRU operating-condition table
def get_rpm(file_id):
    file_path = DATA_DIR / f"{file_id}.mat"

    if not file_path.exists():
        raise FileNotFoundError(f"Missing file: {file_path}")

    data = loadmat(file_path)

    rpm_key = f"X{file_id:03d}RPM"

    if rpm_key not in data:
        rpm_keys = [
            key for key in data
            if key.endswith("RPM")
        ]

        if len(rpm_keys) == 1:
            rpm_key = rpm_keys[0]

        else:
            rpm = APPROX_RPM_BY_FILE.get(file_id)

            if rpm is None:
                print(f"RPM unavailable for {file_path.name}")
                return None

            print(
                f"  Using approximate CWRU RPM of {rpm:.0f} "
                f"for {file_path.name}"
            )
            return rpm

    rpm = float(np.asarray(data[rpm_key]).squeeze())

    if not np.isfinite(rpm) or rpm <= 0:
        raise ValueError(f"Invalid RPM value in {file_path.name}")

    return rpm


# Calculate time-domain features
def calculate_time_domain_features(signal):
    rms = np.sqrt(np.mean(signal ** 2))

    return {
        "mean": float(np.mean(signal)),
        "std": float(np.std(signal)),
        "rms": float(rms),
        "peak_to_peak": float(np.ptp(signal)),
        "kurtosis": float(kurtosis(signal)),
        "skewness": float(skew(signal)),
        "crest_factor": (
            float(np.max(np.abs(signal)) / rms)
            if rms > 0
            else None
        )
    }


# Calculate theoretical bearing defect frequencies
def calculate_bearing_frequencies(rpm):
    shaft_frequency = rpm / 60

    ball_ratio = BALL_DIAMETER / PITCH_DIAMETER
    contact_angle = np.radians(CONTACT_ANGLE)

    angle_factor = ball_ratio * np.cos(contact_angle)

    ftf = (
        0.5 * shaft_frequency * (1 - angle_factor)
    )

    bpfo = (
        NUMBER_OF_BALLS / 2
        * shaft_frequency
        * (1 - angle_factor)
    )

    bpfi = (
        NUMBER_OF_BALLS / 2
        * shaft_frequency
        * (1 + angle_factor)
    )

    bsf = (
        PITCH_DIAMETER / (2 * BALL_DIAMETER)
        * shaft_frequency
        * (1 - angle_factor ** 2)
    )

    return {
        "FTF": ftf,
        "BPFO": bpfo,
        "BPFI": bpfi,
        "BSF": bsf
    }


# Calculate FFT amplitude spectrum
def calculate_fft(signal):
    signal = np.asarray(signal, dtype=np.float64)

    # Remove DC component
    signal = signal - np.mean(signal)

    # Apply Hann window
    window = np.hanning(len(signal))
    windowed_signal = signal * window

    # Calculate FFT
    fft_values = np.fft.rfft(windowed_signal)

    # Calculate frequency axis
    frequencies = np.fft.rfftfreq(
        len(signal),
        d=1 / SAMPLE_RATE
    )

    # Calculate single-sided amplitude spectrum
    amplitudes = (
        2 * np.abs(fft_values) / np.sum(window)
    )

    # Correct DC and Nyquist components
    amplitudes[0] /= 2

    if len(signal) % 2 == 0:
        amplitudes[-1] /= 2

    return frequencies, amplitudes


# Plot individual FFT spectrum
def plot_fft(frequencies, amplitudes, class_name, file_id):
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(frequencies, amplitudes)

    ax.set_title(f"{class_name} - File {file_id}")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")

    ax.set_xlim(0, SAMPLE_RATE / 2)
    ax.grid(True)

    fig.tight_layout()

    output_path = (
        RESULTS_DIR / "fft"
        / f"{class_name.lower().replace(' ', '_')}_{file_id}_fft.png"
    )

    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Saved FFT plot: {output_path}")


# Plot combined FFT comparison
def plot_fft_comparison(results):
    fig, axes = plt.subplots(4, 4, figsize=(20, 14))
    axes = axes.flatten()

    for ax, result in zip(axes, results.values()):
        ax.plot(
            result["frequencies"],
            result["amplitudes"]
        )

        ax.set_title(
            f"{result['class_name']} - File {result['file_id']}"
        )
        ax.set_ylabel("Amplitude")
        ax.set_xlim(0, SAMPLE_RATE / 2)
        ax.grid(True)

    for ax in axes:
        ax.set_xlabel("Frequency (Hz)")

    fig.suptitle("Bearing Fault FFT Comparison - All Recordings")
    fig.tight_layout()

    output_path = RESULTS_DIR / "fft" / "fft_comparison.png"

    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Saved FFT comparison: {output_path}")


# Apply bandpass filter
def bandpass_filter(signal):
    nyquist = SAMPLE_RATE / 2

    if not 0 < LOW_CUT < HIGH_CUT < nyquist:
        raise ValueError("Invalid bandpass filter frequencies")

    sos = butter(
        4,
        [LOW_CUT, HIGH_CUT],
        btype="bandpass",
        fs=SAMPLE_RATE,
        output="sos"
    )

    return sosfiltfilt(sos, signal)


# Calculate vibration envelope
def calculate_envelope(signal):
    analytic_signal = hilbert(signal)

    return np.abs(analytic_signal)


# Calculate FFT of envelope
def calculate_envelope_spectrum(envelope):
    envelope = envelope - np.mean(envelope)

    return calculate_fft(envelope)


# Calculate envelope and envelope-spectrum features
def calculate_envelope_features(envelope, frequencies, amplitudes):
    envelope_rms = np.sqrt(np.mean(envelope ** 2))
    envelope_kurtosis = kurtosis(envelope)

    # Restrict spectrum features to the envelope analysis range
    mask = (
        (frequencies > 0)
        & (frequencies <= ENVELOPE_MAX_FREQUENCY)
    )

    spectrum_frequencies = frequencies[mask]
    spectrum_amplitudes = amplitudes[mask]

    if len(spectrum_amplitudes) == 0:
        return {
            "envelope_rms": float(envelope_rms),
            "envelope_kurtosis": float(envelope_kurtosis),
            "dominant_envelope_frequency": None,
            "max_envelope_amplitude": None,
            "spectral_centroid": None,
            "spectral_entropy": None
        }

    # Find dominant envelope frequency
    dominant_index = np.argmax(spectrum_amplitudes)

    dominant_frequency = spectrum_frequencies[dominant_index]
    max_amplitude = spectrum_amplitudes[dominant_index]

    # Calculate spectral centroid
    amplitude_sum = np.sum(spectrum_amplitudes)

    spectral_centroid = (
        np.sum(spectrum_frequencies * spectrum_amplitudes)
        / amplitude_sum
        if amplitude_sum > 0
        else None
    )

    # Calculate normalized spectral entropy using spectral power
    power = spectrum_amplitudes ** 2
    total_power = np.sum(power)

    if total_power > 0 and len(power) > 1:
        probabilities = power / total_power
        probabilities = probabilities[probabilities > 0]

        spectral_entropy = (
            -np.sum(probabilities * np.log2(probabilities))
            / np.log2(len(power))
        )
    else:
        spectral_entropy = None

    return {
        "envelope_rms": float(envelope_rms),
        "envelope_kurtosis": float(envelope_kurtosis),
        "dominant_envelope_frequency": float(dominant_frequency),
        "max_envelope_amplitude": float(max_amplitude),
        "spectral_centroid": (
            float(spectral_centroid)
            if spectral_centroid is not None
            else None
        ),
        "spectral_entropy": (
            float(spectral_entropy)
            if spectral_entropy is not None
            else None
        )
    }


# Detect prominent peaks in envelope spectrum
def find_spectral_peaks(frequencies, amplitudes):
    # Restrict peak detection to the envelope analysis range
    mask = (
        (frequencies > 0)
        & (frequencies <= ENVELOPE_MAX_FREQUENCY)
    )

    spectrum_frequencies = frequencies[mask]
    spectrum_amplitudes = amplitudes[mask]

    if (
        len(spectrum_amplitudes) == 0
        or np.max(spectrum_amplitudes) <= 0
    ):
        return []

    peaks, properties = find_peaks(
        spectrum_amplitudes,
        prominence=np.max(spectrum_amplitudes) * PEAK_PROMINENCE
    )

    # Sort peaks by amplitude
    sorted_indices = np.argsort(
        spectrum_amplitudes[peaks]
    )[::-1]

    peaks = peaks[sorted_indices[:MAX_DETECTED_PEAKS]]

    results = []

    for peak in peaks:
        results.append({
            "frequency": spectrum_frequencies[peak],
            "amplitude": spectrum_amplitudes[peak]
        })

    return results


# Compare detected peaks against theoretical bearing frequencies
def compare_fault_frequencies(peaks, bearing_frequencies):
    comparisons = {}

    for fault_name, expected_frequency in bearing_frequencies.items():
        harmonic_matches = []

        for harmonic in range(1, MAX_HARMONICS + 1):
            harmonic_frequency = expected_frequency * harmonic

            if harmonic_frequency > ENVELOPE_MAX_FREQUENCY:
                break

            if not peaks:
                continue

            closest_peak = min(
                peaks,
                key=lambda peak: abs(
                    peak["frequency"] - harmonic_frequency
                )
            )

            difference = abs(
                closest_peak["frequency"] - harmonic_frequency
            )

            if difference <= FREQUENCY_TOLERANCE:
                harmonic_matches.append({
                    "harmonic": harmonic,
                    "expected": harmonic_frequency,
                    "detected": closest_peak["frequency"],
                    "difference": difference,
                    "amplitude": closest_peak["amplitude"]
                })

        comparisons[fault_name] = {
            "fundamental": expected_frequency,
            "matches": harmonic_matches
        }

    return comparisons


# Plot individual envelope spectrum
def plot_envelope_spectrum(
    frequencies,
    amplitudes,
    class_name,
    file_id,
    bearing_frequencies
):
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(frequencies, amplitudes, label="Envelope spectrum")

    if bearing_frequencies is not None:
        for fault_name, frequency in bearing_frequencies.items():
            if frequency <= ENVELOPE_MAX_FREQUENCY:
                ax.axvline(
                    frequency,
                    linestyle="--",
                    alpha=0.7,
                    label=f"{fault_name}: {frequency:.1f} Hz"
                )

    ax.set_title(f"{class_name} Envelope Spectrum - File {file_id}")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")

    ax.set_xlim(0, ENVELOPE_MAX_FREQUENCY)
    ax.grid(True)
    ax.legend()

    fig.tight_layout()

    output_path = (
        RESULTS_DIR / "envelope"
        / f"{class_name.lower().replace(' ', '_')}_{file_id}_envelope.png"
    )

    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Saved envelope spectrum: {output_path}")


# Plot combined envelope spectrum comparison
def plot_envelope_comparison(results):
    fig, axes = plt.subplots(4, 4, figsize=(20, 14))
    axes = axes.flatten()

    for ax, result in zip(axes, results.values()):
        ax.plot(
            result["frequencies"],
            result["amplitudes"]
        )

        ax.set_title(
            f"{result['class_name']} - File {result['file_id']}"
        )
        ax.set_ylabel("Amplitude")
        ax.set_xlim(0, ENVELOPE_MAX_FREQUENCY)
        ax.grid(True)

    for ax in axes:
        ax.set_xlabel("Frequency (Hz)")

    fig.suptitle(
        "Bearing Fault Envelope Comparison - All Recordings"
    )
    fig.tight_layout()

    output_path = (
        RESULTS_DIR / "envelope" / "envelope_comparison.png"
    )

    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Saved envelope comparison: {output_path}")


# Save detected peak results
def save_peak_results(results):
    output_path = (
        RESULTS_DIR / "analysis" / "envelope_peak_analysis.csv"
    )

    with open(output_path, "w", newline="") as file:
        fieldnames = [
            "class",
            "file",
            "rpm",
            "peak_frequency",
            "peak_amplitude"
        ]

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for result in results.values():
            for peak in result["peaks"]:
                writer.writerow({
                    "class": result["class_name"],
                    "file": result["file_id"],
                    "rpm": result["rpm"],
                    "peak_frequency": peak["frequency"],
                    "peak_amplitude": peak["amplitude"]
                })

    print(f"Saved peak analysis: {output_path}")


# Save harmonic comparison results
def save_harmonic_results(results):
    output_path = (
        RESULTS_DIR / "analysis" / "harmonic_analysis.csv"
    )

    with open(output_path, "w", newline="") as file:
        fieldnames = [
            "class",
            "file",
            "rpm",
            "fault_frequency",
            "harmonic",
            "expected_frequency",
            "detected_frequency",
            "difference",
            "amplitude"
        ]

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for result in results.values():
            comparisons = result["comparisons"]

            if comparisons is None:
                continue

            for fault_name, comparison in comparisons.items():
                for match in comparison["matches"]:
                    writer.writerow({
                        "class": result["class_name"],
                        "file": result["file_id"],
                        "rpm": result["rpm"],
                        "fault_frequency": fault_name,
                        "harmonic": match["harmonic"],
                        "expected_frequency": match["expected"],
                        "detected_frequency": match["detected"],
                        "difference": match["difference"],
                        "amplitude": match["amplitude"]
                    })

    print(f"Saved harmonic analysis: {output_path}")


# Save recording-level feature summary
def save_feature_summary(results):
    output_path = (
        RESULTS_DIR / "analysis" / "fault_feature_summary.csv"
    )

    fieldnames = [
        "class",
        "file",
        "rpm",

        # Time-domain features
        "mean",
        "std",
        "rms",
        "peak_to_peak",
        "kurtosis",
        "skewness",
        "crest_factor",

        # Envelope features
        "envelope_rms",
        "envelope_kurtosis",
        "dominant_envelope_frequency",
        "max_envelope_amplitude",
        "spectral_centroid",
        "spectral_entropy",

        # Harmonic features
        "ftf_harmonic_count",
        "bpfo_harmonic_count",
        "bpfi_harmonic_count",
        "bsf_harmonic_count",

        # Fundamental amplitudes
        "ftf_fundamental_amplitude",
        "bpfo_fundamental_amplitude",
        "bpfi_fundamental_amplitude",
        "bsf_fundamental_amplitude"
    ]

    with open(output_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for result in results.values():
            row = {
                "class": result["class_name"],
                "file": result["file_id"],
                "rpm": result["rpm"]
            }

            # Add time-domain features
            row.update(result["time_features"])

            # Add envelope features
            row.update(result["envelope_features"])

            # Add harmonic features
            comparisons = result["comparisons"]

            for fault_name in ["FTF", "BPFO", "BPFI", "BSF"]:
                count_column = (
                    f"{fault_name.lower()}_harmonic_count"
                )

                amplitude_column = (
                    f"{fault_name.lower()}_fundamental_amplitude"
                )

                if comparisons is None:
                    row[count_column] = None
                    row[amplitude_column] = None
                    continue

                matches = comparisons[fault_name]["matches"]

                # Count detected harmonic matches
                row[count_column] = len(matches)

                # Extract fundamental amplitude if detected
                fundamental_match = next(
                    (
                        match for match in matches
                        if match["harmonic"] == 1
                    ),
                    None
                )

                row[amplitude_column] = (
                    fundamental_match["amplitude"]
                    if fundamental_match is not None
                    else None
                )

            writer.writerow(row)

    print(f"Saved feature summary: {output_path}")


# Analyze all recordings using FFT
def analyze_fft():
    results = {}

    print("\n" + "=" * 60)
    print("FFT ANALYSIS")
    print("=" * 60)

    for class_name, file_ids in DATASET_FILES.items():
        for file_id in file_ids:
            print(f"\nAnalyzing {file_id}.mat | Class: {class_name}")

            signal = load_signal(file_id)

            frequencies, amplitudes = calculate_fft(signal)

            results[file_id] = {
                "class_name": class_name,
                "file_id": file_id,
                "frequencies": frequencies,
                "amplitudes": amplitudes
            }

            plot_fft(
                frequencies,
                amplitudes,
                class_name,
                file_id
            )

            print(f"  Signal samples: {len(signal):,}")
            print(f"  Duration: {len(signal) / SAMPLE_RATE:.2f} seconds")

    plot_fft_comparison(results)

    return results


# Analyze all recordings using envelope analysis
def analyze_envelope():
    results = {}

    print("\n" + "=" * 60)
    print("ENVELOPE ANALYSIS")
    print("=" * 60)

    for class_name, file_ids in DATASET_FILES.items():
        for file_id in file_ids:
            print(f"\nAnalyzing {file_id}.mat | Class: {class_name}")

            signal = load_signal(file_id)

            # Calculate time-domain features
            time_features = calculate_time_domain_features(signal)

            # Extract RPM from MATLAB metadata
            rpm = get_rpm(file_id)

            # Calculate theoretical bearing frequencies if RPM is available
            bearing_frequencies = (
                calculate_bearing_frequencies(rpm)
                if rpm is not None
                else None
            )

            # Isolate high-frequency vibrations
            filtered_signal = bandpass_filter(signal)

            # Extract vibration envelope
            envelope = calculate_envelope(filtered_signal)

            # Calculate envelope frequency spectrum
            frequencies, amplitudes = calculate_envelope_spectrum(envelope)

            # Calculate envelope features
            envelope_features = calculate_envelope_features(
                envelope,
                frequencies,
                amplitudes
            )

            # Detect prominent peaks
            peaks = find_spectral_peaks(
                frequencies,
                amplitudes
            )

            # Compare detected peaks with theoretical frequencies
            comparisons = (
                compare_fault_frequencies(peaks, bearing_frequencies)
                if bearing_frequencies is not None
                else None
            )

            results[file_id] = {
                "class_name": class_name,
                "file_id": file_id,
                "rpm": rpm,
                "frequencies": frequencies,
                "amplitudes": amplitudes,
                "bearing_frequencies": bearing_frequencies,
                "peaks": peaks,
                "comparisons": comparisons,
                "time_features": time_features,
                "envelope_features": envelope_features
            }

            plot_envelope_spectrum(
                frequencies,
                amplitudes,
                class_name,
                file_id,
                bearing_frequencies
            )

            if rpm is not None:
                print(f"\n  RPM: {rpm:.0f}")
            else:
                print("\n  RPM: Unavailable")

            print(f"  Filter range: {LOW_CUT}-{HIGH_CUT} Hz")

            if bearing_frequencies is not None:
                print("\n  THEORETICAL BEARING FREQUENCIES")

                for name, frequency in bearing_frequencies.items():
                    print(f"    {name}: {frequency:.2f} Hz")
            else:
                print(
                    "\n  Theoretical bearing frequencies skipped "
                    "(RPM unavailable)"
                )

            print("\n  DETECTED ENVELOPE PEAKS")

            for peak in peaks:
                print(
                    f"    {peak['frequency']:.2f} Hz"
                    f" | Amplitude: {peak['amplitude']:.6f}"
                )

            if comparisons is not None:
                print("\n  HARMONIC FREQUENCY COMPARISON")

                for name, comparison in comparisons.items():
                    print(f"\n    {name}:")
                    print(
                        f"      Fundamental: "
                        f"{comparison['fundamental']:.2f} Hz"
                    )

                    if comparison["matches"]:
                        for match in comparison["matches"]:
                            print(
                                f"      {match['harmonic']}x | "
                                f"Expected: {match['expected']:.2f} Hz | "
                                f"Detected: {match['detected']:.2f} Hz | "
                                f"Difference: {match['difference']:.2f} Hz | "
                                f"Amplitude: {match['amplitude']:.6f}"
                            )
                    else:
                        print("      No harmonic matches detected")

    plot_envelope_comparison(results)

    return results


# Main execution
def main():
    # Create output directories
    (RESULTS_DIR / "fft").mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "envelope").mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "analysis").mkdir(parents=True, exist_ok=True)

    # Run FFT analysis
    analyze_fft()

    # Run envelope analysis
    envelope_results = analyze_envelope()

    # Save detected peaks
    save_peak_results(envelope_results)

    # Save harmonic comparisons
    save_harmonic_results(envelope_results)

    # Save recording-level feature summary
    save_feature_summary(envelope_results)

    print("\n" + "=" * 60)
    print("SIGNAL ANALYSIS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()