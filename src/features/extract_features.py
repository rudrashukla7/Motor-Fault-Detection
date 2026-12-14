from pathlib import Path
import csv

import numpy as np

from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.stats import kurtosis, skew


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "raw" / "cwru"
OUTPUT_DIR = ROOT_DIR / "data" / "processed" / "features"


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
    212: 1730.0,
    170: 1772.0,

    # Ball
    118: 1797.0,
    119: 1772.0,
    120: 1750.0,
    121: 1730.0,
    225: 1730.0,
    186: 1772.0,

    # Outer Race
    130: 1797.0,
    131: 1772.0,
    132: 1750.0,
    133: 1730.0,
    236: 1750.0,
    200: 1730.0
}


# Dataset configuration
SAMPLE_RATE = 12000

WINDOW_SIZE = 2048
STRIDE = 1024

DATASET_FILES = {
    "Normal": [97, 98, 99, 100],
    "Inner Race": [105, 106, 107, 108, 212, 170],
    "Ball": [118, 119, 120, 121, 225, 186],
    "Outer Race": [130, 131, 132, 133, 236, 200]
}

LABELS = {
    "Normal": 0,
    "Inner Race": 1,
    "Ball": 2,
    "Outer Race": 3
}


# Recording-level dataset split
TRAIN_FILES = [97, 98, 105, 106, 118, 119, 130, 131, 212, 170, 225, 186, 236, 200]
VAL_FILES = [99, 107, 120, 132]
TEST_FILES = [100, 108, 121, 133]

SPLIT_FILES = {
    "train": TRAIN_FILES,
    "val": VAL_FILES,
    "test": TEST_FILES
}


# Envelope analysis configuration
LOW_CUT = 2000
HIGH_CUT = 5000

ENVELOPE_MAX_FREQUENCY = 1000

# Longer window for bearing harmonic frequency resolution
BEARING_WINDOW_SIZE = SAMPLE_RATE * 4


# Bearing geometry
# Assumed drive-end bearing: 6205-2RS JEM
NUMBER_OF_BALLS = 9
BALL_DIAMETER = 0.3126
PITCH_DIAMETER = 1.537
CONTACT_ANGLE = 0.0

NUMBER_OF_HARMONICS = 8

# BPFI harmonics 7 and 8 are outside the 1000 Hz
# envelope analysis range for the selected recordings.
BEARING_HARMONIC_COUNTS = {
    "FTF": 8,
    "BPFO": 8,
    "BPFI": 6,
    "BSF": 8
}


# Envelope spectral frequency bands
ENVELOPE_BANDS = [
    (0, 50),
    (50, 100),
    (100, 200),
    (200, 500),
    (500, 1000)
]


# Output feature columns
# CHANGED: raw amplitude features (mean, std, rms, peak_to_peak,
# max_spectral_amplitude, envelope_mean, envelope_std, envelope_rms,
# envelope_max_spectral_amplitude) were removed because they scale
# with fault severity / signal gain.
FEATURE_COLUMNS = [
    # Time-domain features (scale-invariant)
    "kurtosis",
    "skewness",
    "crest_factor",
    "zero_crossing_rate",

    # Raw vibration frequency-domain features (scale-invariant)
    "dominant_frequency",
    "spectral_centroid",
    "spectral_bandwidth",
    "spectral_entropy",
    "spectral_rolloff",
    "spectral_flatness",

    # Envelope time-domain features (scale-invariant)
    "envelope_kurtosis",
    "envelope_crest_factor",

    # Envelope frequency-domain features (scale-invariant)
    "envelope_dominant_frequency",
    "envelope_spectral_centroid",
    "envelope_spectral_bandwidth",
    "envelope_spectral_entropy",
    "envelope_spectral_rolloff",
    "envelope_spectral_flatness",

    # Envelope frequency-band power ratios
    "envelope_band_power_0_50",
    "envelope_band_power_50_100",
    "envelope_band_power_100_200",
    "envelope_band_power_200_500",
    "envelope_band_power_500_1000"
]


# Bearing harmonic feature columns
BEARING_FREQUENCIES = ["FTF", "BPFO", "BPFI", "BSF"]

for frequency_name in BEARING_FREQUENCIES:
    for harmonic in range(
        1,
        BEARING_HARMONIC_COUNTS[frequency_name] + 1
    ):
        feature_name = (
            f"{frequency_name.lower()}_harmonic_{harmonic}"
        )

        FEATURE_COLUMNS.append(feature_name)


# Get recording split from original file ID
def get_split(file_id):
    for split, file_ids in SPLIT_FILES.items():
        if file_id in file_ids:
            return split

    raise ValueError(f"No dataset split assigned to file {file_id}")


# Load drive-end vibration signal and RPM
def load_recording(file_id):
    file_path = DATA_DIR / f"{file_id}.mat"

    if not file_path.exists():
        raise FileNotFoundError(f"Missing file: {file_path}")

    data = loadmat(file_path)

    # Load drive-end vibration signal
    signal_key = f"X{file_id:03d}_DE_time"

    if signal_key not in data:
        raise KeyError(
            f"Could not find {signal_key} in {file_path.name}"
        )

    signal = np.asarray(data[signal_key]).squeeze()
    signal = signal.astype(np.float64)

    if signal.ndim != 1 or len(signal) < WINDOW_SIZE:
        raise ValueError(
            f"Invalid signal length or shape in {file_path.name}"
        )

    if not np.all(np.isfinite(signal)):
        raise ValueError(
            f"Non-finite signal values in {file_path.name}"
        )

    # Extract RPM from MATLAB metadata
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
            else:
                print(
                    f"  Using approximate CWRU RPM of {rpm:.0f} "
                    f"for {file_path.name}"
                )

    if rpm_key in data:
        rpm = float(np.asarray(data[rpm_key]).squeeze())

        if not np.isfinite(rpm) or rpm <= 0:
            raise ValueError(
                f"Invalid RPM value in {file_path.name}"
            )

    return signal, rpm


# Calculate time-domain features
# CHANGED: only scale-invariant features are returned
def calculate_time_domain_features(signal):
    rms = np.sqrt(np.mean(signal ** 2))

    zero_crossing_rate = np.mean(
        signal[:-1] * signal[1:] < 0
    )

    return {
        "kurtosis": float(kurtosis(signal)),
        "skewness": float(skew(signal)),
        "crest_factor": (
            float(np.max(np.abs(signal)) / rms)
            if rms > 0
            else None
        ),
        "zero_crossing_rate": float(zero_crossing_rate)
    }


# Calculate frequency-domain features
# CHANGED: max_spectral_amplitude removed (amplitude-dependent)
def calculate_spectrum_features(
    signal,
    prefix="",
    max_frequency=None,
    calculate_band_power=False
):
    signal = np.asarray(signal, dtype=np.float64)

    # Remove DC component
    signal = signal - np.mean(signal)

    # Apply Hann window
    window = np.hanning(len(signal))
    windowed_signal = signal * window

    # Calculate FFT
    fft_values = np.fft.rfft(windowed_signal)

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

    # Restrict frequency range when requested
    mask = frequencies > 0

    if max_frequency is not None:
        mask &= frequencies <= max_frequency

    spectrum_frequencies = frequencies[mask]
    spectrum_amplitudes = amplitudes[mask]

    feature_names = [
        "dominant_frequency",
        "spectral_centroid",
        "spectral_bandwidth",
        "spectral_entropy",
        "spectral_rolloff",
        "spectral_flatness"
    ]

    features = {
        f"{prefix}{name}": None
        for name in feature_names
    }

    if calculate_band_power:
        for low, high in ENVELOPE_BANDS:
            features[
                f"{prefix}band_power_{low}_{high}"
            ] = None

    if len(spectrum_frequencies) == 0:
        return features

    # Calculate spectral power
    power = spectrum_amplitudes ** 2
    total_power = np.sum(power)

    if total_power <= 0:
        return features

    # Dominant frequency
    dominant_index = np.argmax(spectrum_amplitudes)

    dominant_frequency = spectrum_frequencies[dominant_index]

    # Spectral centroid
    spectral_centroid = (
        np.sum(spectrum_frequencies * power) / total_power
    )

    # Spectral bandwidth
    spectral_bandwidth = np.sqrt(
        np.sum(
            ((spectrum_frequencies - spectral_centroid) ** 2) * power
        ) / total_power
    )

    # Spectral entropy
    probabilities = power / total_power
    probabilities = probabilities[probabilities > 0]

    spectral_entropy = (
        -np.sum(probabilities * np.log2(probabilities))
        / np.log2(len(power))
        if len(power) > 1
        else 0.0
    )

    # Spectral rolloff at 85% of total power
    cumulative_power = np.cumsum(power)
    rolloff_index = np.searchsorted(
        cumulative_power,
        0.85 * total_power
    )

    rolloff_index = min(
        rolloff_index,
        len(spectrum_frequencies) - 1
    )

    spectral_rolloff = spectrum_frequencies[rolloff_index]

    # Spectral flatness
    epsilon = 1e-30

    spectral_flatness = (
        np.exp(np.mean(np.log(power + epsilon)))
        / np.mean(power + epsilon)
    )

    features.update({
        f"{prefix}dominant_frequency": float(dominant_frequency),
        f"{prefix}spectral_centroid": float(spectral_centroid),
        f"{prefix}spectral_bandwidth": float(spectral_bandwidth),
        f"{prefix}spectral_entropy": float(spectral_entropy),
        f"{prefix}spectral_rolloff": float(spectral_rolloff),
        f"{prefix}spectral_flatness": float(spectral_flatness)
    })

    # Calculate relative envelope power in frequency bands
    if calculate_band_power:
        for low, high in ENVELOPE_BANDS:
            band_mask = (
                (spectrum_frequencies >= low)
                & (spectrum_frequencies < high)
            )

            band_power = np.sum(power[band_mask])

            features[
                f"{prefix}band_power_{low}_{high}"
            ] = float(band_power / total_power)

    return features


# Calculate theoretical bearing frequencies
def calculate_bearing_frequencies(rpm):
    if rpm is None or not np.isfinite(rpm) or rpm <= 0:
        raise ValueError(
            "A valid positive RPM is required for bearing frequency calculations"
        )

    shaft_frequency = rpm / 60.0

    ball_ratio = BALL_DIAMETER / PITCH_DIAMETER
    contact_angle_factor = np.cos(CONTACT_ANGLE)

    ftf = (
        0.5
        * shaft_frequency
        * (1 - ball_ratio * contact_angle_factor)
    )

    bpfo = (
        NUMBER_OF_BALLS / 2
        * shaft_frequency
        * (1 - ball_ratio * contact_angle_factor)
    )

    bpfi = (
        NUMBER_OF_BALLS / 2
        * shaft_frequency
        * (1 + ball_ratio * contact_angle_factor)
    )

    bsf = (
        PITCH_DIAMETER / (2 * BALL_DIAMETER)
        * shaft_frequency
        * (1 - (ball_ratio * contact_angle_factor) ** 2)
    )

    return {
        "FTF": ftf,
        "BPFO": bpfo,
        "BPFI": bpfi,
        "BSF": bsf
    }


# Calculate bearing harmonic features
# CHANGED: harmonic amplitudes are divided by the mean envelope
# amplitude in the analysed band (peak-to-background ratio), so they
# no longer depend on signal gain / fault severity.
def calculate_bearing_harmonic_features(envelope, rpm):
    features = {}

    bearing_frequencies = calculate_bearing_frequencies(rpm)

    envelope = np.asarray(envelope, dtype=np.float64)

    if envelope.ndim != 1 or len(envelope) != BEARING_WINDOW_SIZE:
        raise ValueError(
            "Bearing envelope must be a one-dimensional "
            f"{BEARING_WINDOW_SIZE}-sample segment"
        )

    if not np.all(np.isfinite(envelope)):
        raise ValueError(
            "Non-finite values in bearing analysis envelope"
        )

    # Remove DC component
    envelope = envelope - np.mean(envelope)

    # Apply Hann window
    window = np.hanning(len(envelope))
    windowed_envelope = envelope * window

    # Calculate FFT
    fft_values = np.fft.rfft(windowed_envelope)

    frequencies = np.fft.rfftfreq(
        len(envelope),
        d=1 / SAMPLE_RATE
    )

    # Calculate single-sided amplitude spectrum
    amplitudes = (
        2 * np.abs(fft_values) / np.sum(window)
    )

    # Correct DC and Nyquist components
    amplitudes[0] /= 2

    if len(envelope) % 2 == 0:
        amplitudes[-1] /= 2

    # Calculate frequency resolution
    frequency_resolution = SAMPLE_RATE / len(envelope)

    # CHANGED: reference level for gain-independent harmonic ratios
    reference_mask = (
        (frequencies > 0)
        & (frequencies <= ENVELOPE_MAX_FREQUENCY)
    )

    reference_level = float(np.mean(amplitudes[reference_mask]))

    if reference_level <= 0:
        raise ValueError(
            "Envelope spectrum has no energy in the analysed band"
        )

    for frequency_name, fundamental in bearing_frequencies.items():
        for harmonic in range(
            1,
            BEARING_HARMONIC_COUNTS[frequency_name] + 1
        ):
            feature_name = (
                f"{frequency_name.lower()}_harmonic_{harmonic}"
            )

            expected_frequency = fundamental * harmonic

            # Skip harmonics outside the analyzed frequency range
            if expected_frequency > ENVELOPE_MAX_FREQUENCY:
                features[feature_name] = 0.0
                continue

            # Search within one FFT frequency bin
            lower_frequency = (
                expected_frequency - frequency_resolution
            )

            upper_frequency = (
                expected_frequency + frequency_resolution
            )

            mask = (
                (frequencies >= lower_frequency)
                & (frequencies <= upper_frequency)
                & (frequencies > 0)
                & (frequencies <= ENVELOPE_MAX_FREQUENCY)
            )

            if np.any(mask):
                # CHANGED: normalised by reference_level
                features[feature_name] = float(
                    np.max(amplitudes[mask]) / reference_level
                )

            else:
                features[feature_name] = 0.0

    return features


# Calculate all features for one window
# CHANGED: raw envelope mean/std/rms are no longer returned
def calculate_window_features(
    signal,
    envelope,
    bearing_envelope,
    rpm
):
    features = {}

    # Time-domain features
    features.update(
        calculate_time_domain_features(signal)
    )

    # Raw vibration frequency-domain features
    features.update(
        calculate_spectrum_features(signal)
    )

    # Envelope time-domain features
    envelope_rms = np.sqrt(np.mean(envelope ** 2))

    features.update({
        "envelope_kurtosis": float(kurtosis(envelope)),
        "envelope_crest_factor": (
            float(np.max(envelope) / envelope_rms)
            if envelope_rms > 0
            else None
        )
    })

    # Envelope frequency-domain features
    features.update(
        calculate_spectrum_features(
            envelope,
            prefix="envelope_",
            max_frequency=ENVELOPE_MAX_FREQUENCY,
            calculate_band_power=True
        )
    )

    # Bearing harmonic features
    features.update(
        calculate_bearing_harmonic_features(
            bearing_envelope,
            rpm
        )
    )

    return features


# Apply bandpass filter to full recording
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


# Extract features from every window in a recording
def extract_recording_features(
    signal,
    envelope,
    class_name,
    file_id,
    rpm,
    split
):
    rows = []

    if len(envelope) < BEARING_WINDOW_SIZE:
        raise ValueError(
            f"Recording {file_id} is too short for bearing analysis"
        )

    # Generate windows using the existing preprocessing settings
    starts = range(
        0,
        len(signal) - WINDOW_SIZE + 1,
        STRIDE
    )

    for window_index, start in enumerate(starts):
        end = start + WINDOW_SIZE

        signal_window = signal[start:end]
        envelope_window = envelope[start:end]

        # Get longer envelope segment for bearing analysis
        bearing_center = start + WINDOW_SIZE // 2

        bearing_start = (
            bearing_center - BEARING_WINDOW_SIZE // 2
        )

        bearing_end = bearing_start + BEARING_WINDOW_SIZE

        # Skip windows without a complete centered bearing segment
        if (
            bearing_start < 0
            or bearing_end > len(envelope)
        ):
            continue

        bearing_envelope_window = envelope[
            bearing_start:bearing_end
        ]

        # Calculate window features
        features = calculate_window_features(
            signal_window,
            envelope_window,
            bearing_envelope_window,
            rpm
        )

        row = {
            "class": class_name,
            "label": LABELS[class_name],
            "file": file_id,
            "rpm": rpm,
            "split": split,
            "window_index": window_index,
            "start_sample": start,
            "end_sample": end
        }

        row.update(features)

        rows.append(row)

    return rows


# Save feature dataset to CSV
def save_feature_csv(rows, output_path):
    metadata_columns = [
        "class",
        "label",
        "file",
        "rpm",
        "split",
        "window_index",
        "start_sample",
        "end_sample"
    ]

    fieldnames = metadata_columns + FEATURE_COLUMNS

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows):,} windows: {output_path}")


# Extract features from the complete dataset
def extract_features():
    all_rows = []

    split_rows = {
        "train": [],
        "val": [],
        "test": []
    }

    print("\n" + "=" * 60)
    print("WINDOW-LEVEL FEATURE EXTRACTION")
    print("=" * 60)

    for class_name, file_ids in DATASET_FILES.items():
        for file_id in file_ids:
            print(
                f"\nAnalyzing {file_id}.mat | "
                f"Class: {class_name}"
            )

            # Load original recording
            signal, rpm = load_recording(file_id)

            # Get original recording split
            split = get_split(file_id)

            # Apply bandpass filter to full recording
            filtered_signal = bandpass_filter(signal)

            # Calculate envelope for full recording
            envelope = np.abs(hilbert(filtered_signal))

            # Extract window-level features
            rows = extract_recording_features(
                signal,
                envelope,
                class_name,
                file_id,
                rpm,
                split
            )

            if not rows:
                raise ValueError(
                    f"No windows generated for file {file_id}"
                )

            all_rows.extend(rows)
            split_rows[split].extend(rows)

            print(f"  RPM: {rpm if rpm is not None else 'Unavailable'}")
            print(f"  Signal samples: {len(signal):,}")
            print(f"  Windows extracted: {len(rows):,}")
            print(f"  Dataset split: {split}")

    return all_rows, split_rows


# Main execution
def main():
    # Validate recording split
    all_file_ids = [
        file_id
        for file_ids in DATASET_FILES.values()
        for file_id in file_ids
    ]

    split_file_ids = (
        TRAIN_FILES + VAL_FILES + TEST_FILES
    )

    if (
        len(all_file_ids) != len(set(all_file_ids))
        or sorted(all_file_ids) != sorted(split_file_ids)
        or len(split_file_ids) != len(set(split_file_ids))
    ):
        raise ValueError(
            "Dataset files must appear exactly once across the splits"
        )

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Extract all window-level features
    all_rows, split_rows = extract_features()

    # Save complete dataset
    save_feature_csv(
        all_rows,
        OUTPUT_DIR / "all_features.csv"
    )

    # Save separate dataset splits
    for split, rows in split_rows.items():
        save_feature_csv(
            rows,
            OUTPUT_DIR / f"{split}_features.csv"
        )

    print("\n" + "=" * 60)
    print("FEATURE EXTRACTION COMPLETE")
    print("=" * 60)

    print(f"\nTotal windows: {len(all_rows):,}")

    for split, rows in split_rows.items():
        print(f"{split.capitalize()} windows: {len(rows):,}")

    print(f"\nOutput directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()