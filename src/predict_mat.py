
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.io import loadmat
from scipy.signal import hilbert

import extract_features as feature_extractor


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "models" / "best_bearing_model.joblib"
FEATURE_COLUMNS_PATH = ROOT_DIR / "models" / "feature_columns.json"

OUTPUT_DIR = ROOT_DIR / "data" / "external" / "results"


# Load an external MATLAB recording
def load_external_recording(file_path, signal_key=None, rpm_override=None):
    if not file_path.exists():
        raise FileNotFoundError(
            f"MATLAB file not found: {file_path}"
        )

    data = loadmat(file_path)

    # Identify drive-end vibration signal
    if signal_key is None:
        signal_keys = [
            key for key in data
            if key.endswith("_DE_time")
        ]

        if len(signal_keys) != 1:
            raise ValueError(
                "Could not uniquely identify the drive-end signal. "
                f"Available candidates: {signal_keys}. "
                "Specify the signal using --signal-key."
            )

        signal_key = signal_keys[0]

    if signal_key not in data:
        raise KeyError(
            f"Signal key {signal_key} not found in {file_path.name}"
        )

    if not signal_key.endswith("_DE_time"):
        raise ValueError(
            "The model was trained using drive-end vibration signals. "
            "Specify a drive-end signal ending in _DE_time."
        )

    signal = np.asarray(data[signal_key]).squeeze()
    signal = signal.astype(np.float64)

    if signal.ndim != 1:
        raise ValueError(
            "Drive-end signal must be one-dimensional."
        )

    if len(signal) < feature_extractor.BEARING_WINDOW_SIZE:
        raise ValueError(
            "Recording is too short for the 4-second bearing analysis."
        )

    if not np.all(np.isfinite(signal)):
        raise ValueError(
            "Non-finite values found in the vibration signal."
        )

    # Extract RPM from MATLAB metadata
    if rpm_override is not None:
        rpm = float(rpm_override)

    else:
        prefix = signal_key.removesuffix("_DE_time")
        rpm_key = f"{prefix}RPM"

        if rpm_key in data:
            rpm = float(np.asarray(data[rpm_key]).squeeze())

        else:
            rpm_keys = [
                key for key in data
                if key.endswith("RPM")
            ]

            if len(rpm_keys) == 1:
                rpm = float(
                    np.asarray(data[rpm_keys[0]]).squeeze()
                )

            else:
                raise ValueError(
                    "Could not determine RPM from the MATLAB file. "
                    "Provide it using --rpm."
                )

    if not np.isfinite(rpm) or rpm <= 0:
        raise ValueError("Invalid RPM value.")

    return signal, rpm, signal_key


# Extract features from an external recording
def extract_external_features(signal, rpm):
    rows = []

    # Apply the same bandpass filter used during training
    filtered_signal = feature_extractor.bandpass_filter(signal)

    # Calculate envelope for the full recording
    envelope = np.abs(hilbert(filtered_signal))

    # Generate windows using the original settings
    starts = range(
        0,
        len(signal) - feature_extractor.WINDOW_SIZE + 1,
        feature_extractor.STRIDE
    )

    for window_index, start in enumerate(starts):
        end = start + feature_extractor.WINDOW_SIZE

        signal_window = signal[start:end]
        envelope_window = envelope[start:end]

        # Get longer envelope segment for bearing analysis
        bearing_center = (
            start + feature_extractor.WINDOW_SIZE // 2
        )

        bearing_start = (
            bearing_center
            - feature_extractor.BEARING_WINDOW_SIZE // 2
        )

        bearing_end = (
            bearing_start
            + feature_extractor.BEARING_WINDOW_SIZE
        )

        # Skip windows without a complete centered bearing segment
        if (
            bearing_start < 0
            or bearing_end > len(envelope)
        ):
            continue

        bearing_envelope_window = envelope[
            bearing_start:bearing_end
        ]

        # Calculate the same 62 features used during training
        features = feature_extractor.calculate_window_features(
            signal_window,
            envelope_window,
            bearing_envelope_window,
            rpm
        )

        rows.append({
            "window_index": window_index,
            "start_sample": start,
            "end_sample": end,
            **features
        })

    if not rows:
        raise ValueError(
            "No valid windows could be extracted from the recording."
        )

    return pd.DataFrame(rows)


# Load and validate trained model
def load_trained_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    if not FEATURE_COLUMNS_PATH.exists():
        raise FileNotFoundError(
            f"Feature column file not found: {FEATURE_COLUMNS_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    with open(
        FEATURE_COLUMNS_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        feature_columns = json.load(file)

    # Ensure the feature extractor matches the training features
    if feature_columns != feature_extractor.FEATURE_COLUMNS:
        raise ValueError(
            "Feature columns do not match the training configuration. "
            "Check extract_features.py and feature_columns.json."
        )

    if len(feature_columns) != 62:
        raise ValueError(
            f"Expected 62 features, found {len(feature_columns)}."
        )

    return model, feature_columns


# Generate predictions for the external recording
def predict_recording(
    file_path,
    model,
    feature_columns,
    actual_class=None,
    signal_key=None,
    rpm_override=None
):
    print("\n" + "=" * 60)
    print("EXTERNAL BEARING FAULT PREDICTION")
    print("=" * 60)

    # The current feature extractor is configured for 12 kHz
    sample_rate = feature_extractor.SAMPLE_RATE

    print(f"\nFile: {file_path.name}")
    print(f"Sampling rate: {sample_rate} Hz")

    # Load vibration signal
    signal, rpm, signal_key = load_external_recording(
        file_path,
        signal_key,
        rpm_override
    )

    print(f"Signal key: {signal_key}")
    print(f"Signal samples: {len(signal):,}")
    print(f"RPM: {rpm:.2f}")

    # Extract features
    print("\nExtracting vibration features...")

    feature_data = extract_external_features(
        signal,
        rpm
    )

    print(f"Windows extracted: {len(feature_data)}")

    # Prepare model inputs
    X = feature_data[feature_columns]

    if not np.all(np.isfinite(X.to_numpy(dtype=np.float64))):
        raise ValueError(
            "Non-finite feature values were generated."
        )

    # Generate predictions
    print("\nGenerating predictions...")

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    class_names = {
        label: name
        for name, label in feature_extractor.LABELS.items()
    }

    model_classes = list(model.classes_)

    if set(model_classes) != set(class_names):
        raise ValueError(
            "The saved model does not contain the expected four classes."
        )

    # Count predictions for each class
    prediction_counts = {
        class_name: int(
            np.sum(predictions == label)
        )
        for label, class_name in class_names.items()
    }

    total_windows = len(predictions)

    prediction_percentages = {
        class_name: (
            count / total_windows * 100
        )
        for class_name, count in prediction_counts.items()
    }

    # Determine recording-level majority prediction
    majority_label = max(
        prediction_counts,
        key=prediction_counts.get
    )

    # Calculate average class probabilities
    mean_probabilities = {}

    for index, label in enumerate(model_classes):
        class_name = class_names[label]

        mean_probabilities[class_name] = float(
            np.mean(probabilities[:, index])
        )

    mean_probability_prediction = max(
        mean_probabilities,
        key=mean_probabilities.get
    )

    # Create window-level prediction report
    prediction_data = feature_data[
        ["window_index", "start_sample", "end_sample"]
    ].copy()

    prediction_data["predicted_class"] = [
        class_names[int(label)]
        for label in predictions
    ]

    for index, label in enumerate(model_classes):
        class_name = class_names[label]
        probability_column = (
            f"probability_{class_name.lower().replace(' ', '_')}"
        )

        prediction_data[probability_column] = probabilities[:, index]

    if actual_class is not None:
        prediction_data["actual_class"] = actual_class

        prediction_data["correct"] = (
            prediction_data["predicted_class"] == actual_class
        )

        window_accuracy = float(
            prediction_data["correct"].mean()
        )

    else:
        window_accuracy = None

    # Save prediction report
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    predictions_path = (
        OUTPUT_DIR / f"{file_path.stem}_predictions.csv"
    )

    prediction_data.to_csv(
        predictions_path,
        index=False
    )

    # Create recording-level summary
    summary = {
        "file": file_path.name,
        "signal_key": signal_key,
        "sample_rate": sample_rate,
        "rpm": rpm,
        "signal_samples": len(signal),
        "windows_analyzed": total_windows,
        "actual_class": actual_class,
        "majority_prediction": majority_label,
        "mean_probability_prediction": mean_probability_prediction,
        "prediction_counts": prediction_counts,
        "prediction_percentages": prediction_percentages,
        "mean_class_probabilities": mean_probabilities,
        "window_accuracy": window_accuracy
    }

    if actual_class is not None:
        summary["recording_prediction_correct"] = (
            majority_label == actual_class
        )

    summary_path = (
        OUTPUT_DIR / f"{file_path.stem}_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            indent=4
        )

    # Display results
    print("\n" + "=" * 60)
    print("PREDICTION RESULTS")
    print("=" * 60)

    print("\nWindow predictions:")

    for class_name, count in prediction_counts.items():
        percentage = prediction_percentages[class_name]

        print(
            f"{class_name:<15} "
            f"{count:>4} windows "
            f"({percentage:>6.2f}%)"
        )

    print("\nAverage class probabilities:")

    for class_name, probability in mean_probabilities.items():
        print(
            f"{class_name:<15} "
            f"{probability * 100:>7.2f}%"
        )

    print(f"\nMajority prediction: {majority_label}")

    print(
        "Mean probability prediction: "
        f"{mean_probability_prediction}"
    )

    if actual_class is not None:
        print(f"\nActual class: {actual_class}")
        print(f"Window accuracy: {window_accuracy:.4f}")

        print(
            "Recording prediction correct: "
            f"{majority_label == actual_class}"
        )

    print("\nSaved results:")
    print(f"  {predictions_path}")
    print(f"  {summary_path}")

    return summary


# Main execution
def main():
    parser = argparse.ArgumentParser(
        description="Predict bearing faults from an external CWRU MAT file."
    )

    parser.add_argument(
        "mat_file",
        type=Path,
        help="Path to the external MATLAB recording."
    )

    parser.add_argument(
        "--actual-class",
        choices=list(feature_extractor.LABELS.keys()),
        default=None,
        help="Known bearing condition for evaluation."
    )

    parser.add_argument(
        "--signal-key",
        default=None,
        help="Specific drive-end MATLAB signal key."
    )

    parser.add_argument(
        "--rpm",
        type=float,
        default=None,
        help="Override RPM if it is missing from the MATLAB file."
    )

    parser.add_argument(
        "--sample-rate",
        type=int,
        default=12000,
        help="Sampling rate in Hz. The current model supports 12000 Hz only."
    )

    args = parser.parse_args()

    file_path = args.mat_file.resolve()

    # Prevent incorrect use with incompatible sampling rates
    if args.sample_rate != feature_extractor.SAMPLE_RATE:
        raise ValueError(
            f"This model requires {feature_extractor.SAMPLE_RATE} Hz. "
            "Resampling and validation for other sampling rates "
            "have not been implemented."
        )

    # Load trained model
    model, feature_columns = load_trained_model()

    # Predict external recording
    predict_recording(
        file_path,
        model,
        feature_columns,
        actual_class=args.actual_class,
        signal_key=args.signal_key,
        rpm_override=args.rpm
    )


if __name__ == "__main__":
    main()
