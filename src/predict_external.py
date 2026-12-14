import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.io import loadmat
from scipy.signal import hilbert

import src.features.extract_features as feature_extractor


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "models" / "best_bearing_model.joblib"
FEATURE_COLUMNS_PATH = ROOT_DIR / "models" / "feature_columns.json"

EXTERNAL_DIR = ROOT_DIR / "data" / "external" 

OUTPUT_DIR = ROOT_DIR / "data" / "external" / "results"

ACTUAL_CLASSES = {
    "147.mat": "Outer Race",
    "146.mat": "Outer Race",
    "145.mat": "Outer Race",
    "144.mat": "Outer Race",
    "210.mat": "Inner Race",
    "171.mat": "Inner Race",
    "185.mat": "Ball",
    "223.mat": "Ball",
    "198.mat": "Outer Race",
    "234.mat": "Outer Race",
    "237.mat": "Outer Race",
    "169.mat": "Inner Race",
    "172.mat": "Inner Race",
    "209.mat": "Inner Race",
    "211.mat": "Inner Race",
    "187.mat": "Ball",
    "188.mat": "Ball",
    "224.mat": "Ball",
    "222.mat": "Ball",
    "197.mat": "Outer Race",
    "199.mat": "Outer Race",
    "235.mat": "Outer Race",
    "249.mat": "Outer Race",
    "248.mat": "Outer Race",
    "247.mat": "Outer Race",
    "246.mat": "Outer Race",
    "B_11_2": "Ball",
    "B_12_1": "Ball",
    "B_12_2": "Ball",
    "B_13_1": "Ball",
    "B_13_2": "Ball",

}

FALLBACK_RPM = {
    "3004.mat": 1730,
    "3005.mat": 1797,
    "3006.mat": 1730,
    "3007.mat": 1797,
}

# ============================================================
# LOAD EXTERNAL MATLAB RECORDING
# ============================================================

def load_external_recording(
    file_path,
    signal_key=None,
    rpm_override=None
):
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
            "Recording is too short for the bearing analysis."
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

            rpm = float(
                np.asarray(data[rpm_key]).squeeze()
            )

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

                # Use fallback RPM for recordings without identifiable RPM
                rpm = FALLBACK_RPM.get(file_path.name)

                if rpm is None:
                    raise ValueError(
                        "Could not determine RPM from the MATLAB file. "
                        "Provide it using --rpm or add it to FALLBACK_RPM."
                    )

                rpm = float(rpm)

    if not np.isfinite(rpm) or rpm <= 0:
        raise ValueError("Invalid RPM value.")

    return signal, rpm, signal_key


# ============================================================
# EXTRACT FEATURES FROM EXTERNAL RECORDING
# ============================================================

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

        # Calculate the same features used during training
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


# ============================================================
# LOAD AND VALIDATE TRAINED MODEL
# ============================================================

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

    if not isinstance(feature_columns, list):
        raise ValueError(
            "feature_columns.json must contain a list."
        )

    if not all(
        isinstance(column, str)
        for column in feature_columns
    ):
        raise ValueError(
            "Feature column names must all be strings."
        )

    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError(
            "Duplicate feature columns found."
        )

    # Ensure the feature extractor matches the training features
    if feature_columns != feature_extractor.FEATURE_COLUMNS:
        raise ValueError(
            "Feature columns do not match the training configuration. "
            "Check extract_features.py and feature_columns.json."
        )

    # CHANGED: no hardcoded feature count
    expected_count = len(feature_extractor.FEATURE_COLUMNS)

    if len(feature_columns) != expected_count:
        raise ValueError(
            f"Expected {expected_count} features, "
            f"found {len(feature_columns)}."
        )

    # Validate the trained model's expected input dimensions
    if (
        hasattr(model, "n_features_in_")
        and model.n_features_in_ != len(feature_columns)
    ):
        raise ValueError(
            f"The model expects {model.n_features_in_} features, "
            f"but {len(feature_columns)} were loaded."
        )

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "The trained model does not support predict_proba()."
        )

    return model, feature_columns


# ============================================================
# GENERATE PREDICTIONS FOR ONE RECORDING
# ============================================================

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

    # Verify that all expected features exist
    missing_features = [
        column for column in feature_columns
        if column not in feature_data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing extracted features: {missing_features}"
        )

    # Prepare model inputs in the original training order
    X = feature_data[feature_columns]

    if not np.all(
        np.isfinite(X.to_numpy(dtype=np.float64))
    ):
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

    if probabilities.shape != (
        len(feature_data),
        len(model_classes)
    ):
        raise ValueError(
            "Unexpected prediction probability dimensions."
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
    # In a tie, the first class in LABELS order wins.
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

    # Optional actual-class evaluation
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

    # ========================================================
    # SAVE INDIVIDUAL PREDICTION REPORT
    # ========================================================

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

    # ========================================================
    # CREATE RECORDING-LEVEL SUMMARY
    # ========================================================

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

        summary["mean_probability_prediction_correct"] = (
            mean_probability_prediction == actual_class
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

    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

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


# ============================================================
# BATCH PREDICTION FOR ALL EXTERNAL CWRU RECORDINGS
# ============================================================

def predict_all_recordings(
    external_dir,
    model,
    feature_columns
):

    print("\n" + "=" * 60)
    print("BATCH EXTERNAL CWRU PREDICTION")
    print("=" * 60)

    if not external_dir.exists():
        raise FileNotFoundError(
            f"External CWRU directory not found: {external_dir}"
        )

    if not external_dir.is_dir():
        raise NotADirectoryError(
            f"Expected a directory: {external_dir}"
        )

    # Find all MATLAB recordings directly inside the directory
    mat_files = sorted(
        [
            path for path in external_dir.rglob("*.mat")
            if path.is_file()
            and path.suffix.lower() == ".mat"
        ],
        key=lambda path: path.name.lower()
    )

    if not mat_files:
        raise ValueError(
            f"No MATLAB files found in {external_dir}"
        )

    print(f"\nFound {len(mat_files)} MATLAB recordings.")

    successful_results = []
    failed_results = []

    # Process each recording independently
    for index, file_path in enumerate(mat_files, start=1):

        print("\n" + "#" * 60)

        print(
            f"RECORDING {index}/{len(mat_files)}: "
            f"{file_path.name}"
        )

        print("#" * 60)

        try:

            # CHANGED: known classes from ACTUAL_CLASSES are passed in
            # so each recording is scored. Files not listed there are
            # predicted without evaluation (actual_class=None).
            summary = predict_recording(
                file_path=file_path,
                model=model,
                feature_columns=feature_columns,
                actual_class=ACTUAL_CLASSES.get(file_path.name)
            )

            successful_results.append(summary)

        except Exception as error:

            print(f"\nERROR processing {file_path.name}:")
            print(f"  {error}")

            failed_results.append({
                "file": file_path.name,
                "error": str(error)
            })

    # ========================================================
    # SAVE COMBINED RESULTS
    # ========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    batch_csv_path = None

    if successful_results:

        summary_df = pd.DataFrame(successful_results)

        # Convert dictionaries into JSON strings for CSV storage
        dictionary_columns = [
            "prediction_counts",
            "prediction_percentages",
            "mean_class_probabilities"
        ]

        for column in dictionary_columns:

            summary_df[column] = summary_df[column].apply(
                lambda value: json.dumps(value)
            )

        batch_csv_path = (
            OUTPUT_DIR / "external_batch_summary.csv"
        )

        summary_df.to_csv(
            batch_csv_path,
            index=False
        )

    # Combined JSON retains the original dictionary structures
    batch_results = {
        "total_files": len(mat_files),
        "successful_files": len(successful_results),
        "failed_files": len(failed_results),
        "results": successful_results,
        "errors": failed_results
    }

    batch_json_path = (
        OUTPUT_DIR / "external_batch_results.json"
    )

    with open(
        batch_json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            batch_results,
            file,
            indent=4
        )

    # ========================================================
    # DISPLAY FINAL BATCH SUMMARY
    # ========================================================

    print("\n" + "=" * 60)
    print("BATCH PREDICTION SUMMARY")
    print("=" * 60)

    print(f"\nTotal recordings: {len(mat_files)}")
    print(f"Successful: {len(successful_results)}")
    print(f"Failed: {len(failed_results)}")

    if successful_results:

        # CHANGED: table now shows the actual class and correctness
        result_df = pd.DataFrame([
            {
                "File": result["file"],
                "Actual": result["actual_class"] or "-",
                "Majority prediction": (
                    result["majority_prediction"]
                ),
                "Mean probability prediction": (
                    result["mean_probability_prediction"]
                ),
                "Correct": (
                    result.get("recording_prediction_correct", "-")
                )
            }
            for result in successful_results
        ])

        print("\nRecording predictions:")
        print(result_df.to_string(index=False))

        # CHANGED: recording-level accuracy over labelled files
        labelled = [
            result for result in successful_results
            if result["actual_class"] is not None
        ]

        if labelled:

            majority_correct = sum(
                result["recording_prediction_correct"]
                for result in labelled
            )

            mean_probability_correct = sum(
                result["mean_probability_prediction_correct"]
                for result in labelled
            )

            print(
                "\nRecording-level accuracy (majority vote): "
                f"{majority_correct}/{len(labelled)} "
                f"({majority_correct / len(labelled) * 100:.1f}%)"
            )

            print(
                "Recording-level accuracy (mean probability): "
                f"{mean_probability_correct}/{len(labelled)} "
                f"({mean_probability_correct / len(labelled) * 100:.1f}%)"
            )

    if failed_results:

        print("\nFailed recordings:")

        for result in failed_results:

            print(
                f"  {result['file']}: {result['error']}"
            )

    print("\nSaved batch results:")

    if batch_csv_path is not None:
        print(f"  {batch_csv_path}")

    print(f"  {batch_json_path}")

    return batch_results


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Predict bearing faults from an external CWRU "
            "MATLAB recording or an entire directory."
        )
    )

    parser.add_argument(
        "mat_file",
        type=Path,
        nargs="?",
        default=EXTERNAL_DIR,
        help=(
            "MATLAB file or directory containing MATLAB files. "
            "Defaults to data/external/cwru."
        )
    )

    parser.add_argument(
        "--actual-class",
        choices=list(feature_extractor.LABELS.keys()),
        default=None,
        help="Known bearing condition for single-file evaluation."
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
        help="Override RPM if it is missing from a MATLAB file."
    )

    parser.add_argument(
        "--sample-rate",
        type=int,
        default=12000,
        help="Sampling rate in Hz. The current model supports 12000 Hz only."
    )

    args = parser.parse_args()

    input_path = args.mat_file.resolve()

    # ========================================================
    # VALIDATE SAMPLING RATE
    # ========================================================

    if args.sample_rate != feature_extractor.SAMPLE_RATE:

        raise ValueError(
            f"This model requires "
            f"{feature_extractor.SAMPLE_RATE} Hz. "
            "Resampling and validation for other sampling rates "
            "have not been implemented."
        )

    # ========================================================
    # LOAD MODEL ONCE
    # ========================================================

    model, feature_columns = load_trained_model()

    # ========================================================
    # BATCH PREDICTION
    # ========================================================

    if input_path.is_dir():

        if args.actual_class is not None:

            parser.error(
                "--actual-class cannot be used when processing "
                "an entire directory."
            )

        if args.signal_key is not None or args.rpm is not None:

            parser.error(
                "--signal-key and --rpm are only supported "
                "for individual recordings."
            )

        predict_all_recordings(
            external_dir=input_path,
            model=model,
            feature_columns=feature_columns
        )

    # ========================================================
    # INDIVIDUAL PREDICTION
    # ========================================================

    elif input_path.is_file():

        predict_recording(
            file_path=input_path,
            model=model,
            feature_columns=feature_columns,
            actual_class=args.actual_class,
            signal_key=args.signal_key,
            rpm_override=args.rpm
        )

    else:

        raise FileNotFoundError(
            f"Input file or directory not found: {input_path}"
        )


if __name__ == "__main__":
    main()