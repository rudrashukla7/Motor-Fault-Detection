
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "features" / "all_features.csv"
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# DATASET CONFIGURATION
# ============================================================

RANDOM_STATE = 42

CLASS_NAMES = {
    0: "Normal",
    1: "Inner Race",
    2: "Ball",
    3: "Outer Race",
}

EXPECTED_SPLITS = ["train", "val", "test"]

# These columns describe the recording or the extracted window.
# They must not be used as model input features.
METADATA_COLUMNS = [
    "class",
    "label",
    "file",
    "rpm",
    "split",
    "window_index",
    "start_sample",
    "end_sample",
]


# ============================================================
# LOAD DATA
# ============================================================

def load_dataset():
    print("\n" + "=" * 60)
    print("LOADING FEATURE DATASET")
    print("=" * 60)

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {DATA_FILE}"
        )

    data = pd.read_csv(DATA_FILE)

    if data.empty:
        raise ValueError("The feature dataset is empty.")

    required_columns = METADATA_COLUMNS

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if data["label"].isna().any():
        raise ValueError("The label column contains missing values.")

    if data["file"].isna().any():
        raise ValueError("The file column contains missing values.")

    if data["split"].isna().any():
        raise ValueError("The split column contains missing values.")

    data["label"] = pd.to_numeric(
        data["label"],
        errors="raise"
    ).astype(int)

    data["split"] = data["split"].astype(str).str.lower()

    # Confirm that the labels correspond to the expected classes.
    observed_labels = set(data["label"].unique())
    expected_labels = set(CLASS_NAMES.keys())

    if observed_labels != expected_labels:
        raise ValueError(
            f"Unexpected labels. Found {observed_labels}, "
            f"expected {expected_labels}."
        )

    # Confirm that the class names and numerical labels agree.
    for label, class_name in CLASS_NAMES.items():
        observed_names = set(
            data.loc[data["label"] == label, "class"].astype(str).unique()
        )

        if observed_names != {class_name}:
            raise ValueError(
                f"Label {label} should correspond to '{class_name}', "
                f"but found {observed_names}."
            )

    observed_splits = set(data["split"].unique())

    if observed_splits != set(EXPECTED_SPLITS):
        raise ValueError(
            f"Unexpected dataset splits: {observed_splits}"
        )

    print(f"Total windows: {len(data)}")
    print(f"Total columns: {len(data.columns)}")

    print("\nWindows per split:")
    print(data["split"].value_counts().reindex(EXPECTED_SPLITS))

    print("\nWindows per class:")
    print(
        data.groupby(["split", "class"])
        .size()
        .unstack(fill_value=0)
    )

    return data


# ============================================================
# VALIDATE RECORDING-LEVEL SPLIT
# ============================================================

def validate_recording_split(data):
    print("\n" + "=" * 60)
    print("VALIDATING RECORDING-LEVEL SPLIT")
    print("=" * 60)

    files_by_split = {
        split: set(
            data.loc[data["split"] == split, "file"].astype(str)
        )
        for split in EXPECTED_SPLITS
    }

    for split in EXPECTED_SPLITS:
        print(
            f"{split}: "
            f"{sorted(files_by_split[split])}"
        )

    for i, first_split in enumerate(EXPECTED_SPLITS):
        for second_split in EXPECTED_SPLITS[i + 1:]:
            overlap = (
                files_by_split[first_split]
                & files_by_split[second_split]
            )

            if overlap:
                raise ValueError(
                    "Recording leakage detected. "
                    f"Files appear in both {first_split} and "
                    f"{second_split}: {sorted(overlap)}"
                )

    print("\nRecording-level split is valid.")


# ============================================================
# PREPARE FEATURES AND LABELS
# ============================================================

def prepare_data(data):
    print("\n" + "=" * 60)
    print("PREPARING MODEL INPUTS")
    print("=" * 60)

    feature_columns = [
        column
        for column in data.columns
        if column not in METADATA_COLUMNS
    ]

    if not feature_columns:
        raise ValueError("No numerical feature columns were found.")

    # Convert feature columns to numeric values.
    # Invalid entries become NaN and are handled by the imputer.
    features = data[feature_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Do not silently accept columns containing no usable values.
    entirely_missing = features.columns[
        features.isna().all()
    ].tolist()

    if entirely_missing:
        raise ValueError(
            "These feature columns contain no usable numerical values: "
            f"{entirely_missing}"
        )

    # Check for infinite values.
    features = features.replace(
        [np.inf, -np.inf],
        np.nan
    )

    labels = data["label"]

    print(f"Number of input features: {len(feature_columns)}")

    print("\nFeature columns:")
    for column in feature_columns:
        print(f"  {column}")

    print(
        f"\nMissing feature values: "
        f"{int(features.isna().sum().sum())}"
    )

    return features, labels, feature_columns


# ============================================================
# CREATE MODELS
# ============================================================

def create_models():
    models = {
        "Random Forest": Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_features="sqrt",
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                )
            )
        ]),

        "Extra Trees": Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "classifier",
                ExtraTreesClassifier(
                    n_estimators=300,
                    max_features="sqrt",
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                )
            )
        ]),

        "SVM": Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            ),
            (
                "classifier",
                SVC(
                    kernel="rbf",
                    C=1.0,
                    gamma="scale",
                    class_weight="balanced"
                )
            )
        ])
    }

    return models


# ============================================================
# EVALUATE MODEL
# ============================================================

def evaluate_model(model, features, labels):
    predictions = model.predict(features)

    return {
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),
        "macro_f1": float(
            f1_score(
                labels,
                predictions,
                average="macro",
                zero_division=0
            )
        ),
        "predictions": predictions
    }


# ============================================================
# TRAIN AND COMPARE MODELS
# ============================================================

def train_models(
    X_train,
    y_train,
    X_val,
    y_val
):
    print("\n" + "=" * 60)
    print("TRAINING AND VALIDATING MODELS")
    print("=" * 60)

    models = create_models()
    results = []

    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")

        model.fit(X_train, y_train)

        evaluation = evaluate_model(
            model,
            X_val,
            y_val
        )

        result = {
            "model": model_name,
            "accuracy": evaluation["accuracy"],
            "balanced_accuracy": evaluation["balanced_accuracy"],
            "macro_f1": evaluation["macro_f1"]
        }

        results.append(result)

        print(f"Validation accuracy: {evaluation['accuracy']:.4f}")
        print(
            "Validation balanced accuracy: "
            f"{evaluation['balanced_accuracy']:.4f}"
        )
        print(f"Validation macro F1: {evaluation['macro_f1']:.4f}")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by=["macro_f1", "balanced_accuracy"],
        ascending=False
    ).reset_index(drop=True)

    results_df.to_csv(
        MODEL_DIR / "validation_model_comparison.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("VALIDATION MODEL COMPARISON")
    print("=" * 60)

    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]["model"]

    print(f"\nSelected model: {best_model_name}")

    return best_model_name, results_df


# ============================================================
# FINAL TRAINING AND TEST EVALUATION
# ============================================================

def final_evaluation(
    best_model_name,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    test_data,
    feature_columns
):
    print("\n" + "=" * 60)
    print("FINAL MODEL TRAINING")
    print("=" * 60)

    models = create_models()
    final_model = models[best_model_name]

    # Retrain the selected model using train + validation.
    # The test set remains completely separate.
    X_train_val = pd.concat(
        [X_train, X_val],
        axis=0
    )

    y_train_val = pd.concat(
        [y_train, y_val],
        axis=0
    )

    final_model.fit(
        X_train_val,
        y_train_val
    )

    print(
        f"Final training windows: {len(X_train_val)}"
    )

    print(
        f"Final test windows: {len(X_test)}"
    )

    print("\nEvaluating on the untouched test set...")

    evaluation = evaluate_model(
        final_model,
        X_test,
        y_test
    )

    predictions = evaluation["predictions"]

    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)

    print(
        f"Test accuracy: "
        f"{evaluation['accuracy']:.4f}"
    )

    print(
        f"Test balanced accuracy: "
        f"{evaluation['balanced_accuracy']:.4f}"
    )

    print(
        f"Test macro F1: "
        f"{evaluation['macro_f1']:.4f}"
    )

    print("\nClassification report:")

    report = classification_report(
        y_test,
        predictions,
        labels=list(CLASS_NAMES.keys()),
        target_names=list(CLASS_NAMES.values()),
        zero_division=0
    )

    print(report)

    print("\nConfusion matrix:")

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=list(CLASS_NAMES.keys())
    )

    confusion_df = pd.DataFrame(
        matrix,
        index=list(CLASS_NAMES.values()),
        columns=list(CLASS_NAMES.values())
    )

    print(confusion_df)

    # Save the final trained model.
    model_path = MODEL_DIR / "best_bearing_model.joblib"

    joblib.dump(
        final_model,
        model_path
    )

    # Save the feature order required for future predictions.
    feature_path = MODEL_DIR / "feature_columns.json"

    with open(feature_path, "w", encoding="utf-8") as file:
        json.dump(
            feature_columns,
            file,
            indent=4
        )

    # Save the test confusion matrix.
    confusion_df.to_csv(
        MODEL_DIR / "test_confusion_matrix.csv"
    )

    # Save test predictions with their recording/window metadata.
    prediction_df = test_data[
        [
            "class",
            "label",
            "file",
            "rpm",
            "window_index"
        ]
    ].copy()

    prediction_df["predicted_label"] = predictions
    prediction_df["predicted_class"] = [
        CLASS_NAMES[int(label)]
        for label in predictions
    ]

    prediction_df["correct"] = (
        prediction_df["label"]
        == prediction_df["predicted_label"]
    )

    prediction_df.to_csv(
        MODEL_DIR / "test_predictions.csv",
        index=False
    )

    # Save final evaluation metrics.
    metrics = {
        "selected_model": best_model_name,
        "test_accuracy": evaluation["accuracy"],
        "test_balanced_accuracy": evaluation["balanced_accuracy"],
        "test_macro_f1": evaluation["macro_f1"],
        "training_windows": int(len(X_train_val)),
        "test_windows": int(len(X_test)),
        "number_of_features": int(len(feature_columns)),
        "classification_report": classification_report(
            y_test,
            predictions,
            labels=list(CLASS_NAMES.keys()),
            target_names=list(CLASS_NAMES.values()),
            output_dict=True,
            zero_division=0
        )
    }

    with open(
        MODEL_DIR / "test_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metrics,
            file,
            indent=4
        )

    print("\nSaved model and evaluation files:")
    print(f"  {model_path}")
    print(f"  {feature_path}")
    print(f"  {MODEL_DIR / 'validation_model_comparison.csv'}")
    print(f"  {MODEL_DIR / 'test_confusion_matrix.csv'}")
    print(f"  {MODEL_DIR / 'test_predictions.csv'}")
    print(f"  {MODEL_DIR / 'test_metrics.json'}")


# ============================================================
# MAIN
# ============================================================

def main():
    data = load_dataset()

    validate_recording_split(data)

    features, labels, feature_columns = prepare_data(data)

    train_mask = data["split"] == "train"
    val_mask = data["split"] == "val"
    test_mask = data["split"] == "test"

    X_train = features.loc[train_mask]
    y_train = labels.loc[train_mask]

    X_val = features.loc[val_mask]
    y_val = labels.loc[val_mask]

    X_test = features.loc[test_mask]
    y_test = labels.loc[test_mask]

    test_data = data.loc[test_mask].reset_index(drop=True)

    # Ensure every class is represented in each split.
    for split_name, split_labels in [
        ("train", y_train),
        ("val", y_val),
        ("test", y_test)
    ]:
        missing_labels = (
            set(CLASS_NAMES.keys())
            - set(split_labels.unique())
        )

        if missing_labels:
            raise ValueError(
                f"The {split_name} split is missing labels: "
                f"{missing_labels}"
            )

    print("\nDataset dimensions:")
    print(f"Training:   {X_train.shape}")
    print(f"Validation: {X_val.shape}")
    print(f"Testing:    {X_test.shape}")

    best_model_name, results_df = train_models(
        X_train,
        y_train,
        X_val,
        y_val
    )

    final_evaluation(
        best_model_name,
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        test_data,
        feature_columns
    )

    print("\n" + "=" * 60)
    print("MODEL TRAINING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
