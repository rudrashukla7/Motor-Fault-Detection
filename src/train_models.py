from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.svm import SVC


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "features" / "all_features.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

CLASS_NAMES = {
    0: "Normal",
    1: "Inner Race",
    2: "Ball",
    3: "Outer Race",
}

EXPECTED_SPLITS = {"train", "val", "test"}

# Metadata must never be passed to the classifier.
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

# Used only to construct operating-condition CV groups.
# RPM is NOT included in the model's input features.
RPM_GROUP_WIDTH = 25


# ============================================================
# DATA LOADING AND VALIDATION
# ============================================================

def load_dataset():
    print("\n" + "=" * 72)
    print("LOADING FEATURE DATASET")
    print("=" * 72)

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Feature dataset not found: {DATA_FILE}")

    data = pd.read_csv(DATA_FILE)

    if data.empty:
        raise ValueError("The feature dataset is empty.")

    missing = [column for column in METADATA_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if data[METADATA_COLUMNS].isna().any().any():
        missing_by_column = data[METADATA_COLUMNS].isna().sum()
        missing_by_column = missing_by_column[missing_by_column > 0]
        raise ValueError(
            "Metadata contains missing values:\n"
            f"{missing_by_column.to_string()}"
        )

    data["label"] = pd.to_numeric(data["label"], errors="raise").astype(int)
    data["rpm"] = pd.to_numeric(data["rpm"], errors="raise")
    data["split"] = data["split"].astype(str).str.strip().str.lower()
    data["file"] = data["file"].astype(str).str.strip()
    data["class"] = data["class"].astype(str).str.strip()

    observed_labels = set(data["label"].unique())
    expected_labels = set(CLASS_NAMES)
    if observed_labels != expected_labels:
        raise ValueError(
            f"Unexpected labels. Found {observed_labels}; expected {expected_labels}."
        )

    for label, expected_name in CLASS_NAMES.items():
        names = set(data.loc[data["label"] == label, "class"].unique())
        if names != {expected_name}:
            raise ValueError(
                f"Label {label} must correspond to '{expected_name}', found {names}."
            )

    observed_splits = set(data["split"].unique())
    if observed_splits != EXPECTED_SPLITS:
        raise ValueError(
            f"Unexpected splits: {observed_splits}; expected {EXPECTED_SPLITS}."
        )

    print(f"Total windows: {len(data):,}")
    print(f"Total columns: {len(data.columns)}")
    print("\nWindows per split:")
    print(data["split"].value_counts().reindex(["train", "val", "test"]))

    print("\nWindows per class and split:")
    print(
        data.groupby(["split", "class"], observed=False)
        .size()
        .unstack(fill_value=0)
    )

    return data


def validate_recording_split(data):
    print("\n" + "=" * 72)
    print("VALIDATING RECORDING-LEVEL SPLIT")
    print("=" * 72)

    # Each original recording must have exactly one class, RPM and split.
    recording_summary = data.groupby("file").agg(
        class_count=("class", "nunique"),
        label_count=("label", "nunique"),
        rpm_count=("rpm", "nunique"),
        split_count=("split", "nunique"),
        windows=("file", "size"),
        class_name=("class", "first"),
        rpm=("rpm", "median"),
        split=("split", "first"),
    )

    invalid = recording_summary[
        (recording_summary["class_count"] != 1)
        | (recording_summary["label_count"] != 1)
        | (recording_summary["rpm_count"] != 1)
        | (recording_summary["split_count"] != 1)
    ]
    if not invalid.empty:
        raise ValueError(
            "A recording has inconsistent class, label, RPM or split metadata:\n"
            f"{invalid.to_string()}"
        )

    files_by_split = {
        split: set(data.loc[data["split"] == split, "file"].unique())
        for split in sorted(EXPECTED_SPLITS)
    }

    for split, files in files_by_split.items():
        print(f"{split}: {sorted(files)}")

    split_names = ["train", "val", "test"]
    for index, first in enumerate(split_names):
        for second in split_names[index + 1 :]:
            overlap = files_by_split[first] & files_by_split[second]
            if overlap:
                raise ValueError(
                    "Recording leakage detected. These files appear in both "
                    f"'{first}' and '{second}': {sorted(overlap)}"
                )

    print("\nRecording-level split is valid.")
    return recording_summary


def prepare_features(data):
    feature_columns = [
        column for column in data.columns if column not in METADATA_COLUMNS
    ]

    if not feature_columns:
        raise ValueError("No model feature columns were found.")

    features = data[feature_columns].apply(pd.to_numeric, errors="coerce")
    features = features.replace([np.inf, -np.inf], np.nan)

    entirely_missing = features.columns[features.isna().all()].tolist()
    if entirely_missing:
        raise ValueError(
            "These feature columns contain no usable values: "
            f"{entirely_missing}"
        )

    print(f"\nModel input features: {len(feature_columns)}")
    print(f"Missing feature values: {int(features.isna().sum().sum()):,}")

    # Retain a check against accidental metadata leakage or unexpected changes.
    if len(feature_columns) != 62:
        warnings.warn(
            f"Expected 62 numerical features but found {len(feature_columns)}. "
            "Check the feature extractor and feature CSV before training."
        )

    return features, feature_columns


# ============================================================
# OPERATING-CONDITION GROUPS FOR CROSS-VALIDATION
# ============================================================

def build_operating_condition_groups(rows):
    """Group recordings with similar RPM so each CV fold holds out a condition.

    The current dataset has three approximate RPM bands:
      - around 1800 RPM
      - around 1775 RPM
      - around 1750 RPM

    These correspond to the three operating-load conditions in the current
    train + validation recordings. RPM is used only to define CV groups; it is
    not passed to the classifier.
    """
    rpm = pd.to_numeric(rows["rpm"], errors="raise").to_numpy(dtype=float)
    groups = (np.round(rpm / RPM_GROUP_WIDTH) * RPM_GROUP_WIDTH).astype(int)
    return groups


def validate_cv_groups(model_selection_data, groups):
    group_summary = (
        model_selection_data.assign(cv_group=groups)
        .groupby(["cv_group", "class"], observed=False)["file"]
        .nunique()
        .unstack(fill_value=0)
    )

    print("\nRecording counts per operating-condition CV group:")
    print(group_summary)

    if group_summary.shape[0] < 3:
        raise ValueError(
            "At least three distinct RPM groups are required for the current "
            "leave-one-operating-condition-out validation."
        )

    expected_classes = set(CLASS_NAMES.values())
    if set(group_summary.columns) != expected_classes:
        raise ValueError(
            "The operating-condition groups do not contain all four classes. "
            "Review the RPM grouping or dataset split."
        )

    missing = group_summary.columns[group_summary.eq(0).any()].tolist()
    if missing:
        raise ValueError(
            "Every CV group must contain at least one recording of every class. "
            f"Missing class coverage for: {missing}"
        )


# ============================================================
# RECORDING-BALANCED SAMPLE WEIGHTS
# ============================================================

def make_recording_balanced_weights(rows):
    """Give each recording equal influence within its class.

    For each class, every recording contributes the same total weight, no
    matter how many overlapping windows were extracted from that recording.
    Each class also receives the same total weight.
    """
    per_recording_windows = rows.groupby("file")["file"].transform("size")
    recordings_per_class = rows.groupby("label")["file"].transform("nunique")

    weights = 1.0 / (per_recording_windows.to_numpy() * recordings_per_class.to_numpy())

    # Mean weight of 1 keeps the scale of the fit parameters intuitive.
    weights = weights * (len(weights) / weights.sum())
    return weights.astype(float)


# ============================================================
# MODEL CANDIDATES
# ============================================================

def create_models():
    """All candidates accept the same original 62 input features.

    The regularized linear models are intentionally included as strong
    baselines: tree models can learn recording-specific amplitude thresholds,
    while a scaled linear model tests whether a simpler decision boundary
    generalizes just as well.
    """
    return {
        "Power Logistic Regression (C=0.3)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("power", PowerTransformer(method="yeo-johnson", standardize=True)),
            ("classifier", LogisticRegression(
                C=0.3,
                max_iter=5000,
                random_state=RANDOM_STATE,
            )),
        ]),
        "Power Logistic Regression (C=1.0)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("power", PowerTransformer(method="yeo-johnson", standardize=True)),
            ("classifier", LogisticRegression(
                C=1.0,
                max_iter=5000,
                random_state=RANDOM_STATE,
            )),
        ]),
        "RBF SVM (C=1)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                C=1.0,
                kernel="rbf",
                gamma="scale",
                probability=True,
                random_state=RANDOM_STATE,
            )),
        ]),
        "RBF SVM (C=10)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                C=10.0,
                kernel="rbf",
                gamma="scale",
                probability=True,
                random_state=RANDOM_STATE,
            )),
        ]),
        "Extra Trees (leaf=5)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", ExtraTreesClassifier(
                n_estimators=400,
                max_features="sqrt",
                min_samples_leaf=5,
                class_weight=None,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
        "Random Forest (leaf=5)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(
                n_estimators=400,
                max_features="sqrt",
                min_samples_leaf=5,
                class_weight=None,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
        "Extra Trees (leaf=3)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", ExtraTreesClassifier(
                n_estimators=400,
                max_features="sqrt",
                min_samples_leaf=3,
                class_weight=None,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
        "Random Forest (leaf=3)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(
                n_estimators=400,
                max_features="sqrt",
                min_samples_leaf=3,
                class_weight=None,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
    }


# ============================================================
# METRICS AND RECORDING-LEVEL AGGREGATION
# ============================================================

def calculate_metrics(y_true, predictions):
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "macro_f1": float(f1_score(
            y_true,
            predictions,
            labels=list(CLASS_NAMES),
            average="macro",
            zero_division=0,
        )),
    }


def aggregate_recording_predictions(rows, probabilities, class_order):
    """Average window probabilities so each original recording gets one vote."""
    probability_columns = [f"probability_{CLASS_NAMES[int(c)].lower().replace(' ', '_')}" for c in class_order]
    records = []

    temp = rows[["file", "class", "label", "rpm", "split"]].reset_index(drop=True).copy()
    temp["_row_index"] = np.arange(len(temp))

    for file_name, group in temp.groupby("file", sort=True):
        indices = group["_row_index"].to_numpy()
        mean_probabilities = probabilities[indices].mean(axis=0)
        predicted_index = int(np.argmax(mean_probabilities))
        predicted_label = int(class_order[predicted_index])

        row = {
            "file": file_name,
            "class": group["class"].iloc[0],
            "label": int(group["label"].iloc[0]),
            "rpm": float(group["rpm"].median()),
            "split": group["split"].iloc[0],
            "windows": int(len(group)),
            "predicted_label": predicted_label,
            "predicted_class": CLASS_NAMES[predicted_label],
            "correct": predicted_label == int(group["label"].iloc[0]),
        }

        for index, column in enumerate(probability_columns):
            row[column] = float(mean_probabilities[index])

        records.append(row)

    return pd.DataFrame(records)


def print_metrics(title, y_true, predictions):
    metrics = calculate_metrics(y_true, predictions)
    print(f"\n{title}")
    print(f"Accuracy:          {metrics['accuracy']:.4f}")
    print(f"Balanced accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"Macro F1:          {metrics['macro_f1']:.4f}")
    return metrics


# ============================================================
# GROUPED CROSS-VALIDATION AND MODEL SELECTION
# ============================================================

def select_model(X, rows, feature_columns):
    print("\n" + "=" * 72)
    print("LEAVE-ONE-OPERATING-CONDITION-OUT MODEL SELECTION")
    print("=" * 72)
    print(
        "Each fold holds out an entire RPM/load group. Windows from a held-out "
        "recording never appear in that fold's training data."
    )

    groups = build_operating_condition_groups(rows)
    validate_cv_groups(rows, groups)

    y = rows["label"].to_numpy(dtype=int)
    splitter = LeaveOneGroupOut()
    class_order = np.array(sorted(CLASS_NAMES))

    results = []
    oof_outputs = {}

    for model_name, base_model in create_models().items():
        print(f"\nEvaluating {model_name}...")

        oof_probabilities = np.full((len(rows), len(class_order)), np.nan, dtype=float)

        for fold_number, (train_indices, validation_indices) in enumerate(
            splitter.split(X, y, groups),
            start=1,
        ):
            X_fold_train = X.iloc[train_indices]
            y_fold_train = y[train_indices]
            fold_train_rows = rows.iloc[train_indices]
            X_fold_validation = X.iloc[validation_indices]

            validation_groups = np.unique(groups[validation_indices])
            if len(validation_groups) != 1:
                raise RuntimeError("A CV validation fold contains multiple RPM groups.")

            model = clone(base_model)
            sample_weights = make_recording_balanced_weights(fold_train_rows)

            model.fit(
                X_fold_train,
                y_fold_train,
                classifier__sample_weight=sample_weights,
            )

            fold_probabilities = model.predict_proba(X_fold_validation)
            model_classes = model.named_steps["classifier"].classes_

            # Map probability columns explicitly to the declared class order.
            for probability_index, label in enumerate(model_classes):
                destination_index = int(np.where(class_order == int(label))[0][0])
                oof_probabilities[validation_indices, destination_index] = (
                    fold_probabilities[:, probability_index]
                )

            print(
                f"  Fold {fold_number}: held-out RPM group "
                f"{int(validation_groups[0])}, "
                f"{len(validation_indices)} windows, "
                f"{fold_train_rows['file'].nunique()} training recordings"
            )

        if np.isnan(oof_probabilities).any():
            raise RuntimeError(f"Incomplete out-of-fold predictions for {model_name}.")

        window_predictions = class_order[np.argmax(oof_probabilities, axis=1)]
        recording_predictions = aggregate_recording_predictions(
            rows,
            oof_probabilities,
            class_order,
        )

        window_metrics = calculate_metrics(y, window_predictions)
        recording_metrics = calculate_metrics(
            recording_predictions["label"],
            recording_predictions["predicted_label"],
        )

        result = {
            "model": model_name,
            "recording_accuracy": recording_metrics["accuracy"],
            "recording_balanced_accuracy": recording_metrics["balanced_accuracy"],
            "recording_macro_f1": recording_metrics["macro_f1"],
            "window_accuracy": window_metrics["accuracy"],
            "window_balanced_accuracy": window_metrics["balanced_accuracy"],
            "window_macro_f1": window_metrics["macro_f1"],
        }
        results.append(result)

        oof_frame = rows[
            ["class", "label", "file", "rpm", "split", "window_index"]
        ].reset_index(drop=True).copy()
        oof_frame["predicted_label"] = window_predictions
        oof_frame["predicted_class"] = [CLASS_NAMES[int(v)] for v in window_predictions]
        oof_frame["correct"] = oof_frame["label"].to_numpy() == window_predictions

        for index, label in enumerate(class_order):
            probability_column = (
                f"probability_{CLASS_NAMES[int(label)].lower().replace(' ', '_')}"
            )
            oof_frame[probability_column] = oof_probabilities[:, index]

        oof_outputs[model_name] = (oof_frame, recording_predictions)

        print(
            f"  Recording-level macro F1: {recording_metrics['macro_f1']:.4f} | "
            f"balanced accuracy: {recording_metrics['balanced_accuracy']:.4f}"
        )
        print(
            f"  Window-level macro F1:    {window_metrics['macro_f1']:.4f} | "
            f"balanced accuracy: {window_metrics['balanced_accuracy']:.4f}"
        )

    results_df = pd.DataFrame(results)

    # The primary objective is one prediction per original recording, not one
    # prediction per overlapping window. Window-level metrics are tie-breakers.
    results_df["complexity_rank"] = results_df["model"].map({
        "Power Logistic Regression (C=0.3)": 0,
        "Power Logistic Regression (C=1.0)": 1,
        "RBF SVM (C=1)": 2,
        "RBF SVM (C=10)": 3,
        "Extra Trees (leaf=5)": 4,
        "Random Forest (leaf=5)": 5,
        "Extra Trees (leaf=3)": 6,
        "Random Forest (leaf=3)": 7,
    })

    results_df = results_df.sort_values(
        by=[
            "recording_macro_f1",
            "recording_balanced_accuracy",
            "recording_accuracy",
            "window_macro_f1",
            "window_balanced_accuracy",
            "complexity_rank",
        ],
        ascending=[False, False, False, False, False, True],
        kind="stable",
    ).reset_index(drop=True)

    comparison_path = MODEL_DIR / "validation_model_comparison.csv"
    results_df.to_csv(comparison_path, index=False)

    best_model_name = str(results_df.iloc[0]["model"])
    best_oof_windows, best_oof_recordings = oof_outputs[best_model_name]
    best_oof_windows.to_csv(MODEL_DIR / "validation_oof_window_predictions.csv", index=False)
    best_oof_recordings.to_csv(MODEL_DIR / "validation_oof_recording_predictions.csv", index=False)

    print("\n" + "=" * 72)
    print("GROUPED CROSS-VALIDATION COMPARISON")
    print("=" * 72)
    print(results_df.drop(columns=["complexity_rank"]).to_string(index=False))
    print(f"\nSelected model: {best_model_name}")
    print(f"Saved comparison: {comparison_path}")

    print("\nSelected model recording-level out-of-fold report:")
    print(classification_report(
        best_oof_recordings["label"],
        best_oof_recordings["predicted_label"],
        labels=list(CLASS_NAMES),
        target_names=list(CLASS_NAMES.values()),
        zero_division=0,
    ))

    return best_model_name, results_df, best_oof_recordings


# ============================================================
# FINAL FIT, TEST EVALUATION AND SAVING
# ============================================================

def save_feature_importance(model, feature_columns):
    classifier = model.named_steps["classifier"]
    importance = None
    importance_type = None

    if hasattr(classifier, "feature_importances_"):
        importance = classifier.feature_importances_
        importance_type = "tree impurity importance"
    elif hasattr(classifier, "coef_"):
        coefficients = np.asarray(classifier.coef_)
        importance = np.mean(np.abs(coefficients), axis=0)
        importance_type = "mean absolute standardized coefficient"

    if importance is None or len(importance) != len(feature_columns):
        print("\nThis selected model does not expose direct feature importance.")
        return

    importance_df = pd.DataFrame({
        "feature": feature_columns,
        "importance": importance,
        "importance_type": importance_type,
    }).sort_values("importance", ascending=False)

    output_path = MODEL_DIR / "feature_importance.csv"
    importance_df.to_csv(output_path, index=False)

    print("\nTop 20 model feature weights (not causal explanations):")
    print(importance_df.head(20).to_string(index=False))
    print(f"Saved feature weights: {output_path}")


def final_evaluation(
    best_model_name,
    X_train_val,
    train_val_rows,
    X_test,
    test_rows,
    feature_columns,
    cv_results,
):
    print("\n" + "=" * 72)
    print("FINAL MODEL FIT")
    print("=" * 72)

    final_model = create_models()[best_model_name]
    sample_weights = make_recording_balanced_weights(train_val_rows)

    final_model.fit(
        X_train_val,
        train_val_rows["label"].to_numpy(dtype=int),
        classifier__sample_weight=sample_weights,
    )

    print(f"Training windows: {len(X_train_val):,}")
    print(f"Training recordings: {train_val_rows['file'].nunique()}")
    print(f"Test windows: {len(X_test):,}")
    print(f"Test recordings: {test_rows['file'].nunique()}")

    print("\nEvaluating the test split once. It is not used for model selection.")
    class_order = np.array(sorted(CLASS_NAMES))
    test_probabilities = final_model.predict_proba(X_test)
    classifier_classes = final_model.named_steps["classifier"].classes_

    aligned_probabilities = np.zeros(
        (len(X_test), len(class_order)),
        dtype=float,
    )
    for probability_index, label in enumerate(classifier_classes):
        destination_index = int(np.where(class_order == int(label))[0][0])
        aligned_probabilities[:, destination_index] = test_probabilities[:, probability_index]

    window_predictions = class_order[np.argmax(aligned_probabilities, axis=1)]
    window_metrics = print_metrics(
        "TEST WINDOW-LEVEL METRICS",
        test_rows["label"].to_numpy(dtype=int),
        window_predictions,
    )

    recording_predictions = aggregate_recording_predictions(
        test_rows,
        aligned_probabilities,
        class_order,
    )
    recording_metrics = print_metrics(
        "TEST RECORDING-LEVEL METRICS (ONE VOTE PER ORIGINAL FILE)",
        recording_predictions["label"],
        recording_predictions["predicted_label"],
    )

    print("\nWindow-level classification report:")
    print(classification_report(
        test_rows["label"],
        window_predictions,
        labels=list(CLASS_NAMES),
        target_names=list(CLASS_NAMES.values()),
        zero_division=0,
    ))

    print("\nRecording-level classification report:")
    print(classification_report(
        recording_predictions["label"],
        recording_predictions["predicted_label"],
        labels=list(CLASS_NAMES),
        target_names=list(CLASS_NAMES.values()),
        zero_division=0,
    ))

    window_confusion = confusion_matrix(
        test_rows["label"],
        window_predictions,
        labels=list(CLASS_NAMES),
    )
    recording_confusion = confusion_matrix(
        recording_predictions["label"],
        recording_predictions["predicted_label"],
        labels=list(CLASS_NAMES),
    )

    class_names = list(CLASS_NAMES.values())
    window_confusion_df = pd.DataFrame(
        window_confusion,
        index=class_names,
        columns=class_names,
    )
    recording_confusion_df = pd.DataFrame(
        recording_confusion,
        index=class_names,
        columns=class_names,
    )

    print("\nWindow-level confusion matrix:")
    print(window_confusion_df)
    print("\nRecording-level confusion matrix:")
    print(recording_confusion_df)

    # Save the model and exact original feature order. The model still expects
    # the same 62 numerical features produced by extract_features.py.
    model_path = MODEL_DIR / "best_bearing_model.joblib"
    joblib.dump(final_model, model_path)

    feature_path = MODEL_DIR / "feature_columns.json"
    with open(feature_path, "w", encoding="utf-8") as file:
        json.dump(feature_columns, file, indent=4)

    window_confusion_df.to_csv(MODEL_DIR / "test_confusion_matrix_windows.csv")
    recording_confusion_df.to_csv(MODEL_DIR / "test_confusion_matrix_recordings.csv")

    prediction_frame = test_rows[
        ["class", "label", "file", "rpm", "window_index"]
    ].reset_index(drop=True).copy()
    prediction_frame["predicted_label"] = window_predictions
    prediction_frame["predicted_class"] = [
        CLASS_NAMES[int(label)] for label in window_predictions
    ]
    prediction_frame["correct"] = (
        prediction_frame["label"].to_numpy() == window_predictions
    )

    for index, label in enumerate(class_order):
        column = f"probability_{CLASS_NAMES[int(label)].lower().replace(' ', '_')}"
        prediction_frame[column] = aligned_probabilities[:, index]

    prediction_frame.to_csv(MODEL_DIR / "test_predictions.csv", index=False)
    recording_predictions.to_csv(
        MODEL_DIR / "test_recording_predictions.csv",
        index=False,
    )

    metrics = {
        "selected_model": best_model_name,
        "model_selection_method": "leave-one-operating-condition-out grouped cross-validation",
        "cv_primary_metric": "recording-level macro F1",
        "rpm_group_width": RPM_GROUP_WIDTH,
        "number_of_features": int(len(feature_columns)),
        "training_windows": int(len(X_train_val)),
        "training_recordings": int(train_val_rows["file"].nunique()),
        "test_windows": int(len(X_test)),
        "test_recordings": int(test_rows["file"].nunique()),
        "cv_model_comparison": cv_results.drop(columns=["complexity_rank"]).to_dict(orient="records"),
        "test_window_metrics": window_metrics,
        "test_recording_metrics": recording_metrics,
        "test_window_classification_report": classification_report(
            test_rows["label"],
            window_predictions,
            labels=list(CLASS_NAMES),
            target_names=list(CLASS_NAMES.values()),
            output_dict=True,
            zero_division=0,
        ),
        "test_recording_classification_report": classification_report(
            recording_predictions["label"],
            recording_predictions["predicted_label"],
            labels=list(CLASS_NAMES),
            target_names=list(CLASS_NAMES.values()),
            output_dict=True,
            zero_division=0,
        ),
    }

    metrics_path = MODEL_DIR / "test_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    save_feature_importance(final_model, feature_columns)

    print("\nSaved model and evaluation files:")
    for path in [
        model_path,
        feature_path,
        MODEL_DIR / "validation_model_comparison.csv",
        MODEL_DIR / "validation_oof_window_predictions.csv",
        MODEL_DIR / "validation_oof_recording_predictions.csv",
        MODEL_DIR / "test_confusion_matrix_windows.csv",
        MODEL_DIR / "test_confusion_matrix_recordings.csv",
        MODEL_DIR / "test_predictions.csv",
        MODEL_DIR / "test_recording_predictions.csv",
        metrics_path,
    ]:
        print(f"  {path}")


# ============================================================
# MAIN
# ============================================================

def main():
    data = load_dataset()
    validate_recording_split(data)

    features, feature_columns = prepare_features(data)

    train_val_mask = data["split"].isin(["train", "val"])
    test_mask = data["split"] == "test"

    train_val_rows = data.loc[train_val_mask].reset_index(drop=True)
    test_rows = data.loc[test_mask].reset_index(drop=True)
    X_train_val = features.loc[train_val_mask].reset_index(drop=True)
    X_test = features.loc[test_mask].reset_index(drop=True)

    if train_val_rows.empty or test_rows.empty:
        raise ValueError("Both train/validation and test rows are required.")

    for split_name, rows in [("train + val", train_val_rows), ("test", test_rows)]:
        missing_labels = set(CLASS_NAMES) - set(rows["label"].unique())
        if missing_labels:
            raise ValueError(f"The {split_name} data is missing labels: {missing_labels}")

    print("\nModel-selection dataset:")
    print(f"  Windows: {len(train_val_rows):,}")
    print(f"  Recordings: {train_val_rows['file'].nunique()}")
    print("Final test dataset:")
    print(f"  Windows: {len(test_rows):,}")
    print(f"  Recordings: {test_rows['file'].nunique()}")

    best_model_name, cv_results, _ = select_model(
        X_train_val,
        train_val_rows,
        feature_columns,
    )

    final_evaluation(
        best_model_name,
        X_train_val,
        train_val_rows,
        X_test,
        test_rows,
        feature_columns,
        cv_results,
    )

    print("\n" + "=" * 72)
    print("MODEL TRAINING COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
