from __future__ import annotations

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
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
from sklearn.preprocessing import PowerTransformer


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "features" / "all_features.csv"
EXTERNAL_RESULTS_DIR = PROJECT_ROOT / "data" / "external" / "results"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

CLASS_NAMES = {
    0: "Normal",
    1: "Inner Race",
    2: "Ball",
    3: "Outer Race",
}
NAME_TO_LABEL = {name: label for label, name in CLASS_NAMES.items()}

# These CSVs contain the already-extracted, labelled external recordings.
# The old predicted_class / probability columns are ignored; actual_class
# supplies the ground-truth label for supervised transfer calibration.
EXTERNAL_RECORDINGS = {
    "171": "Inner Race",
    "185": "Ball",
    "198": "Outer Race",
    "210": "Inner Race",
}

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

# Feature-selection hypothesis from the earlier diagnostic work:
# broad spectral summaries are excluded from the reduced-feature candidates.
# The full 62-feature model remains a candidate for comparison.
BROAD_SPECTRAL_FEATURES = [
    "spectral_centroid",
    "spectral_bandwidth",
    "spectral_entropy",
    "spectral_rolloff",
    "spectral_flatness",
    "max_spectral_amplitude",
    "envelope_spectral_centroid",
    "envelope_spectral_bandwidth",
    "envelope_spectral_entropy",
    "envelope_spectral_rolloff",
    "envelope_spectral_flatness",
    "envelope_max_spectral_amplitude",
]


# ============================================================
# DATA LOADING
# ============================================================

def normalize_metadata(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data.columns = [str(column).strip() for column in data.columns]

    missing = [column for column in METADATA_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(
            f"Original feature dataset is missing metadata columns: {missing}"
        )

    if data[METADATA_COLUMNS].isna().any().any():
        raise ValueError("Original feature dataset contains missing metadata values.")

    data["label"] = pd.to_numeric(data["label"], errors="raise").astype(int)
    data["file"] = data["file"].astype(str).str.replace(r"\.0$", "", regex=True)
    data["class"] = data["class"].astype(str).str.strip()
    data["split"] = data["split"].astype(str).str.strip().str.lower()
    data["rpm"] = pd.to_numeric(data["rpm"], errors="raise")

    return data


def load_original_data() -> tuple[pd.DataFrame, list[str]]:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Original feature dataset not found: {DATA_FILE}")

    data = normalize_metadata(pd.read_csv(DATA_FILE))

    expected_splits = {"train", "val", "test"}
    observed_splits = set(data["split"].unique())
    if observed_splits != expected_splits:
        raise ValueError(
            f"Expected original splits {expected_splits}, got {observed_splits}"
        )

    observed_labels = set(data["label"].unique())
    if observed_labels != set(CLASS_NAMES):
        raise ValueError(
            f"Expected labels {set(CLASS_NAMES)}, got {observed_labels}"
        )

    for label, name in CLASS_NAMES.items():
        observed = set(data.loc[data["label"] == label, "class"].unique())
        if observed != {name}:
            raise ValueError(f"Label/name mismatch for {label}: {observed}")

    feature_columns = [
        column for column in data.columns if column not in METADATA_COLUMNS
    ]
    if len(feature_columns) != 62:
        raise ValueError(
            f"Expected the original 62 numerical features, found {len(feature_columns)}."
        )

    return data, feature_columns


def load_external_recordings(feature_columns: list[str]) -> pd.DataFrame:
    external_frames = []
    missing_files = []

    for file_id, expected_class in EXTERNAL_RECORDINGS.items():
        csv_path = EXTERNAL_RESULTS_DIR / f"{file_id}_predictions.csv"
        if not csv_path.exists():
            missing_files.append(str(csv_path))
            continue

        external = pd.read_csv(csv_path)
        external.columns = [str(column).strip() for column in external.columns]

        required = ["actual_class", "window_index"]
        missing_columns = [
            column for column in required if column not in external.columns
        ]
        if missing_columns:
            raise ValueError(
                f"{csv_path.name} is missing required columns: {missing_columns}. "
                "Regenerate it using predict_mat.py with --actual-class."
            )

        observed_classes = set(
            external["actual_class"].dropna().astype(str).str.strip().unique()
        )
        if observed_classes != {expected_class}:
            raise ValueError(
                f"{csv_path.name}: expected actual_class '{expected_class}', "
                f"found {observed_classes}. Check the file-to-label mapping."
            )

        missing_features = [
            column for column in feature_columns if column not in external.columns
        ]
        if missing_features:
            raise ValueError(
                f"{csv_path.name} is missing model features: {missing_features}"
            )

        frame = external[feature_columns].copy()
        frame["class"] = expected_class
        frame["label"] = NAME_TO_LABEL[expected_class]
        frame["file"] = str(file_id)
        frame["rpm"] = np.nan  # RPM is metadata only, not a model input.
        frame["split"] = "external"
        frame["window_index"] = pd.to_numeric(
            external["window_index"], errors="coerce"
        )

        for column in ["start_sample", "end_sample"]:
            if column in external.columns:
                frame[column] = pd.to_numeric(external[column], errors="coerce")
            else:
                frame[column] = np.nan

        external_frames.append(frame)
        print(
            f"Loaded external recording {file_id}: {len(frame)} windows, "
            f"actual class = {expected_class}"
        )

    if missing_files:
        missing_text = "\n".join(f"  {path}" for path in missing_files)
        raise FileNotFoundError(
            "The transfer-training script needs all four labelled external "
            "prediction CSVs. Missing:\n"
            f"{missing_text}\n\n"
            "Generate each with src/predict_mat.py and its --actual-class "
            "argument, then run this script again. The existing predictions "
            "inside those CSVs are ignored; only their 62 extracted features "
            "and actual_class are used."
        )

    result = pd.concat(external_frames, ignore_index=True)
    result = result[METADATA_COLUMNS + feature_columns]
    return result


# ============================================================
# VALIDATION AND FEATURE HANDLING
# ============================================================

def validate_recording_labels(rows: pd.DataFrame) -> None:
    check = rows.groupby("file").agg(
        classes=("class", "nunique"),
        labels=("label", "nunique"),
        windows=("label", "size"),
    )

    invalid = check[(check["classes"] != 1) | (check["labels"] != 1)]
    if not invalid.empty:
        raise ValueError(
            "Recording metadata is inconsistent:\n" f"{invalid.to_string()}"
        )


def make_recording_balanced_weights(rows: pd.DataFrame) -> np.ndarray:
    """Equal total weight per recording within class, then equalize classes."""
    windows_per_recording = (
        rows.groupby("file")["file"].transform("size").to_numpy()
    )
    recordings_per_class = (
        rows.groupby("label")["file"].transform("nunique").to_numpy()
    )

    weights = 1.0 / (windows_per_recording * recordings_per_class)
    weights *= len(weights) / weights.sum()
    return weights.astype(float)


def prepare_features(
    rows: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    X = rows[feature_columns].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    entirely_missing = X.columns[X.isna().all()].tolist()
    if entirely_missing:
        raise ValueError(
            f"Features entirely missing from this dataset: {entirely_missing}"
        )

    return X


def validate_class_coverage(rows: pd.DataFrame, context: str) -> None:
    observed = set(rows["label"].unique())
    expected = set(CLASS_NAMES)
    missing = expected - observed
    if missing:
        missing_names = [CLASS_NAMES[label] for label in sorted(missing)]
        raise ValueError(
            f"{context} is missing classes: {missing_names}. "
            "Each training fold must contain all four classes."
        )


# ============================================================
# MODEL CANDIDATES
# ============================================================

def make_pipeline(
    model_type: str,
    c_value: float = 0.3,
    selected_features: list[str] | None = None,
) -> Pipeline:
    if not selected_features:
        raise ValueError("selected_features must contain at least one feature.")

    selected_features = list(selected_features)
    selector = ColumnTransformer(
        [("selected_features", "passthrough", selected_features)],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    if model_type == "logistic":
        classifier = LogisticRegression(
            C=c_value,
            max_iter=6000,
            random_state=RANDOM_STATE,
        )
        return Pipeline([
            ("select", selector),
            ("imputer", SimpleImputer(strategy="median")),
            ("power", PowerTransformer(method="yeo-johnson", standardize=True)),
            ("classifier", classifier),
        ])

    if model_type == "extra_trees":
        classifier = ExtraTreesClassifier(
            n_estimators=500,
            max_features="sqrt",
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        return Pipeline([
            ("select", selector),
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", classifier),
        ])

    if model_type == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=500,
            max_features="sqrt",
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        return Pipeline([
            ("select", selector),
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", classifier),
        ])

    raise ValueError(f"Unknown model type: {model_type}")


def create_candidates(
    all_features: list[str],
) -> tuple[dict[str, Pipeline], dict[str, list[str]]]:
    missing_broad_features = [
        column
        for column in BROAD_SPECTRAL_FEATURES
        if column not in all_features
    ]
    if missing_broad_features:
        raise ValueError(
            "Expected broad spectral features are missing: "
            f"{missing_broad_features}"
        )

    reduced_features = [
        column
        for column in all_features
        if column not in BROAD_SPECTRAL_FEATURES
    ]

    if len(reduced_features) != len(all_features) - len(BROAD_SPECTRAL_FEATURES):
        raise RuntimeError("Unexpected reduced feature count.")

    candidates = {
        "Full 62 - Logistic C=0.3": make_pipeline(
            "logistic", 0.3, all_features
        ),
        "Reduced 50 - Logistic C=0.1": make_pipeline(
            "logistic", 0.1, reduced_features
        ),
        "Reduced 50 - Logistic C=0.3": make_pipeline(
            "logistic", 0.3, reduced_features
        ),
        "Reduced 50 - Logistic C=1.0": make_pipeline(
            "logistic", 1.0, reduced_features
        ),
        "Reduced 50 - Extra Trees": make_pipeline(
            "extra_trees", selected_features=reduced_features
        ),
        "Reduced 50 - Random Forest": make_pipeline(
            "random_forest", selected_features=reduced_features
        ),
    }

    candidate_features = {
        "Full 62 - Logistic C=0.3": all_features,
        "Reduced 50 - Logistic C=0.1": reduced_features,
        "Reduced 50 - Logistic C=0.3": reduced_features,
        "Reduced 50 - Logistic C=1.0": reduced_features,
        "Reduced 50 - Extra Trees": reduced_features,
        "Reduced 50 - Random Forest": reduced_features,
    }

    return candidates, candidate_features


# ============================================================
# PROBABILITY ALIGNMENT AND RECORDING-LEVEL METRICS
# ============================================================

def aligned_predict_proba(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    class_order = np.array(sorted(CLASS_NAMES))
    raw_probabilities = model.predict_proba(X)
    model_classes = model.named_steps["classifier"].classes_

    probabilities = np.zeros((len(X), len(class_order)), dtype=float)
    for source_index, label in enumerate(model_classes):
        target_index = int(np.where(class_order == int(label))[0][0])
        probabilities[:, target_index] = raw_probabilities[:, source_index]

    return probabilities


def aggregate_recording_predictions(
    rows: pd.DataFrame,
    probabilities: np.ndarray,
) -> pd.DataFrame:
    """Average window probabilities so each original recording gets one vote."""
    class_order = np.array(sorted(CLASS_NAMES))
    temp = rows.reset_index(drop=True).copy()
    temp["_row"] = np.arange(len(temp))
    output = []

    for file_id, group in temp.groupby("file", sort=True):
        indices = group["_row"].to_numpy(dtype=int)
        mean_probabilities = probabilities[indices].mean(axis=0)
        prediction = int(class_order[np.argmax(mean_probabilities)])
        actual = int(group["label"].iloc[0])

        record = {
            "file": str(file_id),
            "source": str(group["split"].iloc[0]),
            "actual_class": CLASS_NAMES[actual],
            "actual_label": actual,
            "predicted_class": CLASS_NAMES[prediction],
            "predicted_label": prediction,
            "windows": int(len(group)),
            "correct": bool(prediction == actual),
        }

        for index, label in enumerate(class_order):
            key = CLASS_NAMES[int(label)].lower().replace(" ", "_")
            record[f"probability_{key}"] = float(mean_probabilities[index])

        output.append(record)

    return pd.DataFrame(output)


def metric_dict(actual, predicted) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "macro_f1": float(
            f1_score(
                actual,
                predicted,
                labels=list(CLASS_NAMES),
                average="macro",
                zero_division=0,
            )
        ),
    }


def select_best_from_comparison(comparison: pd.DataFrame) -> str:
    """Apply the same deterministic ranking used in inner and full-data CV."""
    ordered = comparison.sort_values(
        by=[
            "recording_macro_f1",
            "recording_balanced_accuracy",
            "recording_accuracy",
            "window_macro_f1",
            "features",
        ],
        ascending=[False, False, False, False, True],
        kind="stable",
    ).reset_index(drop=True)

    return str(ordered.iloc[0]["model"])


# ============================================================
# NESTED LEAVE-ONE-RECORDING-OUT VALIDATION
# ============================================================

def nested_leave_one_recording_out(
    X: pd.DataFrame,
    rows: pd.DataFrame,
    all_features: list[str],
) -> dict:
    """Evaluate the complete six-candidate selection procedure using nested CV.

    Outer loop:
        Holds out one complete recording.

    Inner loop:
        Uses leave-one-recording-out CV on the remaining recordings to select
        the best candidate using recording-level metrics.

    The selected candidate is refitted on all outer-training recordings and
    evaluated on the outer held-out recording.
    """
    print("\n" + "=" * 76)
    print("NESTED LEAVE-ONE-RECORDING-OUT VALIDATION")
    print("=" * 76)

    rows = rows.reset_index(drop=True).copy()
    X = X.reset_index(drop=True).copy()

    if len(rows) != len(X):
        raise ValueError("Feature rows and metadata rows have different lengths.")

    validate_recording_labels(rows)
    validate_class_coverage(rows, "Nested model-selection dataset")

    y = rows["label"].to_numpy(dtype=int)
    groups = rows["file"].astype(str).to_numpy()
    class_order = np.array(sorted(CLASS_NAMES))

    recording_counts = rows.groupby("label")["file"].nunique()
    if (recording_counts < 2).any():
        raise ValueError(
            "Nested leave-one-recording-out validation requires at least two "
            "recordings per class. Recording counts by label:\n"
            f"{recording_counts.to_string()}"
        )

    candidates, candidate_features = create_candidates(all_features)
    outer_splitter = LeaveOneGroupOut()

    outer_oof_probabilities = np.full(
        (len(rows), len(class_order)),
        np.nan,
        dtype=float,
    )

    outer_fold_summaries = []
    inner_candidate_summaries = []

    number_of_outer_recordings = rows["file"].nunique()
    print(f"Outer recordings: {number_of_outer_recordings}")
    print(f"Candidate models: {len(candidates)}")
    print(
        "Each outer fold performs inner leave-one-recording-out model selection."
    )

    for outer_fold, (outer_train_indices, outer_holdout_indices) in enumerate(
        outer_splitter.split(X, y, groups),
        start=1,
    ):
        outer_train_rows = rows.iloc[outer_train_indices].reset_index(drop=True)
        X_outer_train = X.iloc[outer_train_indices].reset_index(drop=True)
        y_outer_train = outer_train_rows["label"].to_numpy(dtype=int)
        outer_train_groups = outer_train_rows["file"].astype(str).to_numpy()

        heldout_files = (
            rows.iloc[outer_holdout_indices]["file"].astype(str).unique()
        )
        if len(heldout_files) != 1:
            raise RuntimeError(
                "An outer fold must hold out exactly one complete recording."
            )

        heldout_file = str(heldout_files[0])
        heldout_class = str(
            rows.iloc[outer_holdout_indices]["class"].iloc[0]
        )

        validate_class_coverage(
            outer_train_rows,
            f"Outer training fold {outer_fold}",
        )

        print("\n" + "-" * 76)
        print(
            f"OUTER FOLD {outer_fold:02d}/{number_of_outer_recordings:02d}: "
            f"holding out recording {heldout_file} ({heldout_class})"
        )
        print("-" * 76)

        # ----------------------------------------------------
        # INNER LOOP: SELECT A MODEL USING OUTER TRAINING DATA ONLY
        # ----------------------------------------------------
        inner_splitter = LeaveOneGroupOut()
        inner_results = []

        for model_name, base_model in candidates.items():
            inner_oof_probabilities = np.full(
                (len(outer_train_rows), len(class_order)),
                np.nan,
                dtype=float,
            )

            for inner_train_indices, inner_validation_indices in inner_splitter.split(
                X_outer_train,
                y_outer_train,
                outer_train_groups,
            ):
                inner_train_rows = outer_train_rows.iloc[inner_train_indices]
                validate_class_coverage(
                    inner_train_rows,
                    f"Inner training fold for outer recording {heldout_file}",
                )

                inner_model = clone(base_model)
                sample_weights = make_recording_balanced_weights(inner_train_rows)

                inner_model.fit(
                    X_outer_train.iloc[inner_train_indices],
                    y_outer_train[inner_train_indices],
                    classifier__sample_weight=sample_weights,
                )

                inner_oof_probabilities[inner_validation_indices] = (
                    aligned_predict_proba(
                        inner_model,
                        X_outer_train.iloc[inner_validation_indices],
                    )
                )

            if np.isnan(inner_oof_probabilities).any():
                raise RuntimeError(
                    f"Incomplete inner OOF probabilities for {model_name} "
                    f"while holding out recording {heldout_file}."
                )

            inner_recording_predictions = aggregate_recording_predictions(
                outer_train_rows,
                inner_oof_probabilities,
            )

            inner_recording_metrics = metric_dict(
                inner_recording_predictions["actual_label"],
                inner_recording_predictions["predicted_label"],
            )

            inner_window_predictions = class_order[
                np.argmax(inner_oof_probabilities, axis=1)
            ]
            inner_window_metrics = metric_dict(
                y_outer_train,
                inner_window_predictions,
            )

            inner_results.append({
                "model": model_name,
                "features": int(len(candidate_features[model_name])),
                "recording_accuracy": inner_recording_metrics["accuracy"],
                "recording_balanced_accuracy": (
                    inner_recording_metrics["balanced_accuracy"]
                ),
                "recording_macro_f1": inner_recording_metrics["macro_f1"],
                "window_accuracy": inner_window_metrics["accuracy"],
                "window_balanced_accuracy": (
                    inner_window_metrics["balanced_accuracy"]
                ),
                "window_macro_f1": inner_window_metrics["macro_f1"],
            })

        inner_comparison = pd.DataFrame(inner_results).sort_values(
            by=[
                "recording_macro_f1",
                "recording_balanced_accuracy",
                "recording_accuracy",
                "window_macro_f1",
                "features",
            ],
            ascending=[False, False, False, False, True],
            kind="stable",
        ).reset_index(drop=True)

        selected_model_name = str(inner_comparison.iloc[0]["model"])
        selected_model_scores = inner_comparison.iloc[0]

        saved_inner_comparison = inner_comparison.copy()
        saved_inner_comparison.insert(0, "outer_fold", outer_fold)
        saved_inner_comparison.insert(1, "outer_heldout_file", heldout_file)
        inner_candidate_summaries.append(saved_inner_comparison)

        print("\nInner candidate comparison:")
        print(inner_comparison.to_string(index=False))
        print(f"\nSelected candidate: {selected_model_name}")

        # ----------------------------------------------------
        # REFIT SELECTED MODEL ON ALL OUTER TRAINING RECORDINGS
        # ----------------------------------------------------
        outer_model = clone(candidates[selected_model_name])
        outer_sample_weights = make_recording_balanced_weights(outer_train_rows)

        outer_model.fit(
            X_outer_train,
            y_outer_train,
            classifier__sample_weight=outer_sample_weights,
        )

        # ----------------------------------------------------
        # PREDICT THE COMPLETELY HELD-OUT RECORDING
        # ----------------------------------------------------
        X_outer_holdout = X.iloc[outer_holdout_indices]
        heldout_probabilities = aligned_predict_proba(
            outer_model,
            X_outer_holdout,
        )
        outer_oof_probabilities[outer_holdout_indices] = heldout_probabilities

        outer_fold_summaries.append({
            "outer_fold": int(outer_fold),
            "heldout_file": heldout_file,
            "actual_class": heldout_class,
            "selected_model": selected_model_name,
            "inner_recording_accuracy": float(
                selected_model_scores["recording_accuracy"]
            ),
            "inner_recording_balanced_accuracy": float(
                selected_model_scores["recording_balanced_accuracy"]
            ),
            "inner_recording_macro_f1": float(
                selected_model_scores["recording_macro_f1"]
            ),
            "inner_window_macro_f1": float(
                selected_model_scores["window_macro_f1"]
            ),
            "heldout_windows": int(len(outer_holdout_indices)),
        })

        print(
            f"\nOuter fold completed: {heldout_file} "
            f"({len(outer_holdout_indices)} windows)"
        )

    # ========================================================
    # AGGREGATE NESTED OUT-OF-FOLD PREDICTIONS
    # ========================================================
    if np.isnan(outer_oof_probabilities).any():
        raise RuntimeError(
            "Nested CV did not generate predictions for every window."
        )

    window_predictions = class_order[
        np.argmax(outer_oof_probabilities, axis=1)
    ]

    window_output = rows[
        ["file", "class", "label", "split", "window_index"]
    ].copy()
    window_output["predicted_label"] = window_predictions
    window_output["predicted_class"] = [
        CLASS_NAMES[int(value)] for value in window_predictions
    ]
    window_output["correct"] = (
        window_output["label"].to_numpy() == window_predictions
    )

    for index, label in enumerate(class_order):
        key = CLASS_NAMES[int(label)].lower().replace(" ", "_")
        window_output[f"probability_{key}"] = outer_oof_probabilities[:, index]

    recording_output = aggregate_recording_predictions(
        rows,
        outer_oof_probabilities,
    )

    fold_summary = pd.DataFrame(outer_fold_summaries)
    recording_output = recording_output.merge(
        fold_summary[[
            "heldout_file",
            "outer_fold",
            "selected_model",
            "inner_recording_macro_f1",
            "inner_recording_balanced_accuracy",
        ]],
        left_on="file",
        right_on="heldout_file",
        how="left",
        validate="one_to_one",
    ).drop(columns=["heldout_file"])

    selected_model_by_file = fold_summary.set_index("heldout_file")[
        "selected_model"
    ]
    window_output["selected_model"] = window_output["file"].map(
        selected_model_by_file
    )

    if recording_output["selected_model"].isna().any():
        raise RuntimeError(
            "A recording is missing its outer-fold selected model."
        )

    # ========================================================
    # NESTED CV METRICS
    # ========================================================
    recording_metrics = metric_dict(
        recording_output["actual_label"],
        recording_output["predicted_label"],
    )
    window_metrics = metric_dict(
        rows["label"].to_numpy(dtype=int),
        window_predictions,
    )

    recording_confusion = confusion_matrix(
        recording_output["actual_label"],
        recording_output["predicted_label"],
        labels=list(CLASS_NAMES),
    )

    recording_report = classification_report(
        recording_output["actual_label"],
        recording_output["predicted_label"],
        labels=list(CLASS_NAMES),
        target_names=list(CLASS_NAMES.values()),
        output_dict=True,
        zero_division=0,
    )

    print("\n" + "=" * 76)
    print("NESTED CROSS-VALIDATION RESULTS")
    print("=" * 76)

    print("\nRecording-level metrics:")
    print(f"  Accuracy:          {recording_metrics['accuracy']:.4f}")
    print(
        "  Balanced accuracy: "
        f"{recording_metrics['balanced_accuracy']:.4f}"
    )
    print(f"  Macro F1:           {recording_metrics['macro_f1']:.4f}")

    print("\nWindow-level metrics (secondary; windows overlap):")
    print(f"  Accuracy:          {window_metrics['accuracy']:.4f}")
    print(
        "  Balanced accuracy: "
        f"{window_metrics['balanced_accuracy']:.4f}"
    )
    print(f"  Macro F1:           {window_metrics['macro_f1']:.4f}")

    print("\nNested recording-level classification report:")
    print(classification_report(
        recording_output["actual_label"],
        recording_output["predicted_label"],
        labels=list(CLASS_NAMES),
        target_names=list(CLASS_NAMES.values()),
        zero_division=0,
    ))

    print("\nNested recording-level confusion matrix:")
    print(pd.DataFrame(
        recording_confusion,
        index=list(CLASS_NAMES.values()),
        columns=list(CLASS_NAMES.values()),
    ))

    print("\nModel selected in each outer fold:")
    print(fold_summary[[
        "heldout_file",
        "actual_class",
        "selected_model",
    ]].to_string(index=False))

    # ========================================================
    # SAVE NESTED VALIDATION OUTPUTS
    # ========================================================
    window_output.to_csv(
        MODEL_DIR / "transfer_oof_window_predictions.csv",
        index=False,
    )
    recording_output.to_csv(
        MODEL_DIR / "transfer_oof_recording_predictions.csv",
        index=False,
    )
    recording_output.query("source == 'external'").to_csv(
        MODEL_DIR / "external_recording_cv_predictions.csv",
        index=False,
    )
    fold_summary.to_csv(
        MODEL_DIR / "nested_cv_fold_model_selection.csv",
        index=False,
    )
    pd.concat(inner_candidate_summaries, ignore_index=True).to_csv(
        MODEL_DIR / "nested_cv_inner_candidate_comparison.csv",
        index=False,
    )

    selected_model_frequency = {
        str(name): int(count)
        for name, count in fold_summary["selected_model"].value_counts().items()
    }

    metrics = {
        "validation_method": "nested leave-one-recording-out cross-validation",
        "outer_cv": "LeaveOneGroupOut grouped by recording",
        "inner_cv": "LeaveOneGroupOut grouped by recording",
        "outer_recordings": int(rows["file"].nunique()),
        "candidate_models": list(candidates.keys()),
        "recording_metrics": recording_metrics,
        "window_metrics": window_metrics,
        "recording_classification_report": recording_report,
        "recording_confusion_matrix": recording_confusion.tolist(),
        "outer_fold_selected_models": fold_summary.to_dict(orient="records"),
        "selected_model_frequency": selected_model_frequency,
        "note": (
            "Each outer recording is excluded from both model fitting and inner "
            "model selection for its outer fold. These metrics evaluate the "
            "nested selection procedure, not the final model refitted on all "
            "model-selection recordings. Earlier human-guided feature choices "
            "are not undone by nested cross-validation."
        ),
    }

    with open(
        MODEL_DIR / "transfer_nested_cv_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\nSaved nested validation outputs:")
    for filename in [
        "transfer_oof_window_predictions.csv",
        "transfer_oof_recording_predictions.csv",
        "external_recording_cv_predictions.csv",
        "nested_cv_fold_model_selection.csv",
        "nested_cv_inner_candidate_comparison.csv",
        "transfer_nested_cv_metrics.json",
    ]:
        print(f"  {MODEL_DIR / filename}")

    return metrics


# ============================================================
# NON-NESTED FULL-DATA MODEL SELECTION FOR FINAL MODEL FIT
# ============================================================

def select_model(
    X: pd.DataFrame,
    rows: pd.DataFrame,
    all_features: list[str],
):
    """Select the final deployable candidate using all 16 model rows.

    These full-data candidate OOF results are useful for choosing the final
    fitted model, but are not the unbiased nested-CV performance estimate.
    They are saved under candidate_selection filenames to keep that distinction
    explicit.
    """
    print("\n" + "=" * 76)
    print("FULL-DATA MODEL SELECTION FOR FINAL MODEL")
    print("=" * 76)
    print(
        "This step selects the final candidate using all model-selection "
        "recordings. Use the nested CV outputs for performance estimation."
    )

    rows = rows.reset_index(drop=True).copy()
    X = X.reset_index(drop=True).copy()

    candidates, candidate_features = create_candidates(all_features)
    y = rows["label"].to_numpy(dtype=int)
    groups = rows["file"].astype(str).to_numpy()
    splitter = LeaveOneGroupOut()
    class_order = np.array(sorted(CLASS_NAMES))

    group_summary = (
        rows.groupby(["file", "class"], observed=False)
        .size()
        .reset_index(name="windows")
    )
    print(f"\nIndependent recordings in model selection: {rows['file'].nunique()}")
    print(group_summary.to_string(index=False))

    results = []
    predictions_by_model = {}

    for name, base_model in candidates.items():
        print(f"\nEvaluating {name}...")
        oof_probabilities = np.full(
            (len(rows), len(class_order)),
            np.nan,
            dtype=float,
        )

        for fold_number, (train_indices, heldout_indices) in enumerate(
            splitter.split(X, y, groups),
            start=1,
        ):
            fold_train_rows = rows.iloc[train_indices]
            validate_class_coverage(
                fold_train_rows,
                f"Full-data candidate CV fold {fold_number}",
            )

            fold_model = clone(base_model)
            sample_weights = make_recording_balanced_weights(fold_train_rows)
            fold_model.fit(
                X.iloc[train_indices],
                y[train_indices],
                classifier__sample_weight=sample_weights,
            )

            oof_probabilities[heldout_indices] = aligned_predict_proba(
                fold_model,
                X.iloc[heldout_indices],
            )

            heldout_files = rows.iloc[heldout_indices]["file"].astype(str).unique()
            if len(heldout_files) != 1:
                raise RuntimeError(
                    "A full-data leave-one-recording-out fold held out multiple files."
                )
            print(
                f"  Fold {fold_number:02d}: held out {heldout_files[0]}, "
                f"{len(heldout_indices)} windows"
            )

        if np.isnan(oof_probabilities).any():
            raise RuntimeError(f"Incomplete OOF probabilities for {name}.")

        window_predictions = class_order[np.argmax(oof_probabilities, axis=1)]
        recording_predictions = aggregate_recording_predictions(
            rows,
            oof_probabilities,
        )

        recording_metrics = metric_dict(
            recording_predictions["actual_label"],
            recording_predictions["predicted_label"],
        )
        window_metrics = metric_dict(y, window_predictions)

        results.append({
            "model": name,
            "features": int(len(candidate_features[name])),
            "recording_accuracy": recording_metrics["accuracy"],
            "recording_balanced_accuracy": recording_metrics["balanced_accuracy"],
            "recording_macro_f1": recording_metrics["macro_f1"],
            "window_accuracy": window_metrics["accuracy"],
            "window_balanced_accuracy": window_metrics["balanced_accuracy"],
            "window_macro_f1": window_metrics["macro_f1"],
        })

        window_output = rows[
            ["file", "class", "label", "split", "window_index"]
        ].copy()
        window_output["predicted_label"] = window_predictions
        window_output["predicted_class"] = [
            CLASS_NAMES[int(value)] for value in window_predictions
        ]
        window_output["correct"] = (
            window_output["label"].to_numpy() == window_predictions
        )

        for index, label in enumerate(class_order):
            key = CLASS_NAMES[int(label)].lower().replace(" ", "_")
            window_output[f"probability_{key}"] = oof_probabilities[:, index]

        predictions_by_model[name] = {
            "windows": window_output,
            "recordings": recording_predictions,
        }

        external_records = recording_predictions[
            recording_predictions["source"] == "external"
        ]
        print(
            f"  Recording CV: accuracy={recording_metrics['accuracy']:.3f}, "
            f"macro F1={recording_metrics['macro_f1']:.3f}"
        )
        print(
            "  External candidate-selection predictions: "
            + ", ".join(
                f"{row.file}={row.predicted_class} "
                f"({'correct' if row.correct else 'wrong'})"
                for row in external_records.itertuples()
            )
        )

    comparison = pd.DataFrame(results).sort_values(
        by=[
            "recording_macro_f1",
            "recording_balanced_accuracy",
            "recording_accuracy",
            "window_macro_f1",
            "features",
        ],
        ascending=[False, False, False, False, True],
        kind="stable",
    ).reset_index(drop=True)

    best_name = str(comparison.iloc[0]["model"])
    best_predictions = predictions_by_model[best_name]

    comparison.to_csv(
        MODEL_DIR / "transfer_candidate_selection_comparison.csv",
        index=False,
    )
    best_predictions["windows"].to_csv(
        MODEL_DIR / "transfer_candidate_selection_oof_window_predictions.csv",
        index=False,
    )
    best_predictions["recordings"].to_csv(
        MODEL_DIR / "transfer_candidate_selection_oof_recording_predictions.csv",
        index=False,
    )
    best_predictions["recordings"].query(
        "source == 'external'"
    ).to_csv(
        MODEL_DIR / "external_recording_candidate_selection_predictions.csv",
        index=False,
    )

    print("\n" + "=" * 76)
    print("FULL-DATA CANDIDATE COMPARISON")
    print("=" * 76)
    print(comparison.to_string(index=False))
    print(f"\nSelected final model: {best_name}")

    return (
        best_name,
        comparison,
        best_predictions["recordings"],
        candidate_features[best_name],
    )


# ============================================================
# FINAL TRAINING AND ORIGINAL TEST EVALUATION
# ============================================================

def save_feature_importance(
    model: Pipeline,
    selected_features: list[str],
) -> None:
    classifier = model.named_steps["classifier"]
    values = None
    importance_type = None

    if hasattr(classifier, "feature_importances_"):
        values = classifier.feature_importances_
        importance_type = "tree impurity importance"
    elif hasattr(classifier, "coef_"):
        values = np.mean(np.abs(np.asarray(classifier.coef_)), axis=0)
        importance_type = "mean absolute transformed-space coefficient"

    if values is None or len(values) != len(selected_features):
        print("\nFeature importance is unavailable for this selected model.")
        return

    importance = pd.DataFrame({
        "feature": selected_features,
        "importance": values,
        "importance_type": importance_type,
    }).sort_values("importance", ascending=False)

    importance.to_csv(MODEL_DIR / "feature_importance.csv", index=False)
    print("\nTop 20 feature weights:")
    print(importance.head(20).to_string(index=False))


def final_fit_and_test(
    best_name: str,
    selected_features: list[str],
    X_train: pd.DataFrame,
    train_rows: pd.DataFrame,
    X_test: pd.DataFrame,
    test_rows: pd.DataFrame,
    X_external: pd.DataFrame,
    external_rows: pd.DataFrame,
    all_features: list[str],
    comparison: pd.DataFrame,
) -> None:
    candidates, _ = create_candidates(all_features)
    final_model = clone(candidates[best_name])
    sample_weights = make_recording_balanced_weights(train_rows)

    print("\n" + "=" * 76)
    print("FINAL MODEL FIT")
    print("=" * 76)
    print(f"Training recordings: {train_rows['file'].nunique()}")
    print(f"Training windows: {len(train_rows):,}")
    print(f"Selected input features: {len(selected_features)}")

    final_model.fit(
        X_train,
        train_rows["label"].to_numpy(dtype=int),
        classifier__sample_weight=sample_weights,
    )

    # Original test recordings are never included in fitting or model selection.
    test_probabilities = aligned_predict_proba(final_model, X_test)
    class_order = np.array(sorted(CLASS_NAMES))
    test_window_predictions = class_order[np.argmax(test_probabilities, axis=1)]

    window_metrics = metric_dict(
        test_rows["label"].to_numpy(dtype=int),
        test_window_predictions,
    )
    test_recording_predictions = aggregate_recording_predictions(
        test_rows,
        test_probabilities,
    )
    recording_metrics = metric_dict(
        test_recording_predictions["actual_label"],
        test_recording_predictions["predicted_label"],
    )

    print("\nOriginal held-out test set:")
    print(f"  Window accuracy:          {window_metrics['accuracy']:.4f}")
    print(
        f"  Window balanced accuracy: "
        f"{window_metrics['balanced_accuracy']:.4f}"
    )
    print(f"  Window macro F1:          {window_metrics['macro_f1']:.4f}")
    print(f"  Recording accuracy:       {recording_metrics['accuracy']:.4f}")
    print(
        f"  Recording balanced acc.:  "
        f"{recording_metrics['balanced_accuracy']:.4f}"
    )
    print(f"  Recording macro F1:       {recording_metrics['macro_f1']:.4f}")

    print("\nOriginal test recording predictions:")
    print(test_recording_predictions.to_string(index=False))

    print("\nOriginal test window classification report:")
    print(classification_report(
        test_rows["label"],
        test_window_predictions,
        labels=list(CLASS_NAMES),
        target_names=list(CLASS_NAMES.values()),
        zero_division=0,
    ))

    # Keep feature_columns.json at all 62 extractor columns because
    # predict_mat.py expects the full original feature schema. The model's
    # internal ColumnTransformer selects its chosen 50 or 62 columns.
    joblib.dump(final_model, MODEL_DIR / "best_bearing_model.joblib")

    with open(
        MODEL_DIR / "feature_columns.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(all_features, file, indent=4)

    with open(
        MODEL_DIR / "model_feature_columns.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(selected_features, file, indent=4)

    test_window_output = test_rows[
        ["class", "label", "file", "rpm", "window_index"]
    ].reset_index(drop=True).copy()
    test_window_output["predicted_label"] = test_window_predictions
    test_window_output["predicted_class"] = [
        CLASS_NAMES[int(value)] for value in test_window_predictions
    ]
    test_window_output["correct"] = (
        test_window_output["label"].to_numpy() == test_window_predictions
    )

    for index, label in enumerate(class_order):
        key = CLASS_NAMES[int(label)].lower().replace(" ", "_")
        test_window_output[f"probability_{key}"] = test_probabilities[:, index]

    test_window_output.to_csv(
        MODEL_DIR / "test_predictions.csv",
        index=False,
    )
    test_recording_predictions.to_csv(
        MODEL_DIR / "test_recording_predictions.csv",
        index=False,
    )

    window_confusion = confusion_matrix(
        test_rows["label"],
        test_window_predictions,
        labels=list(CLASS_NAMES),
    )
    recording_confusion = confusion_matrix(
        test_recording_predictions["actual_label"],
        test_recording_predictions["predicted_label"],
        labels=list(CLASS_NAMES),
    )
    names = list(CLASS_NAMES.values())

    pd.DataFrame(
        window_confusion,
        index=names,
        columns=names,
    ).to_csv(MODEL_DIR / "test_confusion_matrix_windows.csv")

    pd.DataFrame(
        recording_confusion,
        index=names,
        columns=names,
    ).to_csv(MODEL_DIR / "test_confusion_matrix_recordings.csv")

    # External post-fit predictions are in-sample diagnostics because the four
    # labelled external recordings were included in the final training data.
    external_probabilities = aligned_predict_proba(final_model, X_external)
    external_recordings_fit = aggregate_recording_predictions(
        external_rows.reset_index(drop=True),
        external_probabilities,
    )
    external_recordings_fit.to_csv(
        MODEL_DIR / "external_recording_training_fit_predictions.csv",
        index=False,
    )

    print("\nExternal recordings after supervised transfer fit (in-sample):")
    print(external_recordings_fit.to_string(index=False))

    metrics = {
        "selected_model": best_name,
        "training_method": (
            "recording-balanced supervised transfer using existing labelled "
            "external recordings"
        ),
        "model_selection": (
            "full-data leave-one-recording-out candidate selection; nested "
            "leave-one-recording-out results are saved separately"
        ),
        "external_recordings_used_for_training": EXTERNAL_RECORDINGS,
        "original_test_recordings_untouched": sorted(
            test_rows["file"].astype(str).unique().tolist()
        ),
        "original_feature_count": int(len(all_features)),
        "selected_model_feature_count": int(len(selected_features)),
        "selected_model_features": selected_features,
        "window_test_metrics": window_metrics,
        "recording_test_metrics": recording_metrics,
        "test_recording_predictions": test_recording_predictions.to_dict(
            orient="records"
        ),
        "full_data_candidate_comparison": comparison.to_dict(orient="records"),
        "warning": (
            "External training-fit predictions are in-sample. Use "
            "transfer_nested_cv_metrics.json and the nested outer-fold "
            "recording predictions to evaluate the model-selection procedure. "
            "The original test recordings were not used for fitting or selection."
        ),
    }

    with open(
        MODEL_DIR / "test_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=4)

    save_feature_importance(final_model, selected_features)

    print("\nSaved model and evaluation files in:", MODEL_DIR)
    for filename in [
        "best_bearing_model.joblib",
        "feature_columns.json",
        "model_feature_columns.json",
        "feature_importance.csv",
        "transfer_candidate_selection_comparison.csv",
        "transfer_candidate_selection_oof_window_predictions.csv",
        "transfer_candidate_selection_oof_recording_predictions.csv",
        "external_recording_candidate_selection_predictions.csv",
        "transfer_oof_window_predictions.csv",
        "transfer_oof_recording_predictions.csv",
        "external_recording_cv_predictions.csv",
        "nested_cv_fold_model_selection.csv",
        "nested_cv_inner_candidate_comparison.csv",
        "transfer_nested_cv_metrics.json",
        "test_predictions.csv",
        "test_recording_predictions.csv",
        "test_confusion_matrix_windows.csv",
        "test_confusion_matrix_recordings.csv",
        "external_recording_training_fit_predictions.csv",
        "test_metrics.json",
    ]:
        print(f"  {MODEL_DIR / filename}")


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    print("\n" + "=" * 76)
    print("BEARING MODEL - NESTED CV + SUPERVISED TRANSFER TRAINING")
    print("=" * 76)

    original, all_features = load_original_data()
    validate_recording_labels(original)

    original_train_val = original[
        original["split"].isin(["train", "val"])
    ].copy()
    original_test = original[original["split"] == "test"].copy()

    external = load_external_recordings(all_features)
    validate_recording_labels(external)

    # Original test recordings are deliberately excluded from all fitting,
    # inner model selection, and outer nested cross-validation.
    model_rows = pd.concat(
        [original_train_val, external],
        ignore_index=True,
    )
    model_rows["file"] = model_rows["file"].astype(str)

    test_rows = original_test.reset_index(drop=True).copy()
    test_rows["file"] = test_rows["file"].astype(str)
    external_rows = external.reset_index(drop=True).copy()

    validate_recording_labels(model_rows)
    validate_class_coverage(model_rows, "Combined model-selection dataset")

    recording_counts = model_rows.groupby("class")["file"].nunique()
    if (recording_counts < 2).any():
        raise ValueError(
            "Leave-one-recording-out validation requires at least two "
            "independent recordings per class. Found:\n"
            f"{recording_counts.to_string()}"
        )

    X_model = prepare_features(model_rows, all_features).reset_index(drop=True)
    X_test = prepare_features(test_rows, all_features).reset_index(drop=True)
    X_external = prepare_features(external_rows, all_features).reset_index(drop=True)

    model_rows = model_rows.reset_index(drop=True)

    print("\nDataset summary:")
    print(
        "  Original train + validation recordings: "
        f"{original_train_val['file'].nunique()}"
    )
    print(f"  External labelled recordings: {external_rows['file'].nunique()}")
    print(f"  Total model-selection recordings: {model_rows['file'].nunique()}")
    print(f"  Model-selection windows: {len(model_rows):,}")
    print(f"  Original untouched test recordings: {test_rows['file'].nunique()}")
    print(f"  Original untouched test windows: {len(test_rows):,}")
    print("\nRecording counts by class:")
    print(model_rows.groupby("class")["file"].nunique().to_string())

    # Step 1: Nested CV evaluates the complete candidate-selection procedure.
    # Its outer predictions are the primary performance estimate.
    nested_leave_one_recording_out(
        X_model,
        model_rows,
        all_features,
    )

    # Step 2: Select a final candidate using all 16 model-selection recordings.
    # This step is for constructing the final deployable model, not estimating
    # unbiased performance. Its outputs use candidate_selection filenames.
    best_name, comparison, _, selected_features = select_model(
        X_model,
        model_rows,
        all_features,
    )

    # Step 3: Fit the chosen final model on all model-selection recordings and
    # evaluate once on the four original test recordings that remained unused.
    final_fit_and_test(
        best_name,
        selected_features,
        X_model,
        model_rows,
        X_test,
        test_rows,
        X_external,
        external_rows,
        all_features,
        comparison,
    )

    print("\n" + "=" * 76)
    print("TRAINING AND NESTED VALIDATION COMPLETED")
    print("=" * 76)


if __name__ == "__main__":
    main()
