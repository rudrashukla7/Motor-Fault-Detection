
import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]

EXTERNAL_DIR = ROOT_DIR / "data" / "external" / "cwru"
RESULTS_DIR = ROOT_DIR / "data" / "external" / "results"

PREDICTION_SCRIPT = ROOT_DIR / "src" / "predict_mat.py"

# Add known labels here if you want the script to calculate accuracy.
# Files without a specified label will still be classified normally.
ACTUAL_CLASSES = {
    "210.mat": "Inner Race",
    "171.mat": "Inner Race",
    "185.mat": "Ball",
    "223.mat": "Ball",
    "198.mat": "Outer Race",
    "234.mat": "Outer Race",
    "237.mat": "Outer Race",
}

CLASS_NAMES = ["Normal", "Inner Race", "Ball", "Outer Race"]


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    mat_files = sorted(EXTERNAL_DIR.glob("*.mat"))

    if not mat_files:
        print(f"No .mat files found in: {EXTERNAL_DIR}")
        return

    if not PREDICTION_SCRIPT.exists():
        print(f"Prediction script not found: {PREDICTION_SCRIPT}")
        return

    print("=" * 65)
    print("BATCH EXTERNAL BEARING FAULT PREDICTION")
    print("=" * 65)

    print(f"\nExternal directory: {EXTERNAL_DIR}")
    print(f"MAT files found: {len(mat_files)}")
    print(f"Results directory: {RESULTS_DIR}")

    recording_results = []
    failures = []

    for index, mat_file in enumerate(mat_files, start=1):
        print("\n" + "=" * 65)
        print(f"FILE {index}/{len(mat_files)}: {mat_file.name}")
        print("=" * 65)

        summary_path = RESULTS_DIR / f"{mat_file.stem}_summary.json"

        # Prevent an old summary from being mistaken for a new result.
        summary_path.unlink(missing_ok=True)

        command = [
            sys.executable,
            str(PREDICTION_SCRIPT),
            str(mat_file),
        ]

        actual_class = ACTUAL_CLASSES.get(mat_file.name)

        if actual_class:
            command.extend(["--actual-class", actual_class])

        try:
            result = subprocess.run(
                command,
                cwd=ROOT_DIR,
                check=False
            )

            if result.returncode != 0:
                failures.append({
                    "file": mat_file.name,
                    "error": f"Prediction script exited with code {result.returncode}"
                })
                print(f"\nFAILED: {mat_file.name}")
                continue

            if not summary_path.exists():
                failures.append({
                    "file": mat_file.name,
                    "error": "Summary JSON was not generated"
                })
                print(f"\nFAILED: Summary file not found for {mat_file.name}")
                continue

            with open(summary_path, "r", encoding="utf-8") as file:
                summary = json.load(file)

            row = {
                "file": summary["file"],
                "rpm": summary["rpm"],
                "windows_analyzed": summary["windows_analyzed"],
                "majority_prediction": summary["majority_prediction"],
                "mean_probability_prediction": summary[
                    "mean_probability_prediction"
                ],
                "actual_class": summary.get("actual_class", ""),
                "window_accuracy": summary.get("window_accuracy", ""),
                "recording_prediction_correct": summary.get(
                    "recording_prediction_correct", ""
                ),
            }

            for class_name in CLASS_NAMES:
                row[f"{class_name.lower().replace(' ', '_')}_windows"] = (
                    summary["prediction_counts"][class_name]
                )

                row[f"{class_name.lower().replace(' ', '_')}_percentage"] = (
                    summary["prediction_percentages"][class_name]
                )

                row[f"mean_probability_{class_name.lower().replace(' ', '_')}"] = (
                    summary["mean_class_probabilities"][class_name]
                )

            recording_results.append(row)

            print(
                f"\nSUCCESS: {mat_file.name} -> "
                f"{summary['majority_prediction']}"
            )

        except Exception as error:
            failures.append({
                "file": mat_file.name,
                "error": str(error)
            })
            print(f"\nFAILED: {mat_file.name}: {error}")

    # Save combined recording-level results.
    if recording_results:
        combined_path = RESULTS_DIR / "all_recordings_summary.csv"

        fieldnames = list(recording_results[0].keys())

        with open(combined_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(recording_results)

        print("\nCombined results saved:")
        print(combined_path)

    # Save failures separately.
    if failures:
        failures_path = RESULTS_DIR / "batch_failures.csv"

        with open(failures_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["file", "error"]
            )
            writer.writeheader()
            writer.writerows(failures)

        print("\nFailed files saved:")
        print(failures_path)

    # Final report.
    print("\n" + "=" * 65)
    print("BATCH PREDICTION COMPLETE")
    print("=" * 65)

    print(f"Total files:       {len(mat_files)}")
    print(f"Successful:        {len(recording_results)}")
    print(f"Failed:            {len(failures)}")

    print("\nRecording-level predictions:")

    for result in recording_results:
        actual = result["actual_class"]

        if actual:
            status = (
                "CORRECT"
                if result["recording_prediction_correct"]
                else "INCORRECT"
            )
            print(
                f"{result['file']:<15} "
                f"{result['majority_prediction']:<15} "
                f"Actual: {actual:<15} {status}"
            )
        else:
            print(
                f"{result['file']:<15} "
                f"{result['majority_prediction']}"
            )


if __name__ == "__main__":
    main()
