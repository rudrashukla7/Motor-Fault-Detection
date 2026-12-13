
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data" / "processed" / "features" / "all_features.csv"
OUTPUT_FILE = ROOT / "models" / "recording_feature_diagnostics.csv"

# Correctly classified references and misclassified recordings
RECORDINGS = [
    "105", "106", "107",       # Original Inner Race
    "171", "210",              # External Inner Race
    "130", "131", "132",       # Original Outer Race
    "198",                     # External Outer Race
    "118", "119", "120",       # Original Ball
    "185",                     # External Ball
]

FAULT_FAMILIES = ["ftf", "bpfo", "bpfi", "bsf"]

BAND_FEATURES = [
    "envelope_band_power_0_50",
    "envelope_band_power_50_100",
    "envelope_band_power_100_200",
    "envelope_band_power_200_500",
    "envelope_band_power_500_1000",
]

GENERAL_FEATURES = [
    "rms",
    "kurtosis",
    "crest_factor",
    "envelope_rms",
    "envelope_kurtosis",
    "envelope_crest_factor",
    "envelope_dominant_frequency",
    "envelope_spectral_centroid",
    "envelope_spectral_entropy",
]

# Load the extracted features
df = pd.read_csv(INPUT_FILE, dtype={"file": str})
df["file"] = df["file"].str.strip()

available = sorted(df["file"].unique())

print("\nAvailable recording IDs:")
print(", ".join(available))

selected = df[df["file"].isin(RECORDINGS)].copy()

found = sorted(selected["file"].unique())
missing = sorted(set(RECORDINGS) - set(found))

if missing:
    print("\nWARNING: These recordings were not found in all_features.csv:")
    print(", ".join(missing))

if selected.empty:
    raise SystemExit("None of the requested recordings were found.")

# Convert feature columns to numeric
feature_columns = [
    c for c in selected.columns
    if c not in {"class", "label", "file", "split", "rpm",
                 "window_index", "start_sample", "end_sample"}
]

for column in feature_columns:
    selected[column] = pd.to_numeric(selected[column], errors="coerce")

# Aggregate features by recording using medians
records = []

for file_id, group in selected.groupby("file", sort=True):
    row = {
        "file": file_id,
        "class": group["class"].iloc[0],
        "rpm": group["rpm"].median(),
        "windows": len(group),
    }

    # Individual feature medians
    for column in feature_columns:
        row[column] = group[column].median()

    # Sum the harmonic amplitudes within each window first,
    # then take the median across windows.
    for family in FAULT_FAMILIES:
        harmonics = [
            c for c in group.columns
            if c.startswith(f"{family}_harmonic_")
        ]

        if harmonics:
            row[f"{family}_harmonic_sum"] = (
                group[harmonics].sum(axis=1).median()
            )

    records.append(row)

result = pd.DataFrame(records)

# Put the most useful diagnostic columns first
summary_columns = [
    "file", "class", "rpm", "windows",
    "ftf_harmonic_sum",
    "bpfo_harmonic_sum",
    "bpfi_harmonic_sum",
    "bsf_harmonic_sum",
    *BAND_FEATURES,
    *GENERAL_FEATURES,
]

summary_columns = [
    c for c in summary_columns if c in result.columns
]

summary = result[summary_columns].copy()

# Save the full per-recording feature medians
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 100)
print("PER-RECORDING FEATURE SUMMARY")
print("=" * 100)

print(summary.round(6).to_string(index=False))

print("\n" + "=" * 100)
print("INDIVIDUAL FAULT-FREQUENCY HARMONICS")
print("=" * 100)

harmonic_columns = [
    c for c in result.columns
    if any(c.startswith(f"{family}_harmonic_")
           for family in FAULT_FAMILIES)
]

harmonic_summary = result[
    ["file", "class", "rpm", *harmonic_columns]
]

print(harmonic_summary.round(8).to_string(index=False))

print(f"\nFull diagnostic data saved to: {OUTPUT_FILE}")
