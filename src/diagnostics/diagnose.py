import sys
import pandas as pd
import src.features.extract_features as fe
import predict_external as pe

# usage: python src/diagnose.py 198.mat "Outer Race" Ball
name, actual, predicted = sys.argv[1:4]

train = pd.read_csv(fe.OUTPUT_DIR / "all_features.csv")
signal, rpm, _ = pe.load_external_recording(pe.EXTERNAL_DIR / name)
ext = pe.extract_external_features(signal, rpm)[fe.FEATURE_COLUMNS].mean()


def z_scores(class_name):
    group = train.loc[train["class"] == class_name, fe.FEATURE_COLUMNS]
    return (ext - group.mean()) / (group.std() + 1e-12)


out = pd.DataFrame({
    "external": ext,
    f"z_vs_{actual}": z_scores(actual),
    f"z_vs_{predicted}": z_scores(predicted),
})
out["gap"] = out.iloc[:, 1].abs() - out.iloc[:, 2].abs()

print(out.sort_values("gap", ascending=False).head(15).to_string())