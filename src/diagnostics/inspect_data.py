
from pathlib import Path
from scipy.io import loadmat
import numpy as np

# Dataset directory
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "cwru"

# MATLAB file IDs
FILE_IDS = [
    97, 98, 99, 100,
    105, 106, 107, 108,
    118, 119, 120, 121,
    130, 131, 132, 133
]

for file_id in FILE_IDS:
    file_path = DATA_DIR / f"{file_id}.mat"

    print("\n" + "=" * 60)
    print(f"FILE: {file_id}.mat")
    print("=" * 60)

    if not file_path.exists():
        print("File not found!")
        continue

    # Load MATLAB file
    mat_data = loadmat(file_path)

    # Display useful variables
    for key, value in mat_data.items():
        if key.startswith("__"):
            continue

        if isinstance(value, np.ndarray):
            print(
                f"{key}: shape={value.shape}, "
                f"dtype={value.dtype}"
            )

            if key.endswith("RPM"):
                print(f"  RPM value: {value.squeeze()}")

