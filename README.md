# Bearing Fault Detection

A machine learning project for detecting and classifying rolling-element bearing faults using vibration signals from the Case Western Reserve University (CWRU) Bearing Data Center.

The project processes raw vibration recordings, extracts signal-processing and bearing-frequency features, and trains machine learning models to classify bearing conditions. It also evaluates the trained model against additional CWRU recordings that were not used during training.

## Overview

The model classifies bearing conditions into four categories:

- **Normal** – No detected bearing fault.
- **Inner Race** – Fault located on the bearing's inner race.
- **Ball** – Fault located on a rolling element.
- **Outer Race** – Fault located on the bearing's outer race.

The project includes signal preprocessing, feature extraction, model training, external recording-level prediction, and signal analysis tools.

## External Validation Results

The trained model was evaluated against 26 additional CWRU recordings stored separately from the original training and testing datasets.

| Metric | Result |
|---|---:|
| Total recordings | 26 |
| Successful predictions | 26 |
| Failed predictions | 0 |
| Correct classifications | 25 |
| Incorrect classifications | 1 |
| Recording-level accuracy | **96.2%** |

Both majority-vote and mean-probability aggregation achieved the same accuracy.

The only incorrectly classified recording was `145.mat`, which was an Outer Race recording predicted as Ball.

These results represent external recording-level validation on additional CWRU recordings. They should not be interpreted as validation on a completely independent bearing dataset.

## Project Structure

```text
Motor-Fault-Detection/
│
├── data/
│   ├── raw/
│   │   └── cwru/                  # Original CWRU recordings
│   │
│   ├── processed/
│   │   ├── features/              # Extracted feature datasets
│   │   │   ├── all_features.csv
│   │   │   ├── train_features.csv
│   │   │   ├── val_features.csv
│   │   │   └── test_features.csv
│   │   ├── train.npz
│   │   ├── val.npz
│   │   └── test.npz
│   │
│   └── external/
│       ├── cwru/                  # Additional CWRU recordings
│       └── results/               # External prediction results
│
├── models/
│   ├── best_bearing_model.joblib
│   ├── feature_columns.json
│   ├── test_confusion_matrix.csv
│   ├── test_metrics.json
│   ├── test_predictions.csv
│   └── validation_model_comparison.csv
│
├── results/
│   ├── analysis/                  # Signal and feature analysis
│   ├── envelope/                  # Envelope spectrum plots
│   ├── fft/                       # FFT plots
│   └── figures/                   # Comparison visualizations
│
├── src/
│   ├── analysis/
│   │   ├── analyze.py
│   │   └── signal_analysis.py
│   │
│   ├── diagnostics/
│   │   ├── check_scale_invariance.py
│   │   ├── diagnose.py
│   │   ├── inspect_data.py
│   │   └── visualize_signals.py
│   │
│   ├── features/
│   │   ├── extract_features.py
│   │   └── preprocess.py
│   │
│   ├── predict_external.py
│   ├── train_models.py
│   └── __init__.py
│
├── .gitignore
└── requirements.txt
```

## Methodology

### 1. Data Preprocessing

Raw vibration recordings are loaded from MATLAB `.mat` files and processed into fixed-length signal windows.

Preprocessing includes:
- Loading vibration signals and associated recording information.
- Applying signal filtering.
- Dividing signals into overlapping windows.
- Preparing datasets for feature extraction and model training.

### 2. Feature Extraction

The project extracts statistical and frequency-domain features from vibration signals to characterize bearing behaviour.

Features include:
- Time-domain statistics, including RMS, kurtosis, skewness, and other signal characteristics.
- Frequency-domain characteristics.
- Hilbert envelope analysis.
- Bearing defect frequencies and their harmonics.

Bearing-frequency features are calculated using bearing geometry and rotational speed information. The extracted features are used to distinguish between normal operation and different bearing fault types.

### 3. Model Training

Extracted features are used to train and compare machine learning classification models.

The training workflow includes:
- Training and validation datasets.
- Model comparison and selection.
- Feature selection and consistent feature ordering.
- Evaluation using a held-out test dataset.
- Saving the selected model and its associated feature information.

Model artifacts and evaluation results are stored in the `models/` directory.

### 4. External Recording Prediction

The trained model is used to classify additional `.mat` recordings that are stored separately in `data/external/cwru/`.

Each recording is divided into windows, and predictions are generated for individual windows. Recording-level predictions are then determined using:

- **Majority voting:** The most frequently predicted class across the recording's windows.
- **Mean probability:** The class with the highest average predicted probability across the recording's windows.

Individual prediction results and batch summaries are saved in `data/external/results/`.

### 5. Signal Analysis and Diagnostics

Additional scripts are included to investigate vibration characteristics and evaluate the feature extraction process.

Analysis includes:
- Raw vibration waveform comparisons.
- Fast Fourier Transform (FFT) analysis.
- Hilbert envelope spectrum analysis.
- RMS and frequency comparisons.
- Bearing fault feature analysis.
- Signal scale-invariance checks.
- Dataset inspection and prediction diagnostics.

Generated plots and analysis files are organized under `results/`.

## Visualizations

The project generates visualizations to compare vibration characteristics across bearing conditions.

**Raw vibration signals**

![Raw vibration signal comparison](results/figures/raw_vibration_signals_0.png)

**Frequency-domain analysis**

![Frequency comparison](results/figures/frequency_comparison.png)

**FFT analysis**

![FFT comparison](results/fft/fft_comparison.png)

**Envelope spectrum analysis**

![Envelope comparison](results/envelope/envelope_comparison.png)

## Installation

Clone the repository:

```powershell
git clone https://github.com/rudrashukla7/Motor-Fault-Detection.git
cd Motor-Fault-Detection
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the project dependencies:

```powershell
pip install -r requirements.txt
```

## Running the Project

The main scripts are organized by their responsibilities:

| Script | Purpose |
|---|---|
| `src/features/preprocess.py` | Preprocess raw vibration recordings |
| `src/features/extract_features.py` | Extract bearing and signal features |
| `src/train_models.py` | Train and evaluate classification models |
| `src/predict_external.py` | Predict additional external recordings |
| `src/analysis/analyze.py` | Generate dataset and feature analysis |
| `src/analysis/signal_analysis.py` | Perform signal analysis |
| `src/diagnostics/inspect_data.py` | Inspect MATLAB recordings |
| `src/diagnostics/visualize_signals.py` | Visualize vibration signals |
| `src/diagnostics/check_scale_invariance.py` | Check feature scale invariance |
| `src/diagnostics/diagnose.py` | Diagnose prediction behaviour |

Run scripts from the repository root. Refer to each script's implementation for its supported arguments and execution requirements.

## Technologies

- Python
- NumPy
- SciPy
- Pandas
- Scikit-learn
- Matplotlib
- Joblib

## Future Improvements

- **Expanded datasets:** Evaluate the model using additional bearing datasets with different sampling frequencies, rotational speeds, bearing types, and operating conditions.
- **Deep learning:** Explore PyTorch-based neural network architectures for vibration-based fault classification.
- **Embedded hardware:** Design a custom PCB incorporating vibration sensors and a microcontroller to collect real-time bearing vibration measurements.
- **Real-time monitoring:** Process collected vibration signals on embedded hardware and communicate detected bearing faults through a monitoring interface.

## Author

**Rudra Shukla**

Mechatronics Engineering Student  
University of Waterloo

[GitHub](https://github.com/rudrashukla7) · [Portfolio](https://rudrashukla.ca)
