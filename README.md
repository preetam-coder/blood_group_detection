# Blood Group Detection from Digitized Fingerprint Biometric Patterns

An end-to-end machine learning and biometric image-analysis project that synthesizes a digitized fingerprint dataset, extracts dermatoglyphic and morphological features directly from fingerprint images, trains and evaluates supervised multi-class classifiers (**KNN**, **Random Forest**, and **SVM** with One-vs-One & One-vs-Rest strategies), and explores rapid, non-invasive blood group pre-screening for emergency triage.

Reference: [Scikit-Learn Multi-Class Classification](https://scikit-learn.org/stable/modules/multiclass.html)

## Project Structure

```text
blood-group-detection/
├── run_pipeline.py                 # End-to-end pipeline runner (data -> features -> train -> triage)
├── requirements.txt                # Python dependencies
├── src/
│   ├── fingerprint_generator.py    # Synthesizes 160x160 grayscale digitized fingerprints (8 blood groups)
│   ├── feature_extractor.py        # Extracts 37 dermatoglyphic & morphological image features
│   ├── train_models.py             # Tunes & evaluates KNN, Random Forest, SVM (OvO) & SVM (OvR)
│   ├── emergency_triage.py         # Confidence-gated triage protocol & transfusion compatibility risk
│   └── predict.py                  # CLI for single-image rapid prediction & triage report
├── data/
│   ├── images/                     # 1,280 digitized fingerprint PNG scans (160 per blood group)
│   ├── metadata.csv                # Ground-truth labels & pattern metadata
│   └── extracted_features.csv      # Extracted 37-feature biometric dataset
├── models/                         # Saved joblib estimators & LabelEncoder
└── reports/                        # Evaluation JSONs & diagnostic visualizations
```

## Methodology

### 1. Digitized Fingerprint Dataset (`src/fingerprint_generator.py`)
- Generates **1,280** grayscale `160x160` digitized fingerprint scans balanced across all **8 ABO/Rh blood groups** (`A+`, `A-`, `B+`, `B-`, `AB+`, `AB-`, `O+`, `O-`; 160 samples per class).
- Models three dermatoglyphic pattern families (**whorls**, **loops**, and **arches**), ridge spatial frequency, ridge-to-valley duty cycle, core-delta separation, orientation curvature, topological minutiae dipole pairs, and optical sensor noise.

### 2. Dermatoglyphic & Morphological Feature Extraction (`src/feature_extractor.py`)
Extracts **37 features** directly from each digitized fingerprint image:
- **Dermatoglyphic Pattern & Orientation Field**: `whorl_score`, `loop_score`, `arch_score`, `pattern_intensity_index`, Poincaré index core/delta strengths (`poincare_core_score`, `poincare_delta_score`), structure tensor `orientation_coherence`, `orientation_coherence_std`, `orientation_curvature`, and `orientation_entropy`.
- **Ridge Counts**: Scan-line peak ridge counts along horizontal, vertical, and $\pm 45^\circ$ axes (`ridge_count_horizontal`, `ridge_count_vertical`, `ridge_count_diag_pos`, `ridge_count_diag_neg`, `ridge_count_mean`, `ridge_count_max`).
- **Morphological Ridge Geometry**: 2D FFT dominant `ridge_frequency`, `ridge_wavelength_px`, and `fft_spectral_purity`; adaptive ridge segmentation `ridge_area_ratio`; distance-transform `mean_ridge_half_width_px`, `mean_valley_half_width_px`, and `ridge_to_valley_width_ratio`; and zonal skeleton ridge densities (`ridge_density_upper`, `ridge_density_lower`, `ridge_density_mean`).
- **Minutiae Attributes**: Rutovitz crossing-number analysis on thinned skeletons (`ridge_endings_density`, `bifurcations_density`, `total_minutiae_density`, `bifurcation_to_ending_ratio`).
- **Directional Texture**: 4-orientation Gabor filter bank energies (`0°`, `45°`, `90°`, `135°`), `gabor_anisotropy`, `intensity_std`, and `image_entropy`.

### 3. Multi-Class Classifiers & Diagnostic Results (`src/train_models.py`)
Stratified 80/20 split (1,024 train / 256 test) with 5-fold Stratified Cross-Validation hyperparameter tuning:

| Classifier | 5-Fold CV Acc | 8-Class Test Acc | Top-2 Acc | ABO Acc (4-Class) | Rh Acc (2-Class) | Macro F1 | OvR ROC-AUC | Inference Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **KNN** (`manhattan`, k=15, distance) | 56.55% | 62.50% | 79.30% | 65.23% | 91.02% | 0.618 | 0.903 | 1.575 ms |
| **Random Forest** (350 trees) | 63.28% | 66.80% | **89.45%** | 67.58% | **95.31%** | 0.660 | 0.934 | 0.711 ms |
| **SVM (RBF OvO)** (`C=5.0`, `scale`) | 60.74% | **67.58%** | 88.28% | **68.36%** | 93.36% | **0.673** | **0.939** | **0.214 ms** |
| **SVM (RBF OvR)** (`OneVsRestClassifier`) | 58.40% | 62.89% | 86.72% | 64.45% | 92.58% | 0.630 | 0.933 | 0.760 ms |

### 4. Emergency Triage & Healthcare Exploration (`src/emergency_triage.py`)
To safely bridge non-invasive biometric pre-screening with clinical emergency care:
- **Confidence-Gated Protocol**: Predictions below a confidence gate $\tau$ fall back to rapid bedside serology or universal `O-` RBC protocol.
  - At $\tau = 0.65$: **38.3%** of patients qualify for rapid biometric routing with **82.7%** gated accuracy and **2.7%** overall protocol mismatch risk.
  - At $\tau = 0.80$: **19.1%** rapid routing coverage with **89.8%** gated accuracy and **0.4%** overall protocol mismatch risk.
- **Sub-100ms End-to-End Triage**: Feature extraction + SVM inference completes in **~28–83 ms** per fingerprint scan compared to minutes for wet-lab agglutination typing.

## Usage

Install dependencies and run the full pipeline:

```bash
pip install -r requirements.txt
python run_pipeline.py
```

Run rapid single-image prediction (or demo synthesis):

```bash
python -m src.predict --demo-group AB+
python -m src.predict --image data/images/fp_0000_Apos_000.png
```
