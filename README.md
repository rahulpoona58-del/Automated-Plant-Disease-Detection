# Automated Plant Disease Detection Using Deep Learning and Cloud Deployment

An end-to-end plant leaf disease classification and interpretability project built with deep learning (Baseline CNN and ResNet50 transfer learning), Grad-CAM visualizations, and a Streamlit web application prepared for cloud deployment.

## Objectives

- Build a reproducible image preprocessing and training-only augmentation pipeline for the 38-class PlantVillage dataset without cross-split data leakage.
- Train and compare a custom Baseline CNN from scratch against a ResNet50 transfer-learning model.
- Evaluate both models on the held-out official test set using accuracy, precision, recall, F1-score, classification reports, and confusion matrices.
- Provide visual model interpretability using Grad-CAM heatmaps alongside confidence scores and basic disease management recommendations in a lightweight Streamlit web application.

## Technologies Used

- **Language & Environment:** Python 3.11 (`venv`)
- **Deep Learning:** TensorFlow 2.17 / Keras 3.8 (`tf.keras.applications.ResNet50`)
- **Data & Image Processing:** NumPy, Pandas, Pillow, OpenCV (`opencv-python-headless`)
- **Evaluation & Visualization:** scikit-learn, Matplotlib, Seaborn
- **Web Application & Deployment:** Streamlit, Streamlit Community Cloud

## Project Requirements

1. PlantVillage dataset
2. Image preprocessing and augmentation
3. Baseline CNN
4. ResNet50 transfer learning and fine-tuning
5. Accuracy, precision, recall and F1-score
6. Confusion matrix and classification report
7. Grad-CAM visualization
8. Streamlit web application
9. Leaf image upload and real-time prediction
10. Confidence score and disease recommendations
11. Cloud deployment
12. Project documentation

## Project Structure

```text
Automated-Plant-Disease-Detection/
│
├── data/
├── models/
├── notebooks/
├── src/
│   ├── preprocessing.py
│   ├── train_cnn.py
│   ├── train_transfer.py
│   ├── evaluate.py
│   ├── gradcam.py
│   └── predict.py
│
├── outputs/
├── .streamlit/
│   └── config.toml
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Environment Setup (Python 3.11)

Create and activate a Python 3.11 virtual environment, then install dependencies:

### Windows (PowerShell)

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / macOS

```bash
python3.11 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset

### Primary Dataset (38 Classes — `color` Configuration)

- **Source:** [PlantVillage (`mohanty/PlantVillage`)](https://huggingface.co/datasets/mohanty/PlantVillage) (`color` configuration / `splits/color_train.txt` and `splits/color_test.txt`)
- **Local Folder Path:** `data/PlantVillage_38/`
- **Git Tracking:** Excluded via `.gitignore` (`data/` and `*.zip`)
- **Citation:**

```bibtex
@article{Mohanty_Hughes_Salathé_2016,
    title   = {Using deep learning for image-based plant disease detection},
    volume  = {7},
    DOI     = {10.3389/fpls.2016.01419},
    journal = {Frontiers in Plant Science},
    author  = {Mohanty, Sharada P. and Hughes, David P. and Salathé, Marcel},
    year    = {2016},
    month   = {Sep}
}
```

#### Dataset Directory Structure

```text
data/
├── PlantVillage/                     # Preserved 15-class Kaggle backup (not merged)
└── PlantVillage_38/                  # Primary 38-class dataset (official color splits)
    ├── train/
    │   ├── Apple___Apple_scab/
    │   ├── Apple___Black_rot/
    │   └── ... (38 class folders)
    └── test/
        ├── Apple___Apple_scab/
        ├── Apple___Black_rot/
        └── ... (38 class folders)
```

#### Verification Results

- **Actual Class Count:** `38` unique classes in `train` and `38` identical classes in `test` (`0` missing or empty class folders)
- **Actual Image Count:** `54,305` total images (`43,596` in `train`, `10,709` in `test`), matching the source split files (`splits/color_train.txt`: `43,596`, `splits/color_test.txt`: `10,709`, `0` missing; note the source README prose states `54,306` whereas its split metadata and split files total `54,305`)
- **Readability:** `0` unreadable/corrupted images across all `54,305` files
- **Image Formats, Color Modes, and Dimensions:**
  - `train` (`43,596` images): `.jpg` (`43,595`), `.jpeg` (`1`); PIL format `JPEG` (`43,596`); mode `RGB` (`43,596`); size `256 x 256` (`43,596`)
  - `test` (`10,709` images): `.jpg` (`10,708`), `.png` (`1`); PIL formats `JPEG` (`10,708`), `PNG` (`1`); modes `RGB` (`10,708`), `RGBA` (`1`); size `256 x 256` (`10,709`)
- **Notes & Issues Observed:**
  - Calling `load_dataset("mohanty/PlantVillage", "color")` directly in `datasets==5.2.0` fails with `ValueError: BuilderConfig 'color' not found. Available: ['default']` because `datasets >= 4.0` removed support for Python dataset loading scripts (`plant_village.py`). Raw images were exported directly from the repository's `data.zip` using its official `splits/color_train.txt` and `splits/color_test.txt` without re-encoding or modifying image bytes.
  - SHA-256 verification of the upstream split files shows `14` byte-identical duplicate pairs within `train`, `2` byte-identical duplicate pairs within `test`, and `5` byte-identical duplicate pairs present across `train` and `test` (under distinct UUID filenames in the upstream source splits; left unmodified).

#### Train / Test Class Distribution

| Class | Train | Test | Total |
| --- | ---: | ---: | ---: |
| `Apple___Apple_scab` | 503 | 127 | 630 |
| `Apple___Black_rot` | 475 | 146 | 621 |
| `Apple___Cedar_apple_rust` | 223 | 52 | 275 |
| `Apple___healthy` | 1,359 | 286 | 1,645 |
| `Blueberry___healthy` | 1,178 | 324 | 1,502 |
| `Cherry_(including_sour)___Powdery_mildew` | 833 | 219 | 1,052 |
| `Cherry_(including_sour)___healthy` | 731 | 123 | 854 |
| `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | 406 | 107 | 513 |
| `Corn_(maize)___Common_rust_` | 975 | 217 | 1,192 |
| `Corn_(maize)___Northern_Leaf_Blight` | 765 | 220 | 985 |
| `Corn_(maize)___healthy` | 912 | 250 | 1,162 |
| `Grape___Black_rot` | 1,012 | 168 | 1,180 |
| `Grape___Esca_(Black_Measles)` | 1,099 | 284 | 1,383 |
| `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)` | 872 | 204 | 1,076 |
| `Grape___healthy` | 323 | 100 | 423 |
| `Orange___Haunglongbing_(Citrus_greening)` | 4,527 | 980 | 5,507 |
| `Peach___Bacterial_spot` | 1,755 | 542 | 2,297 |
| `Peach___healthy` | 289 | 71 | 360 |
| `Pepper,_bell___Bacterial_spot` | 831 | 166 | 997 |
| `Pepper,_bell___healthy` | 1,195 | 283 | 1,478 |
| `Potato___Early_blight` | 836 | 164 | 1,000 |
| `Potato___Late_blight` | 788 | 212 | 1,000 |
| `Potato___healthy` | 120 | 32 | 152 |
| `Raspberry___healthy` | 209 | 162 | 371 |
| `Soybean___healthy` | 4,117 | 973 | 5,090 |
| `Squash___Powdery_mildew` | 1,457 | 378 | 1,835 |
| `Strawberry___Leaf_scorch` | 909 | 200 | 1,109 |
| `Strawberry___healthy` | 376 | 80 | 456 |
| `Tomato___Bacterial_spot` | 1,691 | 436 | 2,127 |
| `Tomato___Early_blight` | 785 | 215 | 1,000 |
| `Tomato___Late_blight` | 1,534 | 375 | 1,909 |
| `Tomato___Leaf_Mold` | 780 | 172 | 952 |
| `Tomato___Septoria_leaf_spot` | 1,434 | 337 | 1,771 |
| `Tomato___Spider_mites Two-spotted_spider_mite` | 1,356 | 320 | 1,676 |
| `Tomato___Target_Spot` | 1,116 | 288 | 1,404 |
| `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | 4,257 | 1,100 | 5,357 |
| `Tomato___Tomato_mosaic_virus` | 307 | 66 | 373 |
| `Tomato___healthy` | 1,261 | 330 | 1,591 |
| **Total** | **43,596** | **10,709** | **54,305** |

### Backup Dataset (15 Classes — Preserved)

- **Source:** [PlantVillage Dataset (`emmarex/plantdisease`)](https://www.kaggle.com/datasets/emmarex/plantdisease)
- **Local Folder Path:** `data/PlantVillage/` (kept as a separate backup; not merged with `data/PlantVillage_38/`)
- **Single-Copy Summary:** `15` classes, `20,639` files (`20,638` readable `256 x 256` images + `1` unreadable 0-byte `svn-r6Yb5c` file; zip extraction also created a nested `data/PlantVillage/PlantVillage/` duplicate copy).

## Preprocessing and Augmentation Methodology

Implemented in [`src/preprocessing.py`](src/preprocessing.py) using reproducible random seeds (`RANDOM_SEED = 42`):

1. **Readability & RGB Conversion:** Every image is verified with Pillow (`Image.verify()` and `load()`) and decoded as 3-channel `RGB` (including the 4-channel `RGBA` PNG image in `test`). Unreadable images raise explicit `ValueError` errors and are logged in `outputs/manifests/preprocessing_summary.json` without deleting or modifying any original files.
2. **Resizing & Normalization:** All images are resized from `256 x 256` to `224 x 224` (bilinear interpolation), converted to `float32`, scaled to `[0.0, 1.0]`, and clipped strictly to `[0.0, 1.0]`.
3. **Leakage-Free Stratified Split & Manifests (No Dataset Copies):**
   - The official `test` split (`10,709` images across `38` classes) is preserved intact.
   - `5` training images that are byte-identical (SHA-256) to official `test` images are excluded from the training pool (`43,596 -> 43,591`) and documented in `outputs/manifests/preprocessing_summary.json`. Original files on disk remain untouched.
   - The remaining `43,591` clean training images are grouped by SHA-256 hash so that the `14` within-train duplicate pairs are never split across `train` and `val`, then stratified across all `38` classes (`80%` train / `20%` validation, `random_state=42`):
     - **Training (`train_manifest.csv`):** `34,873` images (`38` classes)
     - **Validation (`val_manifest.csv`):** `8,718` images (`38` classes; per-class val ratio `0.1987`–`0.2018`)
     - **Test (`test_manifest.csv`):** `10,709` images (`38` classes)
     - **Cross-split SHA-256 overlap (`train`/`val`, `train`/`test`, `val`/`test`):** `0`
4. **Training-Only Augmentation:**
   - Applied exclusively to `train` batches (`training=True`); validation and test images are never augmented.
   - Layers (all seeded with `42`, followed by `[0.0, 1.0]` clipping):
     - `RandomFlip("horizontal_and_vertical")` (appropriate because PlantVillage leaf samples appear at arbitrary orientations)
     - `RandomRotation(factor=0.15, fill_mode="reflect")`
     - `RandomZoom(height_factor=(-0.15, 0.15), fill_mode="reflect")`
     - `RandomBrightness(factor=0.15, value_range=(0.0, 1.0))`

## Model Training Process & Evaluation Results

Training was performed on CPU (`8` logical cores) using the verified `34,873` training and `8,718` validation images (`batch_size = 32`, `seed = 42`).

### 1. Baseline CNN (`src/train_cnn.py`)

- **Architecture:** 4 convolutional blocks (`Conv2D` filters `24 -> 48 -> 96 -> 192`, `BatchNormalization`, `ReLU`, `MaxPooling2D`) → `GlobalAveragePooling2D` → `Dropout(0.3)` → `Dense(128)` → `BatchNormalization` → `ReLU` → `Dropout(0.3)` → `Dense(38, softmax)` (`249,806` parameters).
- **Training:** `10` epochs (`Adam`, initial `lr = 1e-3` with `ReduceLROnPlateau` down to `2.5e-4`), best validation accuracy **`91.19%`** (`val_loss = 0.2667`) at Epoch 10.
- **Checkpoint:** `models/baseline_cnn_best.keras` (`3,088,307` bytes / `~2.95 MB`).

### 2. ResNet50 Transfer Learning (`src/train_transfer.py`)

- **Architecture:** ImageNet-pretrained `ResNet50` (`include_top=False`, `224 x 224 x 3` preprocessed via `resnet50.preprocess_input`) → `GlobalAveragePooling2D` → `Dropout(0.3)` → `Dense(38, softmax)` (`23,665,574` parameters).
- **Training:**
  - **Phase 1 (Frozen Backbone, 4 epochs, `lr = 1e-3`):** All 175 backbone layers frozen (`77,862` trainable head params); reached `94.72%` validation accuracy (`val_loss = 0.1499`) at Epoch 4.
  - **Phase 2 (Partial Fine-Tuning, 1 completed epoch, `lr = 1e-5`):** Unfroze the final `7` non-BatchNorm layers of `conv5_block3` (`4,537,382` trainable params, all `BatchNormalization` layers kept frozen); improved validation accuracy to **`95.39%`** (`val_loss = 0.1300`) at Epoch 5. Remaining optional fine-tuning epochs (Epochs 2–3) were discontinued due to CPU runtime limitations (~50 min/epoch).
- **Checkpoint:** `models/resnet50_transfer_best.keras` (`131,618,009` bytes / `~125.5 MB`).

### 3. Official Test-Set Evaluation (`src/evaluate.py`, `10,709` Images)

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted Precision | Weighted Recall | Weighted F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline CNN (`baseline_cnn`) | **90.17%** | 0.9093 | 0.8610 | 0.8726 | 0.9145 | 0.9017 | 0.8994 |
| ResNet50 Transfer (`resnet50_transfer`) | **95.18%** | 0.9545 | 0.9386 | 0.9436 | 0.9557 | 0.9518 | 0.9515 |

- **Selected Best Model:** `ResNet50 Transfer Learning` (`models/resnet50_transfer_best.keras`).
- **Saved Evaluation Artifacts:** `outputs/evaluation/` (`*_metrics.json`, `*_classification_report.txt`, `*_confusion_matrix.csv`, `*_confusion_matrix.png`, and `model_comparison.{csv,json}`).

## Application Features (`app.py`)

- Leaf image upload (`JPG`, `JPEG`, `PNG`) with graceful handling of invalid images and missing model files.
- Real-time prediction using the best verified model (`ResNet50 Transfer Learning`) and `outputs/manifests/class_mapping.json`.
- Display of predicted crop/disease name, confidence percentage, Grad-CAM attention heatmap overlay (`src/gradcam.py`), and basic management/prevention recommendations (`src/predict.py`).

## Running Locally

After activating the Python 3.11 virtual environment (`.\venv\Scripts\Activate.ps1` on Windows or `source venv/bin/activate` on Linux/macOS):

```bash
# Train Baseline CNN (optional; checkpoints already saved in models/)
python src/train_cnn.py

# Train ResNet50 Transfer Learning (optional; checkpoints already saved in models/)
python src/train_transfer.py

# Evaluate both models on the official test manifest
python src/evaluate.py --model all

# Launch the Streamlit web application
streamlit run app.py
```

## Cloud Deployment (Streamlit Community Cloud)

### Deployment Model (`models/resnet50_transfer_deploy.keras`)

To stay under GitHub's `100 MB` file limit without requiring Git LFS, an optimizer-free inference export (`models/resnet50_transfer_deploy.keras`, `95,310,198` bytes / `~90.89 MiB`) was created from the verified training checkpoint (`models/resnet50_transfer_best.keras`, `131,618,009` bytes / `~125.52 MiB`). The original training checkpoint is excluded in `.gitignore`, while the deployment model produces identical predictions and Grad-CAM heatmaps.

### Deployment Steps

1. Initialize Git (if not already initialized) and verify `.gitignore` excludes `data/`, `venv/`, and `models/resnet50_transfer_best.keras`, while including `app.py`, `src/`, `requirements.txt`, `.streamlit/config.toml`, `models/resnet50_transfer_deploy.keras`, and `outputs/manifests/class_mapping.json`.
2. Commit and push the repository to GitHub (standard `git push` works directly because all tracked files are under `100 MB`).
3. Open [Streamlit Community Cloud](https://share.streamlit.io/), click **New app**, select your repository and branch, and set **Main file path** to `app.py`.
4. Click **Deploy** — Streamlit Cloud will install dependencies from `requirements.txt` (including `keras<3.9.0` and `numpy<2.0.0`) and launch the app.

## Current Status

- **Stages 1–8 Completed & Verified Locally:** Environment setup, 38-class PlantVillage dataset setup, preprocessing/augmentation, Baseline CNN training, ResNet50 transfer learning, official test-set evaluation, Grad-CAM & prediction verification, and local Streamlit app verification (`http://localhost:8501`) using `models/resnet50_transfer_deploy.keras`.
- **Cloud Deployment Prepared:** `.streamlit/config.toml`, `.gitignore`, `requirements.txt`, `models/resnet50_transfer_deploy.keras` (`90.89 MiB`), `outputs/manifests/class_mapping.json`, and `README.md` are ready; live GitHub push and Streamlit Community Cloud deployment remain pending user approval.
