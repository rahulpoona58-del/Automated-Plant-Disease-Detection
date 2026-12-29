# Automated Plant Disease Detection Using Deep Learning

An end-to-end deep learning and computer vision project for classifying plant leaf diseases across 38 categories from the PlantVillage dataset, explaining predictions with Grad-CAM heatmaps, and serving real-time inference through a Streamlit web application.

**Live Application:** [Automated Plant Disease Detection on Streamlit Cloud](https://automated-plant-disease-detection-uteb6wqedhvn7sr3pt93qh.streamlit.app/)  
**Repository:** [github.com/rahulpoona58-del/Automated-Plant-Disease-Detection](https://github.com/rahulpoona58-del/Automated-Plant-Disease-Detection)

---

## Project Overview

Early identification of plant leaf diseases helps reduce crop damage and supports timely treatment. This project builds a reproducible image classification pipeline using TensorFlow and Keras to compare a custom Baseline CNN trained from scratch against a pretrained ResNet50 transfer-learning model on 54,305 leaf images spanning 38 plant-disease and healthy classes.

Training and evaluation are kept separate from deployment. Once evaluated on the official test split, the best-performing model (`ResNet50`) was exported as a lightweight deployment checkpoint and integrated into a Streamlit web interface that displays the uploaded leaf image, predicted condition, confidence score, Grad-CAM visual overlay, and basic disease management notes.

---

## Key Features

- **38-Class Leaf Classification:** Identifies 26 plant diseases/pest conditions and 12 healthy leaf categories across 14 crop species.
- **Reproducible Preprocessing & Leakage Prevention:** Uses deterministic stratified splitting with SHA-256 duplicate grouping to prevent identical images from appearing across training, validation, and test splits.
- **Two-Model Comparison:** Trains both a lightweight custom Baseline CNN and a fine-tuned ResNet50 model under identical split manifests for fair evaluation.
- **Grad-CAM Visual Interpretation:** Generates class-specific Gradient-weighted Class Activation Mapping (Grad-CAM) heatmaps overlaid on the uploaded leaf image.
- **Streamlit Web Application:** Clean, agriculture-themed interface supporting JPG, JPEG, and PNG uploads (up to 20 MB), EXIF orientation normalization, RGB conversion, and built-in disease guidance.
- **Cloud-Ready Model Packaging:** Uses an optimizer-free deployment checkpoint (`models/resnet50_transfer_deploy.keras`) sized under GitHub's 100 MB limit for direct deployment on Streamlit Community Cloud.

---

## Technologies Used

| Category | Tools & Libraries |
| --- | --- |
| Language & Runtime | Python 3.11 |
| Deep Learning | TensorFlow (`>=2.16.1,<2.18.0`), Keras (`>=3.4.0,<3.9.0`) |
| Data & Metrics | NumPy, Pandas, scikit-learn |
| Image Processing & Visualization | Pillow, OpenCV (`opencv-python-headless`), Matplotlib, Seaborn |
| Web Interface & Deployment | Streamlit (`>=1.32.0,<2.0.0`), Streamlit Community Cloud |
| Version Control | Git, GitHub |

---

## Dataset Information

This project uses the **PlantVillage** dataset (`mohanty/PlantVillage`, `color` configuration) with 38 classes and 54,305 RGB images.

- **Raw Training Pool:** 43,596 images
- **Cross-Split Duplicate Removal:** 5 exact SHA-256 duplicates found between the raw training and test sets were excluded from training, leaving **43,591** clean training-pool images and zero cross-split leakage.
- **Stratified Split (Seed `42`):** The remaining 43,591 images were split 80/20 by SHA-256 image group across all 38 classes.

| Split | Image Count | Purpose | Augmentation Applied |
| --- | ---: | --- | --- |
| Training | 34,873 | Model weight updates | Yes |
| Validation | 8,718 | Early stopping, LR scheduling, model selection | No |
| Official Test | 10,709 | Final held-out evaluation | No |
| **Total Retained** | **54,300** | **54,305 total original images (5 duplicates excluded)** | — |

---

## Supported Plant Categories

The models classify **38 categories** across 14 plant species (`outputs/manifests/class_mapping.json`):

| Crop | Supported Classes (38 Total) |
| --- | --- |
| **Apple** (4) | `Apple___Apple_scab`, `Apple___Black_rot`, `Apple___Cedar_apple_rust`, `Apple___healthy` |
| **Blueberry** (1) | `Blueberry___healthy` |
| **Cherry** (2) | `Cherry_(including_sour)___Powdery_mildew`, `Cherry_(including_sour)___healthy` |
| **Corn (Maize)** (4) | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot`, `Corn_(maize)___Common_rust_`, `Corn_(maize)___Northern_Leaf_Blight`, `Corn_(maize)___healthy` |
| **Grape** (4) | `Grape___Black_rot`, `Grape___Esca_(Black_Measles)`, `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)`, `Grape___healthy` |
| **Orange** (1) | `Orange___Haunglongbing_(Citrus_greening)` |
| **Peach** (2) | `Peach___Bacterial_spot`, `Peach___healthy` |
| **Pepper, Bell** (2) | `Pepper,_bell___Bacterial_spot`, `Pepper,_bell___healthy` |
| **Potato** (3) | `Potato___Early_blight`, `Potato___Late_blight`, `Potato___healthy` |
| **Raspberry** (1) | `Raspberry___healthy` |
| **Soybean** (1) | `Soybean___healthy` |
| **Squash** (1) | `Squash___Powdery_mildew` |
| **Strawberry** (2) | `Strawberry___Leaf_scorch`, `Strawberry___healthy` |
| **Tomato** (10) | `Tomato___Bacterial_spot`, `Tomato___Early_blight`, `Tomato___Late_blight`, `Tomato___Leaf_Mold`, `Tomato___Septoria_leaf_spot`, `Tomato___Spider_mites Two-spotted_spider_mite`, `Tomato___Target_Spot`, `Tomato___Tomato_Yellow_Leaf_Curl_Virus`, `Tomato___Tomato_mosaic_virus`, `Tomato___healthy` |

---

## Image Preprocessing

Image preprocessing and augmentation are implemented in `src/preprocessing.py`:

- **Integrity & Color Mode:** Images are verified with Pillow, converted to standard 3-channel **RGB** (handling RGBA, grayscale, palette, and CMYK inputs cleanly), and oriented via EXIF metadata during inference.
- **Resizing & Normalization:** Images are resized using bilinear interpolation to **224 × 224 × 3** and converted to `float32` tensors scaled to `[0, 1]`.
- **Model-Specific Scaling (ResNet50):** During ResNet50 training, evaluation, and inference, `[0, 1]` images are rescaled once via `tf.keras.applications.resnet50.preprocess_input(images * 255.0)`.
- **Training-Only Augmentation:** Applied exclusively to training batches using Keras preprocessing layers:
  - Random horizontal and vertical flips (`RandomFlip("horizontal_and_vertical")`)
  - Random rotation (`0.15`, `fill_mode="reflect"`)
  - Random zoom (`[-0.15, 0.15]`, `fill_mode="reflect"`)
  - Random brightness adjustment (`0.15`, `value_range=(0.0, 1.0)`)
- **Validation & Test Determinism:** Validation and test sets remain unaugmented for reliable evaluation.

---

## Deep Learning Models

### 1. Baseline CNN (`src/train_cnn.py`)

A custom convolutional neural network trained from scratch as a reference baseline:

- **Architecture:** 4 convolutional blocks (`Conv2D` 3×3 -> `BatchNormalization` -> `ReLU` -> `MaxPooling2D` 2×2) with 24 (stride 2), 48, 96, and 192 filters, followed by `GlobalAveragePooling2D`, `Dropout(0.3)`, `Dense(128)` + `BatchNormalization` + `ReLU`, `Dropout(0.3)`, and a 38-class `softmax` output layer (`249,806` total parameters).
- **Training Configuration:** Adam optimizer (`lr = 1e-3`), sparse categorical cross-entropy loss, batch size `32`, `EarlyStopping`, and `ModelCheckpoint`. Completed 10 epochs with best validation accuracy **91.19%** (validation loss `0.2667`) at epoch 10.

### 2. ResNet50 Transfer Learning (`src/train_transfer.py`)

A transfer-learning classifier built on ImageNet-pretrained `ResNet50` (`include_top=False`):

- **Architecture:** `ResNet50` backbone -> `GlobalAveragePooling2D` -> `Dropout(0.3)` -> `Dense(38, activation="softmax")` (`23,665,574` total parameters).
- **Phase 1 (Frozen Backbone):** Trained the classification head with the ResNet50 backbone frozen (`77,862` trainable parameters) for 4 epochs using Adam (`lr = 1e-3`), `EarlyStopping`, `ModelCheckpoint`, and `ReduceLROnPlateau`.
- **Phase 2 (Selective Fine-Tuning):** Unfroze 8 non-BatchNormalization layers in the final residual block (`conv5_block3_*`, `4,537,382` trainable parameters) with a lower learning rate (`lr = 1e-5`) while keeping earlier layers and all BatchNormalization layers frozen. Fine-tuning ran for 1 epoch (epoch 5 overall) before being stopped due to CPU runtime limits, achieving the best validation accuracy of **95.39%** (validation loss `0.1300`).
- **Deployment Packaging:** The optimizer state was stripped from the saved checkpoint to produce `models/resnet50_transfer_deploy.keras` (90.9 MiB) for GitHub and Streamlit Cloud hosting.

---

## Model Performance Comparison

Both models were evaluated on the held-out official test set of **10,709 images** across all 38 classes (`outputs/evaluation/model_comparison.json`):

| Metric | Baseline CNN | ResNet50 (Transfer + Fine-Tuning) |
| --- | ---: | ---: |
| **Test Accuracy** | 90.17% | **95.18%** |
| **Macro Precision** | 90.93% | **95.45%** |
| **Macro Recall** | 86.10% | **93.86%** |
| **Macro F1-Score** | 87.26% | **94.36%** |
| **Weighted Precision** | 91.45% | **95.57%** |
| **Weighted Recall** | 90.17% | **95.18%** |
| **Weighted F1-Score** | 89.94% | **95.15%** |

---

## Why ResNet50 Was Selected

ResNet50 was chosen as the deployment model for three main reasons:

1. **Stronger Overall Accuracy:** It outperformed the Baseline CNN by **+5.01 percentage points** on the official test set (`95.18%` vs. `90.17%`).
2. **Better Class Balance:** Macro F1 improved from `87.26%` to `94.36%` (+7.10 percentage points) and macro recall rose from `86.10%` to `93.86%`, showing fewer missed detections across harder or smaller classes.
3. **Transferable Pretrained Features:** ImageNet residual features generalize better across subtle leaf textures and spots than a small CNN trained from scratch, while still fitting within GitHub's 100 MB limit once packaged without optimizer weights.

---

## Grad-CAM Visualization

Grad-CAM (`src/gradcam.py`) highlights the spatial regions in the leaf image that contributed most strongly to the predicted class score:

- **Target Convolutional Layer:** `conv5_block3_out` for ResNet50 (and `conv_block_4_relu` for Baseline CNN).
- **Method:** Computes gradients of the predicted class score with respect to the target feature map, applies global average pooling over spatial dimensions to obtain channel weights, takes a ReLU-filtered weighted sum, normalizes the heatmap to `[0, 1]`, resizes it to match the preview image, applies `COLORMAP_JET`, and blends it with the original RGB image (`alpha = 0.4`).
- **Interpretation Note:** Grad-CAM provides a post-hoc visual cue showing which parts of the input image influenced the model's output. It helps inspect model focus (for example, lesions vs. background), **not** scientific or diagnostic proof of disease pathology.

---

## Streamlit Application

The web interface (`app.py`) provides a straightforward diagnostic workflow styled with a light green agriculture theme (`.streamlit/config.toml`):

- Upload any `.jpg`, `.jpeg`, or `.png` leaf image (up to 20 MB).
- Displays the uploaded leaf image alongside the generated Grad-CAM heatmap.
- Shows the formatted plant/disease condition, confidence percentage, healthy/diseased status indicator, and concise rule-based management and prevention notes (`src/predict.py`).
- Gracefully handles unreadable images, missing model files, and Grad-CAM generation errors (preserving the valid prediction if heatmap rendering fails).

---

## Project Structure

```text
Automated-Plant-Disease-Detection/
├── .streamlit/
│   └── config.toml                     # Agriculture UI theme & 20 MB upload limit
├── models/
│   ├── baseline_cnn_best.keras         # Trained Baseline CNN checkpoint
│   └── resnet50_transfer_deploy.keras  # Optimizer-free ResNet50 deployment model
├── outputs/
│   └── manifests/
│       └── class_mapping.json          # Index-to-class mapping for all 38 classes
├── src/
│   ├── preprocessing.py                # Validation, splitting, resizing & augmentation
│   ├── train_cnn.py                    # Baseline CNN training script
│   ├── train_transfer.py               # ResNet50 two-phase transfer learning script
│   ├── evaluate.py                     # Test evaluation, confusion matrix & comparison
│   ├── gradcam.py                      # Grad-CAM heatmap & overlay utilities
│   └── predict.py                      # Inference pipeline & disease recommendations
├── app.py                              # Streamlit web application
├── requirements.txt                    # Python dependencies
├── .gitignore
└── README.md
```

*Note: Raw dataset files (`data/`), the full training checkpoint with optimizer state (`models/resnet50_transfer_best.keras`), virtual environments (`venv/`), and bulk training/evaluation logs (`outputs/*` except `class_mapping.json`) are excluded from version control via `.gitignore`.*

---

## Installation and Setup (Windows)

The repository already includes the trained deployment model (`models/resnet50_transfer_deploy.keras`) and class mapping (`outputs/manifests/class_mapping.json`). You do **not** need to download the PlantVillage dataset or retrain any model to run the Streamlit application locally.

Prerequisites: **Python 3.11** installed on Windows.

```powershell
# 1. Clone the repository
git clone https://github.com/rahulpoona58-del/Automated-Plant-Disease-Detection.git
cd Automated-Plant-Disease-Detection

# 2. Create and activate a Python 3.11 virtual environment
py -3.11 -m venv venv
venv\Scripts\activate

# 3. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Verify the deployment model exists, then launch the app
streamlit run app.py
```

---

## How to Run the Application

1. Ensure your virtual environment is active (`venv\Scripts\activate`) and `models/resnet50_transfer_deploy.keras` is present in `models/`.
2. Start the Streamlit server:
   ```powershell
   streamlit run app.py
   ```
3. Open the local URL shown in the terminal (typically `http://localhost:8501`).
4. Upload a `.jpg`, `.jpeg`, or `.png` plant leaf image to view the prediction, confidence score, Grad-CAM heatmap, and recommendations.

*(Optional CLI scripts in `src/` can also run standalone prediction, Grad-CAM, or evaluation when dataset manifests are present.)*

---

## Prediction Workflow

When an image is uploaded in `app.py`, the application runs the following pipeline:

1. **Image Validation & Normalization:** Opens the file with Pillow, forces decoding via `load()`, applies EXIF orientation correction, and converts any color mode (such as RGBA or grayscale) to RGB.
2. **Preprocessing:** Resizes a model input copy to `224 × 224`, scales pixel values to `[0, 1]`, and applies `resnet50.preprocess_input` (`images * 255.0`).
3. **Inference:** Feeds the batch tensor `(1, 224, 224, 3)` into the cached `resnet50_transfer_deploy.keras` model (`compile=False`) to obtain softmax probabilities over the 38 classes.
4. **Post-Processing:** Maps the top class index to its label in `outputs/manifests/class_mapping.json`, computes the confidence percentage, and retrieves the corresponding recommendation entry.
5. **Grad-CAM Overlay:** Computes gradients against `conv5_block3_out` for the predicted index and blends the normalized heatmap onto an aspect-ratio-preserved preview (bounded to 768 × 768).

---

## Limitations

- **Closed 38-Class Scope:** The model only recognizes the 38 plant/condition labels present in PlantVillage. Images from unsupported crops, weeds, or non-leaf objects will still be assigned to the closest matching class among those 38 labels.
- **Controlled Dataset Domain:** PlantVillage images were captured under relatively uniform lighting and clean backgrounds with single leaves centered. Real-world field photos containing complex soil/foliage backgrounds, heavy shadows, motion blur, or multiple overlapping leaves may produce inaccurate predictions.
- **Not a Confirmed Diagnosis:** Confidence percentages reflect softmax scores rather than calibrated clinical probability. Predictions do not guarantee accurate disease identification and should not substitute for consultation with an agronomist or plant pathology specialist.
- **Grad-CAM Interpretation Boundary:** Grad-CAM highlights influential pixels used by the final convolutional layer, which serves as a visual sanity check rather than proof of disease symptoms or causal pathology.
- **Truncated Fine-Tuning Schedule:** Phase 2 fine-tuning of ResNet50 stopped after 1 fine-tuning epoch (5 epochs total) due to CPU training duration constraints.

---

## Future Improvements

- Train and evaluate on in-field plant disease datasets with diverse natural backgrounds, lighting, and multiple leaves per frame.
- Complete multi-epoch fine-tuning on GPU hardware and explore probability calibration (such as temperature scaling) plus out-of-distribution rejection for non-leaf inputs.
- Expand crop and disease coverage beyond the 38 PlantVillage classes.

---

## Author Information

**Rahul Poona**  
- **GitHub:** [github.com/rahulpoona58-del](https://github.com/rahulpoona58-del)  
- **LinkedIn:** [linkedin.com/in/rahul-poona-438a24344](https://www.linkedin.com/in/rahul-poona-438a24344/)  
- **Project Repository:** [Automated-Plant-Disease-Detection](https://github.com/rahulpoona58-del/Automated-Plant-Disease-Detection)
