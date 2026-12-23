# Road Accident Detection from CCTV Using Deep Learning

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Video%20Processing-5C3EE8?logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Demo-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22C55E)

An end-to-end deep learning prototype for **clip-level road accident classification from CCTV surveillance videos** using a lightweight **CNN-LSTM** spatiotemporal neural network in PyTorch, paired with validation-calibrated decision thresholding, CLI inference, and an interactive Streamlit web application.

> **Disclaimer:** This project is an experimental academic research prototype built on a subset of the UCF-Crime dataset. It performs **clip-level classification** (not real-time multi-object tracking or emergency alerting) and must not be used for production road-safety monitoring.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Project Objectives](#3-project-objectives)
4. [Proposed Methodology](#4-proposed-methodology)
5. [System Architecture](#5-system-architecture)
6. [Deep Learning Model Explanation](#6-deep-learning-model-explanation)
7. [Dataset Information & Source](#7-dataset-information--source)
8. [Data Preprocessing](#8-data-preprocessing)
9. [Training Methodology](#9-training-methodology)
10. [Accident Detection Workflow](#10-accident-detection-workflow)
11. [Technologies & Libraries](#11-technologies--libraries)
12. [Installation Instructions](#12-installation-instructions)
13. [Execution Instructions](#13-execution-instructions)
14. [Results & Evaluation Metrics](#14-results--evaluation-metrics)
15. [Visualizations & Demo Interface](#15-visualizations--demo-interface)
16. [Limitations](#16-limitations)
17. [Future Enhancements](#17-future-enhancements)
18. [Project Structure](#18-project-structure)
19. [Maintainer & Attribution](#19-maintainer--attribution)

---

## 1. Project Overview

Manual monitoring of urban and highway CCTV feeds is labor-intensive, error-prone, and scales poorly across large camera networks. This project implements a complete, reproducible computer vision and deep learning pipeline that takes a surveillance video clip, samples a fixed temporal sequence of frames, extracts spatial features from each frame using a 2D Convolutional Neural Network (CNN), models frame-to-frame temporal dynamics with a Long Short-Term Memory (LSTM) network, and outputs class probabilities for **Accident** vs. **Normal** events.

The repository includes:
- Dataset integrity verification and stratified train/validation/test splitting (`data/processed/video_split.csv`).
- Pilot and full-dataset frame sequence preprocessing into compact NumPy tensors.
- Class-balanced PyTorch CNN-LSTM training with automatic Apple Silicon (MPS) / CPU device selection.
- Validation-set probability threshold calibration optimizing balanced accuracy.
- Diagnostic, probability inspection, and hold-out test evaluation scripts.
- A pretrained checkpoint (`outputs/cnn_lstm_best.pth`, 128 KB) ready for immediate inference via CLI (`src/predict_video.py`) or Streamlit (`app.py`).

---

## 2. Problem Statement

Detecting road accidents in surveillance footage requires understanding **both spatial context** (vehicles, road layout, collisions) and **temporal progression** (sudden motion changes across consecutive frames). In real-world CCTV datasets, challenges include:
- Low-resolution, noisy, or nighttime surveillance footage (`320×240`, 30 FPS).
- Variable video durations ranging from short clips to multi-minute feeds.
- Severe **class imbalance** (e.g., 3:1 Accident-to-Normal ratio in the curated subset), where naive classifiers optimize raw accuracy while misclassifying the minority class.
- Uncalibrated softmax probabilities requiring post-hoc threshold tuning on a held-out validation split.

---

## 3. Project Objectives

- Build an end-to-end, reproducible video classification pipeline from raw `.mp4` surveillance footage to trained PyTorch weights and interactive inference.
- Combine spatial feature extraction (**2D CNN**) with temporal sequence modeling (**LSTM**) in a lightweight architecture trainable on consumer hardware (Apple Silicon MPS or CPU).
- Handle class imbalance systematically using **inverse-frequency weighted sampling** (`WeightedRandomSampler`) during training and **balanced-accuracy threshold tuning** on the validation split.
- Evaluate performance transparently on an unseen hold-out test split using precision, recall, F1-score, balanced accuracy, and confusion matrices.
- Provide both command-line and browser-based (**Streamlit**) inference interfaces.

---

## 4. Proposed Methodology

The workflow is structured into five reproducible stages:

1. **Data Verification & Stratified Splitting** — Verify video decoding with OpenCV (`src/check_videos.py`) and partition each class independently into **70% train / 15% validation / 15% test** (`src/split_dataset.py`, fixed `seed=42`).
2. **Temporal Sequence Extraction** — Sample **16 evenly spaced frames** per video, resize to `128×128`, convert `BGR → RGB`, and store as `uint8` `.npy` arrays of shape `(16, 128, 128, 3)` (`src/preprocess_split.py`), followed by shape/count verification (`src/verify_sequences.py`).
3. **Spatiotemporal Model Training** — Train a lightweight **CNN-LSTM** (`30,306` trainable parameters) for 15 epochs with `WeightedRandomSampler`, `CrossEntropyLoss`, and `Adam (lr=0.001)`, checkpointing the lowest validation-loss weights (`src/train_model.py`).
4. **Threshold Calibration & Diagnostics** — Sweep decision thresholds from `0.30` to `0.80` (step `0.05`) on the validation split to maximize **balanced accuracy**, selecting threshold **`0.55`** (`src/tune_threshold.py`), and inspect split-wise probability distributions (`src/diagnose_model.py`, `src/check_probabilities.py`).
5. **Evaluation & Deployment** — Measure final generalization on the hold-out test split (`src/evaluate_saved_model.py`) and serve predictions via CLI (`src/predict_video.py`) and Streamlit (`app.py`).

---

## 5. System Architecture

```mermaid
flowchart TB
    subgraph Data["1. Dataset & Preprocessing"]
        RAW["UCF-Crime CCTV Clips<br/>150 Accident · 50 Normal"] --> SPLIT["Stratified Split (70/15/15)<br/>data/processed/video_split.csv"]
        SPLIT --> PREP["Uniform Frame Sampling<br/>16 Frames × 128×128 RGB (.npy)"]
    end

    subgraph Model["2. Spatiotemporal CNN-LSTM (30,306 Params)"]
        PREP --> NORM["Normalize [0,1] & Permute<br/>(B, 16, 3, 128, 128)"]
        NORM --> CNN["2D CNN Encoder (Shared)<br/>Conv(3→16) + Pool → Conv(16→32) + Pool → GAP<br/>Output: (B, 16, 32)"]
        CNN --> LSTM["Unidirectional LSTM<br/>input=32, hidden=64<br/>Final Hidden: (B, 64)"]
        LSTM --> FC["Linear Classifier (64 → 2)<br/>Logits: [Normal, Accident]"]
    end

    subgraph EvalDeploy["3. Calibration, Evaluation & Inference"]
        FC --> CKPT["Best Val-Loss Checkpoint<br/>outputs/cnn_lstm_best.pth (128 KB)"]
        CKPT --> TUNE["Validation Threshold Tuning<br/>Selected Threshold = 0.55"]
        TUNE --> TEST["Hold-Out Test Evaluation<br/>Acc: 74.2% · Bal Acc: 70.4%"]
        TUNE --> APP["Inference Interfaces<br/>CLI (predict_video.py) & Streamlit (app.py)"]
    end
```

For full tensor-shape and parameter details, see [`docs/architecture.md`](docs/architecture.md).

---

## 6. Deep Learning Model Explanation

The `CNNLSTM` architecture (defined in [`src/train_model.py`](src/train_model.py) and [`src/predict_video.py`](src/predict_video.py)) processes each video clip as a 5D tensor `(B, T, C, H, W) = (B, 16, 3, 128, 128)`:

| Component | Layer Specification | Output Shape | Trainable Params |
| :--- | :--- | :--- | ---: |
| **CNN Block 1** | `Conv2d(3, 16, kernel_size=3, padding=1)` → `ReLU` → `MaxPool2d(2)` | `(B·16, 16, 64, 64)` | 448 |
| **CNN Block 2** | `Conv2d(16, 32, kernel_size=3, padding=1)` → `ReLU` → `MaxPool2d(2)` | `(B·16, 32, 32, 32)` | 4,640 |
| **Global Pooling** | `AdaptiveAvgPool2d((1, 1))` → Reshape to sequence | `(B, 16, 32)` | 0 |
| **Temporal LSTM** | `LSTM(input_size=32, hidden_size=64, batch_first=True)` | Final hidden `(B, 64)` | 25,088 |
| **Classifier Head** | `Linear(64, 2)` (`0 = Normal`, `1 = Accident`) | `(B, 2)` | 130 |
| **Total** | | | **30,306** |

**Design rationale:**
- Merging batch and time dimensions `(B·T, C, H, W)` shares the 2D CNN weights across all 16 frames cleanly and efficiently.
- `AdaptiveAvgPool2d((1, 1))` compresses spatial feature maps into compact 32-dimensional per-frame embeddings, limiting parameter count and reducing overfitting on a 200-video dataset.
- The LSTM aggregates sequential frame changes into a 64-dimensional clip representation (`hidden[-1]`), which the linear classifier maps to binary class logits.

---

## 7. Dataset Information & Source

This project uses a binary surveillance subset drawn from the **UCF-Crime** dataset:

> **Citation:** Waqas Sultani, Chen Chen, Mubarak Shah, *"Real-world Anomaly Detection in Surveillance Videos"*, IEEE Conference on Computer Vision and Pattern Recognition (**CVPR**), 2018.

- **Dataset source:** [UCF-Crime Dataset (CRCV, University of Central Florida)](https://www.crcv.ucf.edu/projects/real-world/) (also mirrored on Kaggle as *UCF Crime Dataset*).
- **Raw video subset used locally** (excluded from Git due to ~2.7 GB size and dataset redistribution terms):
  - **Accident class (`1`)**: 150 CCTV videos from `Anomaly-Videos-Part-3/RoadAccidents` (~1.6 GB)
  - **Normal class (`0`)**: 50 CCTV videos from `Normal_Videos_for_Event_Recognition` (~1.0 GB)
  - **Sample video properties**: `320×240` resolution, `30.00 FPS`, H.264 `.mp4` format.

### Stratified Split Distribution (`data/processed/video_split.csv`)

| Split | Accident (`1`) | Normal (`0`) | Total Clips | Share |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | 105 | 35 | **140** | 70.0% |
| **Validation** | 22 | 7 | **29** | 14.5% |
| **Test** | 23 | 8 | **31** | 15.5% |
| **Total** | **150** | **50** | **200** | **100%** |

> **Reproducibility Note:** While raw videos and preprocessed `.npy` tensors are excluded from Git, the exact split manifest [`data/processed/video_split.csv`](data/processed/video_split.csv) and trained weights [`outputs/cnn_lstm_best.pth`](outputs/cnn_lstm_best.pth) are included in the repository.

---

## 8. Data Preprocessing

Implemented in [`src/prepare_sequences.py`](src/prepare_sequences.py) (pilot: 5 videos/class) and [`src/preprocess_split.py`](src/preprocess_split.py) (full dataset):

1. Open each video via `cv2.VideoCapture` and verify frame count (`total > 0`).
2. Compute 16 uniformly spaced frame indices across the clip using `np.linspace(0, total - 1, 16, dtype=int)`.
3. Seek and decode each sampled frame; skip videos with unreadable or incomplete frames.
4. Resize every frame to `128 × 128` pixels and convert color channels from OpenCV `BGR` to `RGB`.
5. Stack into a `uint8` NumPy array of shape `(16, 128, 128, 3)` and save as `.npy` under `data/processed/sequences/{split}/{label}/`.
6. At load time (`VideoDataset.__getitem__` and `extract_frames`), cast to `float32`, normalize pixel intensities by dividing by `255.0` to `[0.0, 1.0]`, and permute dimensions from `(T, H, W, C)` to PyTorch `(T, C, H, W)`.

---

## 9. Training Methodology

Implemented in [`src/train_model.py`](src/train_model.py):

| Hyperparameter / Setting | Value |
| :--- | :--- |
| Optimizer | `Adam` |
| Learning Rate | `0.001` |
| Loss Function | `nn.CrossEntropyLoss()` |
| Class Balancing | `WeightedRandomSampler` (`weight = 1.0 / class_count`, `replacement=True`, `num_samples=140`) |
| Batch Size | `4` |
| Epochs | `15` |
| Sequence Length & Size | `16` frames × `128 × 128` RGB |
| Hardware Acceleration | Apple Silicon `mps` if available, else `cpu` |
| Checkpointing | Save `model.state_dict()` to `outputs/cnn_lstm_best.pth` whenever validation loss improves |

### Validation Threshold Calibration ([`src/tune_threshold.py`](src/tune_threshold.py))

Because probability outputs showed an upward shift across classes (mean test accident probability: `0.5889` for Normal vs. `0.6900` for Accident), thresholds from `0.30` to `0.80` (step `0.05`) were evaluated on the 29-clip validation set to maximize **balanced accuracy**:

- At default threshold **`0.50`**: Validation Accuracy = `0.759`, Balanced Accuracy = `0.695`
- At selected threshold **`0.55`**: Validation Accuracy = `0.724`, **Balanced Accuracy = `0.721`** (Validation Confusion Matrix: `TN=5, FP=2, FN=6, TP=16`)

---

## 10. Accident Detection Workflow

During inference ([`src/predict_video.py`](src/predict_video.py) and [`app.py`](app.py)):

1. **Input Video**: Accepts `.mp4`, `.avi`, `.mov`, or `.mkv` clips (temporary file cleanup handled automatically in Streamlit).
2. **Frame Extraction**: Uniformly samples 16 frames, resizes to `128×128`, converts `BGR → RGB`, scales to `[0, 1]`, and adds batch dimension `(1, 16, 3, 128, 128)`.
3. **Model Forward Pass**: Loads `outputs/cnn_lstm_best.pth` (`weights_only=True`) in `eval()` mode under `torch.no_grad()` and computes softmax probabilities `[P(Normal), P(Accident)]`.
4. **Thresholded Classification**: Predicts **`Accident`** if `P(Accident) >= 0.55`, else **`Normal`**, returning both class probabilities and the active decision threshold.

---

## 11. Technologies & Libraries

| Category | Technology | Purpose |
| :--- | :--- | :--- |
| Language | **Python 3.9+** | Core pipeline & web app |
| Deep Learning | **PyTorch (`torch`)** | `CNNLSTM` model, training loop, MPS/CPU inference |
| Computer Vision | **OpenCV (`opencv-python`)** | Video decoding, frame seeking, resizing, color conversion |
| Numerical Computing | **NumPy (`numpy`)** | Frame sequence arrays and uniform temporal indexing |
| Evaluation | **scikit-learn (`scikit-learn`)** | Classification report, confusion matrix, balanced accuracy |
| Web Interface | **Streamlit (`streamlit`)** | Browser-based video upload and prediction prototype |

---

## 12. Installation Instructions

```bash
# 1. Clone the repository
git clone https://github.com/divyadhars1909/Road-Accident-Detection-Using-Deep-Learning.git
cd Road-Accident-Detection-Using-Deep-Learning

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 13. Execution Instructions

### Option A — Run Inference Immediately (Pretrained Model Included)

The trained checkpoint (`outputs/cnn_lstm_best.pth`, 128 KB) is included, so you can run inference on any video clip immediately without downloading the training dataset:

**1. Interactive Streamlit Web App**
```bash
streamlit run app.py
```
Upload an `.mp4`, `.avi`, `.mov`, or `.mkv` video clip and click **Analyze Video**.

**2. Command-Line Video Prediction**
```bash
python src/predict_video.py "path/to/your_video.mp4"
```
Example output (run on `RoadAccidents008_x264.mp4`):
```text
Video: RoadAccidents008_x264.mp4
Prediction: Accident
Normal probability: 16.09%
Accident probability: 83.91%
Decision threshold: 0.55

Note: Experimental clip-level prediction, not real-time detection.
```

---

### Option B — Full Training & Evaluation Pipeline (Requires UCF-Crime Subset)

1. Download the UCF-Crime `Anomaly-Videos-Part-3` (`RoadAccidents`) and `Normal_Videos_for_Event_Recognition` archives from the official [UCF-Crime dataset page](https://www.crcv.ucf.edu/projects/real-world/) and place them under:
   ```text
   data/raw/Anomaly-Videos-Part-3/RoadAccidents/*.mp4
   data/raw/Normal_Videos_for_Event_Recognition/*.mp4
   ```
2. Run the pipeline scripts from the **project root directory**:
   ```bash
   # Verify raw videos and decoding
   python src/check_videos.py

   # (Optional) Regenerate stratified 70/15/15 split CSV
   python src/split_dataset.py

   # (Optional) Run 5-video-per-class pilot preprocessing
   python src/prepare_sequences.py

   # Extract 16-frame sequences for train/validation/test splits
   python src/preprocess_split.py

   # Verify extracted .npy sequence counts and shapes
   python src/verify_sequences.py

   # Train CNN-LSTM and save best validation checkpoint
   python src/train_model.py

   # Tune decision threshold on validation split
   python src/tune_threshold.py

   # Evaluate saved model on hold-out test split (threshold = 0.55)
   python src/evaluate_saved_model.py

   # Inspect per-clip test probabilities and split-level probability stats
   python src/check_probabilities.py
   python src/diagnose_model.py
   ```

---

## 14. Results & Evaluation Metrics

All metrics below were measured directly from the saved checkpoint [`outputs/cnn_lstm_best.pth`](outputs/cnn_lstm_best.pth) on the unseen **hold-out test split** (`31` videos: `23` Accident, `8` Normal) at the validation-selected threshold of **`0.55`** using [`src/evaluate_saved_model.py`](src/evaluate_saved_model.py):

### Hold-Out Test Performance (`n = 31`, Threshold = `0.55`)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Normal** (`0`) | 0.50 | 0.62 | 0.56 | 8 |
| **Accident** (`1`) | 0.86 | 0.78 | 0.82 | 23 |
| **Macro Avg** | 0.68 | 0.70 | 0.69 | 31 |
| **Weighted Avg** | 0.76 | 0.74 | 0.75 | 31 |

- **Overall Test Accuracy:** `74.2%` (`23 / 31`)
- **Balanced Test Accuracy:** `70.4%`

### Test Confusion Matrix

| Actual \ Predicted | Predicted Normal | Predicted Accident |
| :--- | :---: | :---: |
| **Actual Normal** (`n = 8`) | **5** (TN) | **3** (FP) |
| **Actual Accident** (`n = 23`) | **5** (FN) | **18** (TP) |

### Split-Level Predicted Accident Probability Diagnostics ([`src/diagnose_model.py`](src/diagnose_model.py))

| Split | Class | Clips | Mean P(Accident) | Min | Max |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Train** | Normal | 35 | 0.5636 | 0.4339 | 0.8611 |
| **Train** | Accident | 105 | 0.6472 | 0.4227 | 0.8881 |
| **Validation** | Normal | 7 | 0.5328 | 0.4560 | 0.7338 |
| **Validation** | Accident | 22 | 0.6433 | 0.4528 | 0.8730 |
| **Test** | Normal | 8 | 0.5889 | 0.5004 | 0.7802 |
| **Test** | Accident | 23 | 0.6900 | 0.4903 | 0.8817 |

---

## 15. Visualizations & Demo Interface

### Evaluation Charts (Generated Directly from `outputs/cnn_lstm_best.pth`)

![CNN-LSTM Evaluation Summary](results/evaluation_summary.png)

*Left: Validation accuracy vs. balanced accuracy across thresholds `0.30–0.80` (peak balanced accuracy `0.721` at `0.55`). Center: Hold-out test confusion matrix (`n = 31`). Right: Test-set predicted accident probability distributions by true class.*

### Interactive Streamlit App (`app.py`)

Launching `streamlit run app.py` provides a clean browser UI allowing users to:
- Upload `.mp4`, `.avi`, `.mov`, or `.mkv` video clips and preview playback in-browser.
- Run inference on demand with status feedback and explicit research-prototype disclaimers.
- View the predicted class (`Accident` / `Normal`), calibrated softmax probabilities, and active decision threshold (`0.55`).

---

## 16. Limitations

- **Small Dataset & Class Imbalance:** Training on 140 clips (105 Accident, 35 Normal) and testing on 31 clips (only 8 Normal) yields high variance in Normal-class metrics (`Precision = 0.50`, `Recall = 0.62`).
- **Domain Shift in Normal Surveillance Footage:** UCF-Crime's `Normal_Videos_for_Event_Recognition` includes general surveillance environments (including indoor/non-traffic cameras), whereas `RoadAccidents` depicts outdoor road traffic. The CNN may partially rely on background/scene cues rather than collision motion alone.
- **Coarse Uniform Temporal Sampling:** Sampling 16 evenly spaced frames across an entire video can miss brief collision moments in long CCTV recordings.
- **Lightweight From-Scratch Backbone:** A 2-layer scratch CNN (`30,306` parameters) trained at `128×128` resolution has limited spatial representation compared to pretrained backbones.
- **Clip-Level Only (Not Real-Time):** The system classifies complete uploaded clips rather than streaming live RTSP feeds or localizing exact accident timestamps/bounding boxes.
- **Probability Calibration:** Raw softmax probabilities cluster above `0.50` across both classes, making threshold calibration essential and indicating that probabilities should not be interpreted as calibrated confidence scores.

---

## 17. Future Enhancements

- **Domain-Matched Normal Road Traffic Data:** Replace general surveillance normal clips with normal road/highway traffic CCTV footage to eliminate scene-background shortcut learning.
- **Pretrained Spatiotemporal Backbones:** Upgrade the scratch 2-layer CNN to a pretrained encoder (e.g., `ResNet-18`, `MobileNetV3`, `EfficientNet`) or 3D/video architectures (`R(2+1)D`, `SlowFast`, `TimeSformer`, `VideoMAE`).
- **Sliding-Window Temporal Localization:** Process long CCTV streams in overlapping short clips (e.g., 2–4 seconds) to localize exact accident onset frames and enable near-real-time monitoring.
- **Object Detection & Tracking Integration:** Combine vehicle detection/tracking (e.g., YOLO + ByteTrack) with trajectory/velocity anomalies for interpretable crash detection.
- **Data Augmentation & Regularization:** Introduce temporal jittering, random horizontal flips, color jitter, dropout, and learning-rate scheduling to improve generalization.
- **Probability Calibration & Cross-Validation:** Apply temperature scaling / Platt scaling and stratified k-fold cross-validation for more robust metric estimates.

---

## 18. Project Structure

```text
Road-Accident-Detection-Using-Deep-Learning/
├── app.py                          # Streamlit web demo for clip-level CCTV inference
├── requirements.txt                # Core Python dependencies
├── LICENSE                         # MIT License
├── .gitignore                      # Excludes raw videos, .npy caches, venv, macOS files
├── README.md                       # Project documentation
├── docs/
│   └── architecture.md             # Layer-by-layer CNN-LSTM & tensor flow specification
├── data/
│   └── processed/
│       └── video_split.csv         # Reproducible 70/15/15 stratified train/val/test manifest
├── outputs/
│   └── cnn_lstm_best.pth           # Saved PyTorch CNN-LSTM checkpoint (128 KB, 30,306 params)
├── results/
│   └── evaluation_summary.png      # Validation threshold sweep, test confusion matrix & prob plot
└── src/
    ├── __init__.py                 # Package initializer
    ├── check_videos.py             # Raw dataset video count, resolution, FPS & decode check
    ├── split_dataset.py            # Stratified 70/15/15 per-class split generator (seed=42)
    ├── prepare_sequences.py        # Pilot preprocessing (5 videos/class → .npy sequences)
    ├── preprocess_split.py         # Full dataset 16×128×128 RGB sequence extractor
    ├── verify_sequences.py         # Verifies preprocessed .npy counts and tensor shapes
    ├── train_model.py              # Class-balanced CNN-LSTM training & best checkpoint saving
    ├── tune_threshold.py           # Validation threshold sweep optimizing balanced accuracy
    ├── evaluate_saved_model.py     # Hold-out test evaluation at threshold 0.55
    ├── check_probabilities.py      # Per-clip test accident probability inspection
    ├── diagnose_model.py           # Split-wise (train/val/test) probability summary diagnostics
    └── predict_video.py            # Standalone CLI video inference & shared model/preprocessing
```

---

## 19. Maintainer & Attribution

This repository is independently maintained for ongoing development under **`divyadhars1909`**, based on the original project created by **Siddesh Sonawane**.

- **Current Maintainer:** **Divya Dharshini k** — GitHub: [https://github.com/divyadhars1909](https://github.com/divyadhars1909)
- **Original Project Creator:** **Siddesh Sonawane** — GitHub: [https://github.com/siddhesh8989](https://github.com/siddhesh8989)

---

*If you found this project helpful, feel free to explore the code or open an issue for feedback and discussion.*
