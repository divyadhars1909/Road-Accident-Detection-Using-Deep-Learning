# System Architecture & Tensor Flow

This document details the exact neural network architecture, tensor shapes, and data pipeline implemented in this repository.

## 1. End-to-End Pipeline

```mermaid
flowchart LR
    A[Raw CCTV Video<br/>MP4 / AVI / MOV / MKV] --> B[Uniform Frame Sampler<br/>16 evenly spaced frames]
    B --> C[Resize & Color Convert<br/>128×128 BGR → RGB]
    C --> D[Normalization<br/>float32 / 255.0<br/>Shape: B × 16 × 3 × 128 × 128]
    D --> E[2D CNN Spatial Encoder<br/>Shared across 16 frames<br/>Output: B × 16 × 32]
    E --> F[Unidirectional LSTM<br/>hidden_size = 64<br/>Final hidden: B × 64]
    F --> G[Linear Classifier<br/>64 → 2 logits]
    G --> H[Softmax + Threshold<br/>P(Accident) ≥ 0.55]
    H --> I[Prediction<br/>Accident or Normal]
```

## 2. Layer-by-Layer Model Specification (`CNNLSTM`)

Implemented identically in [`src/train_model.py`](../src/train_model.py) and [`src/predict_video.py`](../src/predict_video.py):

| Stage | Layer / Operation | Input Shape | Output Shape | Parameters |
| :--- | :--- | :--- | :--- | ---: |
| Reshape | Merge batch & time `(B, T, C, H, W)` | `(B, 16, 3, 128, 128)` | `(B·16, 3, 128, 128)` | 0 |
| Spatial Block 1 | `Conv2d(3 → 16, k=3, p=1)` + `ReLU` + `MaxPool2d(2)` | `(B·16, 3, 128, 128)` | `(B·16, 16, 64, 64)` | 448 |
| Spatial Block 2 | `Conv2d(16 → 32, k=3, p=1)` + `ReLU` + `MaxPool2d(2)` | `(B·16, 16, 64, 64)` | `(B·16, 32, 32, 32)` | 4,640 |
| Spatial Pooling | `AdaptiveAvgPool2d((1, 1))` + Reshape | `(B·16, 32, 32, 32)` | `(B, 16, 32)` | 0 |
| Temporal Encoder | `LSTM(input=32, hidden=64, batch_first=True)` | `(B, 16, 32)` | `h_n: (1, B, 64)` | 25,088 |
| Classification Head | `Linear(64 → 2)` on `h_n[-1]` | `(B, 64)` | `(B, 2)` | 130 |
| **Total** | **Trainable Parameters** | — | — | **30,306** |

- **Checkpoint size**: `128 KB` (`outputs/cnn_lstm_best.pth`, saved as PyTorch `state_dict`)
- **Label mapping**: `0 = Normal`, `1 = Accident`
- **Decision rule**: `Accident` if `softmax(logits)[1] >= 0.55`, otherwise `Normal`

## 3. Data Split & Class Imbalance Handling

- **Source subset**: 200 CCTV videos from **UCF-Crime** (`150 RoadAccidents`, `50 Normal_Videos_for_Event_Recognition`), creating a **3:1 class imbalance**.
- **Stratified per-class split** (`src/split_dataset.py`, `random.seed(42)`, `70% / 15% / 15%`):
  - `train`: 140 clips (105 Accident, 35 Normal)
  - `validation`: 29 clips (22 Accident, 7 Normal)
  - `test`: 31 clips (23 Accident, 8 Normal)
- **Training mitigation**: `WeightedRandomSampler` assigns inverse class-frequency weights (`1 / class_count`) with replacement (`num_samples=140`) alongside standard `CrossEntropyLoss`.
- **Post-training threshold calibration**: `src/tune_threshold.py` evaluates thresholds `0.30–0.80` (step `0.05`) on the validation split to maximize **balanced accuracy**, selecting **`0.55`**.
