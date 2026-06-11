# SmartFall — GRU-based Fall Detection

A lightweight fall detection system using a **Gated Recurrent Unit (GRU)** neural network trained on 6-axis IMU sensor data from the [MobiFall v2.0](https://www.kaggle.com/datasets/kmknation/mobifall-dataset-v20) dataset.

---

## Overview

Falls are a leading cause of injury, especially among the elderly. **SmartFall** uses smartphone accelerometer and gyroscope readings to detect falls in real-time. The model processes short sliding windows of sensor data and classifies each window as **fall** or **non-fall** (Activities of Daily Living).

### Key Results

| Metric | Value |
|---|---|
| **Test Accuracy** | 95.79% |
| **Precision** | 0.9753 |
| **Recall** | 0.9396 |
| **F1 Score** | 0.9571 |

Confusion Matrix (on test set):

```
              Predicted
              Non-Fall    Fall
Actual Non-Fall  18513      451
Actual Fall       1145    17819
```

---

## Repository Structure

```
Smartfall/
├── README.md                                         # This file
├── model.py                                          # Clean GRU model implementation
├── train.py                                          # Training + evaluation script
├── SmartFall_gru.pth                                 # Trained model weights
└── SmartFall_GRU_Classification_final (1).ipynb      # Original Jupyter notebook
```

---

## Dataset

**MobiFall v2.0** — a publicly available dataset of smartphone sensor recordings collected from 11 subjects performing 13 different activities (4 fall types + 9 ADL types).

- **Fall types (positive class):** FOL (Forward Lying), FKL (Front Knees Lying), BSC (Back Sitting Chair), SDL (Sideward Lying)
- **ADL types (negative class):** STU (Standing Up), STD (Sitting Down), WAL (Walking), SCH (Stair Climbing), JUM (Jumping), STN (Standing), JOG (Jogging), CSO (Car Step Out), CSI (Car Step In)

**Sensors used:** 3-axis accelerometer + 3-axis gyroscope (6 channels total)

The dataset is available on Kaggle:  
👉 [MobiFall Dataset v2.0](https://www.kaggle.com/datasets/kmknation/mobifall-dataset-v20)

---

## Model Architecture

```
GRUNet(
  (gru): GRU(input_size=40, hidden_size=256, num_layers=2, batch_first=True)
  (relu): ReLU()
  (fc):  Linear(in_features=256, out_features=2)
)
```

### Design Details

| Component | Details |
|---|---|
| **Input shape** | `(batch, 6, 40)` — 6 sensor channels × 40 timesteps |
| **GRU layers** | 2 stacked layers, 256 hidden units each |
| **Activation** | ReLU on last hidden state |
| **Classifier** | Single fully-connected layer → 2 logits |
| **Output** | `[non-fall logit, fall logit]` |
| **Parameters** | ~920 K trainable parameters |

### Data Pipeline

1. **Load** raw accelerometer & gyroscope `.txt` files from MobiFall
2. **Resample** both sensors to a common 100 Hz grid (10 ms intervals)
3. **Merge** acc + gyro into 6-channel time series per recording
4. **Sliding window** of size 40 (= 400 ms at 100 Hz) with stride 1
5. **Label** each window: *fall* if **any** timestep in the window is a fall event
6. **Recording-level split** (70% train / 10% val / 20% test) — no data leakage across recordings
7. **Class balancing** via random undersampling of the majority class

### Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 1 × 10⁻⁴ |
| LR schedule | Cyclic cosine annealing (`t_max = 2 × steps_per_epoch`) |
| Batch size | 32 |
| Max epochs | 40 |
| Early stopping | patience = 15 epochs |
| Loss function | Cross-Entropy |

---

## Getting Started

### Prerequisites

```bash
pip install torch numpy pandas scikit-learn tqdm kagglehub matplotlib
```

> **GPU is recommended.** Training runs in ~4 minutes on a T4 GPU.

### Train the Model

The training script will **automatically download** the MobiFall dataset via `kagglehub` if you don't provide a path:

```bash
python train.py
```

Or point to a local copy of the data:

```bash
python train.py --data-path /path/to/mobifall-dataset-v20
```

**All available flags:**

```
--data-path     Path to MobiFall dataset root (auto-downloads if omitted)
--output-dir    Directory to save the model (default: .)
--epochs        Max training epochs (default: 40)
--lr            Learning rate (default: 1e-4)
--batch-size    Batch size (default: 32)
--hidden-dim    GRU hidden dimension (default: 256)
--n-layers      Number of GRU layers (default: 2)
--window-size   Sliding window size (default: 40)
--patience      Early stopping patience (default: 15)
```

### Load the Trained Model

```python
from model import load_model

model = load_model("SmartFall_gru.pth", device="cpu")

# Inference example
import torch
sample = torch.randn(1, 6, 40)  # (batch, channels, window)
logits = model(sample)
prediction = logits.argmax(dim=1).item()
print("Fall detected!" if prediction == 1 else "Normal activity")
```

### Run the Notebook

Open `SmartFall_GRU_Classification_final (1).ipynb` in Jupyter / Google Colab for an interactive walkthrough of the full pipeline including visualizations.

---

## How It Works

```
┌─────────────┐    ┌──────────────┐    ┌──────────┐    ┌────────┐
│ 6-axis IMU  │───▶│ Sliding      │───▶│ GRU      │───▶│ Fall / │
│ Sensor Data │    │ Window (40)  │    │ Network  │    │ No Fall│
└─────────────┘    └──────────────┘    └──────────┘    └────────┘
  acc_x, acc_y,      400ms chunks       2-layer GRU      Binary
  acc_z, gyro_x,     @ 100 Hz           + FC head        class
  gyro_y, gyro_z
```

1. Smartphone sensors continuously capture acceleration and angular velocity
2. Readings are segmented into 400 ms overlapping windows (40 samples @ 100 Hz)
3. Each window is fed through the GRU which captures temporal patterns
4. The final hidden state is classified as fall (1) or non-fall (0)

---

## Classification Report

```
              precision    recall  f1-score   support

     Non-Fall     0.94      0.98      0.96     18964
         Fall     0.98      0.94      0.96     18964

     accuracy                         0.96     37928
    macro avg     0.96      0.96      0.96     37928
 weighted avg     0.96      0.96      0.96     37928
```

---

## License

This project is for academic and research purposes.

## Acknowledgments

- **MobiFall Dataset** — Vavoulas et al., [MobiFall: A dataset of simulated human falls](https://www.kaggle.com/datasets/kmknation/mobifall-dataset-v20)
- Built with [PyTorch](https://pytorch.org/)
