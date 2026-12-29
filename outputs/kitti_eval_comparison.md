# VisionTrack — Pretrained vs Fine-Tuned Model Evaluation

| Metric | Pretrained Baseline | Fine-Tuned Custom | Delta |
|---|---:|---:|---:|
| **mAP@50** | 0.2753 | 0.8706 | +0.5953 |
| **mAP@50:95** | 0.1420 | 0.5988 | +0.4568 |
| **Precision** | 0.3562 | 0.9047 | +0.5485 |
| **Recall** | 0.3326 | 0.7998 | +0.4672 |
| **Model Size (MB)** | 5.29 | 5.17 | - |

## Per-Class AP@50 Comparison

| Class | Baseline AP@50 | Fine-Tuned AP@50 | Delta |
|---|---:|---:|---:|
| `bus` | 0.0760 | 0.9074 | +0.8314 |
| `car` | 0.7240 | 0.9442 | +0.2202 |
| `cyclist` | 0.0033 | 0.8194 | +0.8161 |
| `pedestrian` | 0.4618 | 0.7393 | +0.2775 |
| `truck` | 0.1114 | 0.9429 | +0.8315 |
