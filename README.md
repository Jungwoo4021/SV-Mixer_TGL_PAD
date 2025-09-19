
# SV-Mixer: MLP-based Transformer Alternative Architecture for Self-Supervised Model Compression in Speaker Verification

> [📄 Paper (PDF)↗](./assets/paper.pdf) | 📅 Conference: ICASSP 2026 (Under review)  
> 🚀 Now available on **PyTorch Hub**!  
> ⚡ Built with **PyTorch Lightning**

## 🔍 Overview

### Problem

Transformer-based SSL models achieve strong performance but are computationally heavy, making deployment on mobile/embedded devices challenging.

### Solution

Propose a cross-architecture knowledge distillation (KD) framework to transfer knowledge from Transformer teachers to attention-free student models (SV-Mixer).

### Key Contributions

- Task-Guided Learning (TGL): Aggregates intermediate teacher layers into speaker-discriminative signals.

- Proxy-Aligned Distillation (PAD): Aligns frame-level covariance structures to bridge Transformer–MLP discrepancies.

- Results: Achieves 8–18% EER reduction compared to the original SV-Mixer on VoxCeleb, VoxSRC, and VOiCES

## 📥 Model Download

Please download them from the official repository:
[SV-Mixer GitHub](https://github.com/Jungwoo4021/SV-Mixer)

Pretrained **SV-Mixer models** are also available via **Torch Hub**:

```python
import torch
model = torch.hub.load("Jungwoo4021/SV-Mixer", "large", pretrained=True)
```

## ▶️ Run

Run the main training script:

```bash
python scripts/main.py
```

For detailed usage and training options, please refer to the
[SV-Mixer training quide](https://github.com/Jungwoo4021/SV-Mixer/tree/main/experiments/train).

## 📎 Citation

```bash
@article{svmixer2025,
  title     = {},
  author    = {},
  journal   = {},
  year      = {},
  note      = {}
}
```

## 🛡️ License

This project is licensed under the MIT License
