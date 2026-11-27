# Pneumonia Detection & Localization Using Improved Faster R-CNN

An improved two-stage Faster R-CNN framework for detecting and localizing pneumonia opacities in chest X-rays from the [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge) dataset, built with a custom dilated ResNet-50 backbone, learnable weighted multi-scale FPN, Gaussian Soft-NMS, and post-training Grad-CAM explainability.

![Detection and Grad-CAM Sample](results/detection_gradcam_sample.jpg)

## Key Improvements

- **Anatomically Constrained Augmentation** — Box-aware 4-corner affine transforms (`±5°` rotation, `≤2%` translation), brightness/contrast jitter (`[0.9, 1.1]`), CLAHE normalization, and no vertical flipping.
- **Improved DeepConv-DilatedNet + Weighted FPN** — ResNet-50 extended with strided dilated stages (`C2`–`C6`, `128×128` down to `8×8`) and a learnable fast-normalized weighted top-down FPN (`P2`–`P6`, 256 ch).
- **Soft-NMS & Grad-CAM Explainability** — Gaussian Soft-NMS (`σ = 0.5`) to preserve adjacent bilateral lesions, paired with post-training Grad-CAM attribution hooked to FPN `P4`.

## Pipeline

```text
DICOM X-Ray → CLAHE + Augmentation → DeepConv-DilatedNet (C2–C6) → Weighted FPN (P2–P6) → RPN + RoIAlign → Soft-NMS + Grad-CAM
```

## Results

Trained on NVIDIA Tesla T4 (512×512 resolution, AMP FP16, SGD + Cosine Annealing). Detailed logs, history, and JSON summaries are stored in [`results/`](results/).

| Split / Artifact | AP@0.4 | AP@0.5 | AP@0.6 | AP@0.7 | mAP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Validation Best — 5-Epoch Run ([`training_history.csv`](results/training_history.csv)) | 0.2189 | 0.1320 | 0.0552 | 0.0099 | **0.1040** |
| Test Subset (500 imgs) — 3-Epoch Run ([`metrics.json`](results/metrics.json)) | 0.1950 | 0.0627 | 0.0175 | 0.0027 | **0.0695** |

<table>
  <tr>
    <td><img src="results/training_loss.png" alt="Training Loss Curve" /></td>
    <td><img src="results/validation_map.png" alt="Validation mAP Progression" /></td>
  </tr>
</table>

## Repository Structure

```text
.
├── phase3_training.py                     # Model architecture, augmentation, training & evaluation
├── inference.py                           # Checkpoint inference, GT vs. Pred plots & Grad-CAM
├── requirements.txt                       # Python dependencies
├── docs/
│   ├── Pneumonia_Detection_Report.pdf     # Project report & literature review
│   └── Pneumonia_Detection_Presentation.pdf # Presentation slides
└── results/
    ├── detection_gradcam_sample.jpg       # Qualitative detection + Grad-CAM visualization
    ├── training_loss.png                  # Loss curves
    ├── validation_map.png                 # Validation mAP progression
    ├── training_history.csv               # Epoch-wise training & validation metrics
    ├── metrics.json                       # Test subset evaluation metrics
    ├── final_summary.json                 # Run configuration & summary
    └── training.log                       # Training run log
```

## Quick Start

```bash
pip install -r requirements.txt
```

1. **Train & Evaluate** (downloads RSNA data via Kaggle API if not present in `~/pneumonia_data`):
   ```bash
   python phase3_training.py
   ```
2. **Run Inference & Grad-CAM** (in JupyterLab or standalone Python):
   ```bash
   python inference.py
   ```

## Documentation

- [Project Report (PDF)](docs/Pneumonia_Detection_Report.pdf)
- [Presentation Slides (PDF)](docs/Pneumonia_Detection_Presentation.pdf)

## Contributors

- **AM Yeeshu** — [@codic-yeeshu](https://github.com/codic-yeeshu)
- **Rhythm Jain** — [@rhythm8877](https://github.com/rhythm8877)
- **Ritik Raj** — [@ritikraj2425](https://github.com/ritikraj2425)
