# Automated Glaucoma Assessment (PID — Group 2)

**Course:** Procesamiento de Imágenes Digitales (PID) — Universidad de Sevilla  
**Group 2:** Konstantinos Peridis, Paula Benítez Baeza

---

## Overview

This project implements and evaluates an unsupervised classical digital image processing pipeline for optic disk (OD) and optic cup (OC) segmentation and glaucoma prescreening.

- **Method:** G. D. Joshi, J. Sivaswamy, and S. R. Krishnadas, *"Optic Disk and Cup Segmentation From Monocular Color Retinal Images for Glaucoma Assessment"*, IEEE Trans. Medical Imaging, Vol. 30, No. 6, pp. 1192–1205, June 2011.
- **Dataset:** **DRISHTI-GS** (`data/DRISHTI-GS/`), comprising 101 full-resolution fundus scans (`50 Training`, `51 Test`) with 4-specialist `SoftMap` masks and `cdrValues.txt` annotations. Kaggle reference code was inspected only at the start to understand the dataset layout and annotation schemas; all pipeline and evaluation code is original.

---

## Quantitative Results (All 101 DRISHTI-GS Scans)

| Evaluation Layer | Measured Result (Unmodified Pipeline) |
| :--- | :--- |
| **ROI Localization** | **100.0%** (`101/101`) inside GT disk · `9.12 ± 9.69 px` center offset · `99.96%` GT disk captured |
| **Optic Disk (OD)** | **0.954 ± 0.034 Dice** (`0.914 IoU`, `0.971` Prec, `0.941` Rec, `20.88 px` $\text{HD}_{95}$) · matches `≥1/4` expert union (`0.955`) |
| **Optic Cup (OC)** | **0.757 ± 0.123 Dice** (`0.622 IoU`, `0.866` Prec, `0.724` Rec, `61.35 px` $\text{HD}_{95}$) · Glaucoma under-segmented (`0.955`/`0.683`) vs. Normal over-segmented (`0.665`/`0.819`) |
| **Clinical `vCDR` & ROC** | Overall `vCDR` MAE `0.130 ± 0.077` (`RMSE 0.151`, `r = 0.603`) · **ROC-AUC = `0.775`** (vs. `0.924` 4-expert GT `vCDR`) |

---

## Repository Structure

```text
pid-group-2/
├── data/
│   └── DRISHTI-GS/                           # 101 fundus scans (Training/ & Test/) and 4-expert GT masks
├── docs/
│   ├── figures/                              # Figures embedded in docs/documentacion.tex
│   ├── documentacion.tex                     # Technical report source
│   ├── documentacion.pdf                     # Compiled 16-page technical report
│   ├── presentacion.pptx                     # Presentation slide deck (source)
│   └── presentacion.pdf                      # Presentation slide deck (PDF)
├── notebooks/
│   ├── PID_ODandCupSegmentation.ipynb        # Classical OD/OC segmentation & vCDR pipeline
│   └── PID_MaskAccuracyEvaluation.ipynb      # Full-resolution 101-image mask evaluation & 8-stage debugger
├── results/
│   ├── figures/                              # Generated diagnostic strips & evaluation plots
│   └── mask_evaluation_per_image.csv         # Per-image scalar metrics across all 101 eyes
├── src/
│   └── mask_evaluation.py                    # AST/sys.setprofile evaluation & plotting module (imported by notebook)
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Setup & Usage

Requires **Python 3.10+** (tested on **Python 3.12.14**):

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

1. **Segmentation & single-image demo:** Run `notebooks/PID_ODandCupSegmentation.ipynb` (`assess_glaucoma(image_path, visualize=True)`).
2. **Full 101-image evaluation & debugger:** Run `notebooks/PID_MaskAccuracyEvaluation.ipynb`, which imports `src/mask_evaluation.py` (library module, no CLI entrypoint) to reproduce all metrics, `results/mask_evaluation_per_image.csv`, and plots under `results/figures/`.
