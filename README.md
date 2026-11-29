# Automated Glaucoma Assessment (PID — Group 2)

**Course:** Procesamiento de Imágenes Digitales (PID) — Universidad de Sevilla  
**Group 2:** Konstantinos Peridis, Paula Benítez Baeza

---

## Paper and Database

Our project implements and evaluates a classical digital image processing pipeline for optic disk (OD) and optic cup (OC) segmentation and glaucoma prescreening.

- **Database:** **DRISHTI-GS** (*Retinal image dataset for optic nerve head segmentation*), comprising 101 full-resolution fundus scans (`50 Training`, `51 Test`) with 4-specialist `SoftMap` masks and `cdrValues.txt` clinical annotations.
- **Reference Paper:** G. D. Joshi, J. Sivaswamy, and S. R. Krishnadas, *"Optic Disk and Cup Segmentation From Monocular Color Retinal Images for Glaucoma Assessment"*, IEEE Transactions on Medical Imaging, Vol. 30, No. 6, pp. 1192–1205, June 2011.
- **Learning Reference:** Reference code from the Kaggle page of the DRISHTI-GS dataset is used for learning purposes.

---

## Current Status

We have completed the **Full 101-Image Mask Evaluation & Documentation** without modifying or reimplementing the original segmentation pipeline.

### Work Completed So Far
- **Segmentation Pipeline (`notebooks/PID_ODandCupSegmentation.ipynb`):** End-to-end classical DIP pipeline covering eroded-FOV OD localization, 3-channel Red/Gabor/local-std feature maps, localized vector-valued Chan–Vese OD segmentation + ellipse smoothing, CIE $L^*a^*b^*$ pallor + Rutovitz Crossing-Number ($CN \le 2$) *r-bend* spline cup segmentation, `vCDR`/`aCDR` calculation, and portable `_data_root` dataset discovery.
- **Mask Evaluation Suite (`src/mask_evaluation.py` & `notebooks/PID_MaskAccuracyEvaluation.ipynb`):** Parses all 8 functions from `PID_ODandCupSegmentation.ipynb` read-only via AST, executes `assess_glaucoma` directly under `sys.setprofile` to capture exact crop coordinates and internal variables without duplicating logic, projects `400×400` masks back to full native scan resolution, and exports `results/mask_evaluation_per_image.csv` plus diagnostic figures.
- **Documentation (`docs/main.tex` & `docs/main.pdf`):** Technical LaTeX report with unified 101-image tables, Precision/Recall/Dice/$\text{HD}_{95}$ methodology, 8-stage visual debugger figures, Conclusions, Self-Evaluation, AI traceability, and project time log.

### Headline Quantitative Results (All 101 DRISHTI-GS Images)

| Evaluation Layer | Measured Result (Unmodified Segmentation Pipeline) |
| :--- | :--- |
| **ROI Localization** | **100.0%** (`101/101`) hit inside GT disk · `9.12 ± 9.69 px` center offset · `99.96%` GT disk captured |
| **Optic Disk (OD)** | **0.954 ± 0.034 Dice** (`0.914 IoU`, `0.971` Prec, `0.941` Rec, `20.88 px` $\text{HD}_{95}$) · matches `>=1/4` specialist union (`0.955`) |
| **Optic Cup (OC)** | **0.757 ± 0.123 Dice** (`0.622 IoU`, `0.866` Prec, `0.724` Rec, `61.35 px` $\text{HD}_{95}$) · Glaucoma under-segmented (`0.955` Prec / `0.683` Rec) vs. Normal over-segmented (`0.665` Prec / `0.819` Rec) |
| **Clinical `vCDR` & ROC** | Overall `vCDR` MAE `0.130 ± 0.077` (`RMSE 0.151`, `r = 0.603`) · **ROC-AUC = `0.775`** (vs. `0.924` 4-expert GT `vCDR`) |

---

## Work Objectives and Planning

- **Phase 1 (Completed):** Literature review, DRISHTI-GS schema inspection, repository setup.
- **Phase 2 (Completed):** Classical DIP prototype in `PID_ODandCupSegmentation.ipynb` and initial LaTeX documentation (`docs/main.tex`).
- **Phase 3 (Completed):** Full-resolution 101-image SoftMap mask evaluation, 360° radial / $\text{HD}_{95}$ / ROC analysis, 8-stage *r-bend* visual debugger, and updated technical documentation.
- **Phase 4 (Upcoming):** Final report polish, final presentation slides, and live classroom demo rehearsal.

---

## Repository Structure

```text
pid-group-2/
├── data/
│   └── DRISHTI-GS/
│       ├── Training/                         # 50 training retinal images (GLAUCOMA / NORMAL) and expert GT masks
│       └── Test/                             # 51 test retinal images (glaucoma / normal) and expert Test_GT masks
├── docs/
│   ├── figures/                              # Figures embedded in the LaTeX report
│   ├── main.tex                              # Main LaTeX technical report
│   └── main.pdf                              # Compiled PDF technical report
├── notebooks/
│   ├── PID_ODandCupSegmentation.ipynb        # Core classical DIP segmentation & vCDR pipeline
│   └── PID_MaskAccuracyEvaluation.ipynb      # Full-resolution 101-image mask evaluation & visual debugger
├── results/
│   ├── figures/                              # Output evaluation plots, difference strips, and debug figures
│   └── mask_evaluation_per_image.csv         # Per-image scalar metrics across all 101 eyes
├── src/
│   └── mask_evaluation.py                    # Read-only AST/profiler evaluation & visualization suite
├── .gitignore
├── README.md
└── requirements.txt                          # Python dependencies
```

---

## Environment Setup & Usage

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

1. Run `notebooks/PID_ODandCupSegmentation.ipynb` to execute the segmentation pipeline or inspect `assess_glaucoma(image_path, visualize=True)` on individual scans.
2. Run `notebooks/PID_MaskAccuracyEvaluation.ipynb` (backed by `src/mask_evaluation.py`) to reproduce all 101-image tables, `results/mask_evaluation_per_image.csv`, pixel difference strips, and 8-stage *r-bend* debug figures.
