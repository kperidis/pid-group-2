# Automated Glaucoma Assessment (PID — Group 2)

**Course:** Procesamiento de Imágenes Digitales (PID) — Universidad de Sevilla  
**Group 2:** Konstantinos Peridis, Paula Benítez Baeza

---

## Paper and Database

Our project is based on a retinal image database used for the assessment of glaucoma. By studying the methods proposed in the reference paper, we will develop our own classical digital image processing implementation.

- **Database:** **DRISHTI-GS** (*Retinal image dataset for optic nerve head segmentation*), available on GitHub / Kaggle.
- **Reference Paper:** G. D. Joshi, J. Sivaswamy, and K. A. Suresh, *"Optic Disk and Cup Segmentation From Monocular Color Retinal Images for Glaucoma Assessment"*, IEEE Transactions on Medical Imaging, Vol. 30, No. 6, pp. 1192–1205, June 2011.
- **Learning Reference:** Reference code from the Kaggle page of the DRISHTI-GS dataset is used for learning purposes.

---

## Current Status (Phase 1 — Seguimiento 1)

We are currently in **Phase 1 (Literature Review and Initial Setup)**.

### Work Completed So Far
- Initial organization, brief study, and discussion of the DRISHTI-GS dataset and reference paper.
- Definition of project phases, objectives, and time planning for **Seguimiento 1**.
- Setup of the repository structure (`data/`, `docs/`, `notebooks/`, `results/`, `src/`) and addition of the **DRISHTI-GS** dataset (`Training` and `Test` sets).

| Task | Kostas | Paula |
| :--- | :---: | :---: |
| Initial Organization (brief study and discussion of dataset and paper, preparations for Seguimiento 1) | 3 hrs | 3 hrs |

---

## Work Objectives and Planning

### Phase 1: Literature Review and Initial Setup
Read the reference paper and familiarize ourselves with the basic concepts of glaucoma screening and how the optic disc and optic cup appear in eye scans. Set up the shared GitHub repository, configure the Python notebook, and download the dataset to inspect the images and their reference masks.

### Phase 2: Image Preprocessing and First Prototype
Build a first simple version of the program. Explore basic image preprocessing steps to improve contrast, focus on the region around the optic nerve, and reduce the interference of blood vessels. Work on a first approach to segment the optic disc and optic cup to compute an initial cup-to-disc ratio.

### Phase 3: Algorithm Improvement and Testing
Analyze where the basic prototype fails and how to improve it. Experiment with tunable parameters to better understand the inner workings and adjust preprocessing filters so the method works across different lighting conditions. Run tests on the full dataset and compare results against the expert masks.

### Phase 4: Final Report and Presentation
Write the final project report in LaTeX explaining the methods used and the results achieved, organize the code on GitHub, and prepare the slides for the classroom presentation.

### Planned Time Allocation (50 hrs / member)

| Task | Kostas | Paula |
| :--- | :---: | :---: |
| Initial planning and preparation | 3 hrs | 3 hrs |
| Documentation of the project | 19 hrs | 16 hrs |
| Literature review / article reading | 7 hrs | 7 hrs |
| Implementation | 10 hrs | 14 hrs |
| Experimenting | 6 hrs | 3 hrs |
| Presentation (gathering information, making slides, preparing and presenting) | 5 hrs | 7 hrs |
| **Total** | **50 hrs** | **50 hrs** |

---

## Repository Structure

```text
pid-group-2/
├── data/
│   └── DRISHTI-GS/
│       ├── Training/       # 50 training retinal images (GLAUCOMA / NORMAL) and expert GT masks
│       └── Test/           # 51 test retinal images (glaucoma / normal) and expert Test_GT masks
├── docs/                   # Project documentation and Seguimiento reports
├── notebooks/              # Jupyter notebooks for dataset inspection and exploration
├── results/
│   └── figures/            # Output visualizations and evaluation plots
├── src/                    # Source code directory (for Phase 2–3 implementation)
├── .gitignore
├── README.md
└── requirements.txt        # Base Python dependencies
```

---

## Environment Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```
