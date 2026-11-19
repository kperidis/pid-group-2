# Seguimiento 2 Progress Report (Phase 2)

**Course:** Procesamiento de Imágenes Digitales (PID) — Universidad de Sevilla  
**Date:** November 19, 2026  
**Group 2:** Konstantinos Peridis, Paula Benítez Baeza  
**Repository:** https://github.com/kperidis/pid-group-2  
**Reference Paper:** G. D. Joshi, J. Sivaswamy, and S. R. Krishnadas, *"Optic Disk and Cup Segmentation From Monocular Color Retinal Images for Glaucoma Assessment"*, IEEE Trans. Med. Imaging, Vol. 30, No. 6, pp. 1192–1205, June 2011.

---

## 1. Summary of Phase 2 Deliverables (Implementation v1 & Documentation v1)

### 1.1 Implementation v1 (`notebooks/PID_ODandCupSegmentation.ipynb`)
- End-to-end prototype running across all **101 DRISHTI-GS images** (50 Training, 51 Test):
  - **OD Localization (`localize_and_crop_od_roi`):** Eroded FOV mask + vessel-closed Red intensity × Green Black-Hat vascular convergence density.
  - **Multidimensional Feature Representation (`build_od_multidimensional_features`):** Vessel-closed Red plane, 6-orientation Gabor max-response map, and `15×15` local standard deviation map.
  - **Optic Disk Segmentation (`segment_optic_disk_joshi`):** Localized vector-valued Chan–Vese active contour + convex-hull ellipse fitting.
  - **Optic Cup Segmentation (`segment_optic_cup_joshi`, `detect_rbends_joshi`, `fit_cup_spline_through_rbends`):** Multi-scale Green Black-Hat vessel extraction, CIE $L^*a^*b^*$ pallor extraction with bilateral symmetry fallback, Rutovitz 8-connected Crossing Number ($CN \le 2$) skeleton splitting, fixed-ROS (`ros_len=6`) r-bend detection, and periodic `CubicSpline` interpolation.
  - **Parameterization (`assess_glaucoma`):** Computes `vertical_cdr`, `area_cdr`, and flags `vCDR >= 0.55`.

### 1.2 Documentation v1 & Diagnostic Analysis (`docs/main.tex` & `docs/figures/`)
- Adapted the official LaTeX template into [`docs/main.tex`](main.tex) covering **Sections 1–6**, **Section 9 (Time Log)**, and **References**, plus 4 sample qualitative output figures extracted into `docs/figures/`.
- **Key Diagnostic Finding:** Initial binary accuracy at `vCDR >= 0.55` yielded **81.6% (Test) / 81.2% (Training)** for Glaucoma and **46.2% (Test) / 50.0% (Training)** for Normal eyes. Cross-checking the 12 visualized Test examples against the 4-expert DRISHTI-GS ground truth (`Test_GT/*/cdrValues.txt`) shows:
  - Normal "false positives" occur because healthy eyes in DRISHTI-GS frequently have expert vCDRs above `0.55` (e.g., `drishtiGS_013` predicted `0.689` vs. expert mean `0.683`; `drishtiGS_078` predicted `0.629` vs. expert mean `0.625`), confirming Joshi et al. (2011) that a single vCDR cutoff cannot classify glaucoma on its own.
  - Overall 12-image vCDR Mean Absolute Error is **`0.112`** (`0.079` on Normal, `0.144` on Glaucoma, where `eroded_od` clipping and `0.84 * od_r` cap slightly underestimate large glaucomatous cups).

---

## 2. Individual Time Log

| Date | Time (h) | Member | Activity Performed |
| :--- | :---: | :--- | :--- |
| 2026-11-12 | 3.0 | Kostas | Initial study of Joshi et al. (2011) and DRISHTI-GS structure; project phasing and Seguimiento 1 proposal preparation. |
| 2026-11-12 | 3.0 | Paula | Initial study of Joshi et al. (2011) and DRISHTI-GS structure; project phasing and Seguimiento 1 proposal preparation. |
| 2026-11-16 | 1.0 | Kostas | Created `pid-group-2` repository layout (`data/`, `docs/`, `notebooks/`, `results/`, `src/`), `.gitignore`, `requirements.txt`, `README.md`, and resolved upstream Git tracking. |
| 2026-11-18 | 1.0 | Kostas | Mathematical review of Joshi et al. (2011) (localized vector-valued Chan–Vese energy, r-bends, evaluation measures) and inspection of DRISHTI-GS `SoftMap` and `cdrValues.txt` schemas. |
| 2026-11-19 | 1.0 | Kostas | Technical code review of `PID_ODandCupSegmentation.ipynb` against Joshi et al. (2011) and diagnostic vCDR verification against 4-expert `Test_GT` ground truth. |
| 2026-11-19 | 1.5 | Kostas | Authored Documentation v1 in LaTeX (`docs/main.tex` Sections 1–6, adaptation table, ground-truth analysis, extracted figures, bibliography) and Seguimiento 2 objectives revision. |
| *[Phase 2]* | *[TBD]* | Paula | *[Paula to add granular Phase 2 implementation and notebook experiment tasks/hours]* |

- **Kostas Cumulative Total:** **7.5 hrs** (`3.0 h` Seguimiento 1 + `4.5 h` Phase 2) / 50 hrs planned.  
- **Paula Cumulative Total:** **3.0 hrs + [Phase 2 TBD]** / 50 hrs planned.

---

## 3. Revision of Initial Objectives

| Original Plan (Seguimiento 1) | Status on Nov 19 (Seguimiento 2) | Adjusted Plan for Phase 3 & Phase 4 (Nov 20 – Dec 17) |
| :--- | :--- | :--- |
| **Phase 1:** Read paper, set up GitHub repo, inspect dataset & masks. | **Completed** (repo active; `Training` & `Test` datasets loaded; GT schema inspected). | Fix Cell 2 relative paths in notebook (`../data/DRISHTI-GS/...`) so both teammates run identically out of the box. |
| **Phase 2:** Build simple first prototype (preprocessing, OD & cup segmentation, initial CDR). | **Exceeded on code, aligned on docs:** Full 101-image prototype runs in `PID_ODandCupSegmentation.ipynb` + Documentation v1 drafted in `docs/main.tex`. | Add didactic intermediate-step visualizations (3-channel feature maps, vessel skeleton, r-bends points, Chan–Vese evolution) to strengthen educational clarity. |
| **Phase 3:** Analyze failures, tune parameters, evaluate full dataset against expert masks. | **Started early:** Ground-truth vCDR diagnostic completed on 12 Test cases, identifying `eroded_od` / `0.84 * od_r` cup underestimation and `0.55` cutoff limits. | **By Seguimiento 3 (Dec 1–3):** Compute pixel-wise F1, Precision, Recall, radial distance $D$, and vCDR/aCDR MAE across all 101 `SoftMap` GTs; run ablations (ellipse fit vs. free contour, Schmid vs. Gabor filters, cup cap relaxation). |
| **Phase 4:** Final LaTeX report, repo cleanup, presentation slides. | **Documentation v1 started early** (`docs/main.tex` template initialized with Sections 1–6 & 9). | **By Seguimiento 3:** Presentation v1 index/slides + complete Sections 4 & 6. **Dec 4–9:** Finalize Sections 7–8, AI traceability log, 50h time tables, and 20-min live demo rehearsal for **Dec 10–17**. |
