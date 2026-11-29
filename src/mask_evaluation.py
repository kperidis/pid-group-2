"""
Standalone Mask Accuracy & Multi-Expert Consensus Evaluation Suite
for Automated Glaucoma Assessment (PID - Group 2).

Loads segmentation functions read-only from `notebooks/PID_ODandCupSegmentation.ipynb`
without modifying that notebook, maps predicted 400x400 ROI masks back to full native
retinal image coordinates, and evaluates Optic Disk (OD) and Optic Cup (OC) masks
against DRISHTI-GS 4-expert SoftMap ground truths and clinical vCDR annotations.
"""

from __future__ import annotations

import ast
import csv
import json
import sys
from pathlib import Path
from typing import Any

import cv2 as cv
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

# Exact discrete pixel levels in DRISHTI-GS 4-expert SoftMap PNGs:
#   0 -> 0/4 experts, 64 -> >=1/4, 128 -> >=2/4, 191 -> >=3/4 (majority GroundTruth), 255 -> 4/4
SOFTMAP_CONSENSUS_THRESH = 191


def find_project_root(start: Path | None = None) -> Path:
    #Locates the `pid-group-2` project root from any working directory.
    cur = (start or Path.cwd()).resolve()
    candidates = [cur, cur.parent, cur / "pid-group-2", cur.parent / "pid-group-2"]
    for cand in candidates:
        if (cand / "data" / "DRISHTI-GS").is_dir() and (cand / "notebooks").is_dir():
            return cand
    raise FileNotFoundError(
        f"Could not locate pid-group-2 root containing data/DRISHTI-GS from {cur}"
    )


def load_teammate_pipeline(notebook_path: Path) -> dict[str, Any]:
    """
    Dynamically loads imports and function definitions (`def ...`) from
    `PID_ODandCupSegmentation.ipynb` into an isolated dictionary namespace,
    leaving the teammate's notebook completely untouched.
    """
    with open(notebook_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    ns: dict[str, Any] = {}
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", [])).strip()
        if not src:
            continue
        tree = ast.parse(src, filename=str(notebook_path))
        safe_nodes = [
            node
            for node in tree.body
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))
        ]
        if safe_nodes:
            mod = ast.Module(body=safe_nodes, type_ignores=[])
            ast.fix_missing_locations(mod)
            exec(compile(mod, str(notebook_path), "exec"), ns)

    required = [
        "localize_and_crop_od_roi",
        "segment_optic_disk_joshi",
        "segment_optic_cup_joshi",
    ]
    missing = [fn for fn in required if fn not in ns]
    if missing:
        raise RuntimeError(f"Missing expected functions in {notebook_path}: {missing}")
    return ns


def localize_with_crop_coords(
    img_bgr: np.ndarray,
    teammate_localize_fn: Any,
    target_size: int = 400,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """
    Computes the exact `(x1, y1, x2, y2)` crop coordinates in native full-image space
    and verifies pixel-exact identity against the teammate's `localize_and_crop_od_roi`.
    """
    h, w = img_bgr.shape[:2]
    gray = cv.cvtColor(img_bgr, cv.COLOR_BGR2GRAY)

    nz = gray[gray > 5]
    if len(nz) == 0:
        raise ValueError("Empty or completely dark fundus image.")
    fov_thresh = max(20, int(np.percentile(nz, 8)))
    _, fov_mask = cv.threshold(gray, fov_thresh, 255, cv.THRESH_BINARY)
    fov_mask = cv.morphologyEx(
        fov_mask, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (25, 25))
    )

    fov_y, fov_x = np.where(fov_mask > 0)
    fov_diameter = max(fov_y.max() - fov_y.min(), fov_x.max() - fov_x.min())

    scale = 512.0 / max(h, w)
    small_bgr = cv.resize(
        img_bgr, (int(w * scale), int(h * scale)), interpolation=cv.INTER_AREA
    )
    small_fov = cv.resize(
        fov_mask,
        (small_bgr.shape[1], small_bgr.shape[0]),
        interpolation=cv.INTER_NEAREST,
    )

    erode_k = max(35, int(0.15 * fov_diameter * scale))
    safe_fov = cv.erode(
        small_fov, cv.getStructuringElement(cv.MORPH_ELLIPSE, (erode_k, erode_k))
    )

    close_k = max(15, int(0.035 * small_bgr.shape[1]) | 1)
    r_closed = cv.morphologyEx(
        small_bgr[:, :, 2],
        cv.MORPH_CLOSE,
        cv.getStructuringElement(cv.MORPH_ELLIPSE, (close_k, close_k)),
    )
    blur_k = max(25, int(0.08 * small_bgr.shape[1]) | 1)
    bright_map = cv.normalize(
        cv.GaussianBlur(r_closed.astype(np.float32), (blur_k, blur_k), 0),
        None,
        0.0,
        1.0,
        cv.NORM_MINMAX,
    )

    bh_k = max(9, int(0.025 * small_bgr.shape[1]) | 1)
    vessels = cv.morphologyEx(
        small_bgr[:, :, 1],
        cv.MORPH_BLACKHAT,
        cv.getStructuringElement(cv.MORPH_ELLIPSE, (bh_k, bh_k)),
    )
    vessel_density = cv.normalize(
        cv.GaussianBlur(vessels.astype(np.float32), (blur_k * 2 + 1, blur_k * 2 + 1), 0),
        None,
        0.0,
        1.0,
        cv.NORM_MINMAX,
    )

    od_score = bright_map * (0.35 + 0.65 * vessel_density)
    od_score[safe_fov == 0] = 0

    _, _, _, max_loc = cv.minMaxLoc(od_score)
    cx = int(max_loc[0] / scale)
    cy = int(max_loc[1] / scale)

    half_box = int(0.16 * fov_diameter)
    x1, y1 = max(0, cx - half_box), max(0, cy - half_box)
    x2, y2 = min(w, cx + half_box), min(h, cy + half_box)

    roi_bgr = teammate_localize_fn(img_bgr, target_size=target_size)
    expected_roi = cv.resize(
        img_bgr[y1:y2, x1:x2], (target_size, target_size), interpolation=cv.INTER_AREA
    )
    if not np.array_equal(roi_bgr, expected_roi):
        raise AssertionError("Crop coordinates drifted from teammate localize_and_crop_od_roi!")

    return roi_bgr, (x1, y1, x2, y2)


def project_roi_mask_to_full(
    mask_roi: np.ndarray,
    crop_box: tuple[int, int, int, int],
    full_shape: tuple[int, int],
) -> np.ndarray:
    """Projects a binary `{0, 255}` ROI mask back into native `(H, W)` image space."""
    h, w = full_shape
    x1, y1, x2, y2 = crop_box
    crop_w, crop_h = x2 - x1, y2 - y1
    resized = cv.resize(
        mask_roi.astype(np.uint8), (crop_w, crop_h), interpolation=cv.INTER_LINEAR
    )
    full_mask = np.zeros((h, w), dtype=bool)
    full_mask[y1:y2, x1:x2] = resized >= 128
    return full_mask


def softmap_to_probability(softmap: np.ndarray) -> np.ndarray:
    """Maps DRISHTI-GS SoftMap levels `{0, 64, 128, 191, 255}` to exact 4-expert fractions."""
    prob = np.zeros(softmap.shape, dtype=np.float32)
    prob[softmap >= 64] = 0.25
    prob[softmap >= 128] = 0.50
    prob[softmap >= 191] = 0.75
    prob[softmap >= 255] = 1.00
    return prob


def compute_overlap_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    #Computes pixel-level binary overlap metrics on native full-resolution masks.
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))

    denom_dice = 2 * tp + fp + fn
    denom_iou = tp + fp + fn
    dice = (2.0 * tp / denom_dice) if denom_dice > 0 else 0.0
    iou = (tp / denom_iou) if denom_iou > 0 else 0.0
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    gt_area = tp + fn
    pred_area = tp + fp
    rel_area_bias = ((pred_area - gt_area) / gt_area) if gt_area > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "rel_area_bias": rel_area_bias,
    }


def compute_soft_uncertainty_metrics(
    pred: np.ndarray, softmap: np.ndarray, gt_majority: np.ndarray
) -> dict[str, float]:
    """
    Audits predictions against all 4 clinical experts encoded in `SoftMap`:
      - Soft Dice against continuous expert vote fraction {0, 0.25, 0.5, 0.75, 1.0}.
      - Fraction of (FP + FN) pixels falling inside the inter-expert disagreement band
        (`SoftMap` in {64, 128, 191}, where at least 1 expert disagreed with the other 3)
        versus strict unanimous errors (`FP` at 0/4 experts or `FN` at 4/4 experts).
    """
    prob = softmap_to_probability(softmap)
    pred_f = pred.astype(np.float32)
    denom = float(pred_f.sum() + prob.sum())
    soft_dice = float(2.0 * np.sum(pred_f * prob) / denom) if denom > 0 else 0.0

    err = pred ^ gt_majority
    total_err = int(np.count_nonzero(err))
    if total_err == 0:
        return {
            "soft_dice": soft_dice,
            "disagreement_err_share": 1.0,
            "strict_unanimous_err_share": 0.0,
            "strict_fp_0of4": 0,
            "strict_fn_4of4": 0,
        }

    # Disagreement band: pixels where 1, 2, or 3 experts marked positive (not 0/4 and not 4/4)
    in_disagreement = err & (softmap >= 64) & (softmap < 255)
    strict_fp = pred & (softmap == 0)
    strict_fn = (~pred) & (softmap == 255)

    disagree_cnt = int(np.count_nonzero(in_disagreement))
    strict_cnt = int(np.count_nonzero(strict_fp | strict_fn))
    return {
        "soft_dice": soft_dice,
        "disagreement_err_share": disagree_cnt / total_err,
        "strict_unanimous_err_share": strict_cnt / total_err,
        "strict_fp_0of4": int(np.count_nonzero(strict_fp)),
        "strict_fn_4of4": int(np.count_nonzero(strict_fn)),
    }


def extract_boundary_points(mask: np.ndarray) -> np.ndarray:
    """Returns `(N, 2)` `(x, y)` outer boundary pixels of a boolean mask."""
    u8 = mask.astype(np.uint8) * 255
    contours, _ = cv.findContours(u8, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    if not contours:
        return np.empty((0, 2), dtype=np.float32)
    pts = np.vstack([c.reshape(-1, 2) for c in contours]).astype(np.float32)
    return pts


def compute_hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    """Computes symmetric 95th-percentile Hausdorff Distance (in pixels) between contours."""
    pts_p = extract_boundary_points(pred)
    pts_g = extract_boundary_points(gt)
    if len(pts_p) == 0 or len(pts_g) == 0:
        return float("nan")
    d_p2g, _ = cKDTree(pts_g).query(pts_p, k=1)
    d_g2p, _ = cKDTree(pts_p).query(pts_g, k=1)
    both = np.concatenate([d_p2g, d_g2p])
    return float(np.percentile(both, 95))


def infer_nasal_is_right(img_bgr: np.ndarray, gt_od: np.ndarray, gt_cx: float) -> bool:
    """
    Determines whether the Nasal side of the optic nerve head is on the right (+x)
    half of the GT Optic Disk by comparing Green-channel morphological Black-Hat
    vascular trunk density between the right and left halves of the OD.
    """
    ys, xs = np.where(gt_od)
    x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    green_crop = img_bgr[y1:y2, x1:x2, 1]
    od_crop = gt_od[y1:y2, x1:x2]
    k = max(15, int(0.08 * (x2 - x1)) | 1)
    bh = cv.morphologyEx(
        green_crop, cv.MORPH_BLACKHAT, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
    ).astype(np.float32)
    local_cx = gt_cx - x1
    xx = np.arange(x2 - x1)[None, :]
    left_mask = od_crop & (xx < local_cx)
    right_mask = od_crop & (xx >= local_cx)
    v_left = float(bh[left_mask].mean()) if np.any(left_mask) else 0.0
    v_right = float(bh[right_mask].mean()) if np.any(right_mask) else 0.0
    return v_right >= v_left


def compute_anatomical_radial_profile(
    mask: np.ndarray,
    center_xy: tuple[float, float],
    nasal_is_right: bool,
    max_radius: int,
    n_angles: int = 360,
) -> np.ndarray:
    """
    Casts `n_angles` rays from `center_xy` using anatomical polar coordinates:
      -   0 deg = Nasal (N)
      -  90 deg = Superior (S, Top of image, -y)
      - 180 deg = Temporal (T)
      - 270 deg = Inferior (I, Bottom of image, +y)
    Returns a `(n_angles,)` float32 array of outermost radial boundary distances (px).
    """
    h, w = mask.shape
    cx, cy = center_xy
    thetas = np.deg2rad(np.arange(n_angles, dtype=np.float32))
    x_sign = 1.0 if nasal_is_right else -1.0
    dx = x_sign * np.cos(thetas)[:, None]  # (A, 1)
    dy = -np.sin(thetas)[:, None]         # (A, 1): +90 deg -> -y (Superior)

    radii = np.arange(0, max_radius + 1, dtype=np.float32)[None, :]  # (1, R)
    xs = np.clip(np.rint(cx + dx * radii).astype(np.int32), 0, w - 1)
    ys = np.clip(np.rint(cy + dy * radii).astype(np.int32), 0, h - 1)

    hits = mask[ys, xs]  # (A, R)
    # Outermost True index along each ray
    rev_idx = np.argmax(hits[:, ::-1], axis=1)
    any_hit = np.any(hits, axis=1)
    r_out = np.where(any_hit, (max_radius - rev_idx).astype(np.float32), 0.0)
    return r_out


def summarize_radial_errors(
    r_pred: np.ndarray,
    r_gt: np.ndarray,
    r_gt_1of4: np.ndarray,
    r_gt_4of4: np.ndarray,
    od_radius: float,
) -> dict[str, float]:
    """
    Computes Joshi et al. (2011) Mean Absolute Radial Distance `D` (in px and % of R_OD),
    signed sectoral bias across Anatomical N / S / T / I quadrants, and fraction of rays
    lying inside the 4-expert [4/4, 1/4] radial envelope.
    """
    diff = r_pred - r_gt
    abs_diff = np.abs(diff)
    scale = 100.0 / (od_radius + 1e-6)

    ang = np.arange(len(r_pred))
    nasal = (ang < 45) | (ang >= 315)
    superior = (ang >= 45) & (ang < 135)
    temporal = (ang >= 135) & (ang < 225)
    inferior = (ang >= 225) & (ang < 315)

    # Allow 1.5 px discrete rasterization tolerance on the 4-expert radial band
    lo = np.minimum(r_gt_4of4, r_gt_1of4) - 1.5
    hi = np.maximum(r_gt_4of4, r_gt_1of4) + 1.5
    in_expert_band = float(np.mean((r_pred >= lo) & (r_pred <= hi)))

    return {
        "radial_mae_px": float(np.mean(abs_diff)),
        "radial_mae_pct_rod": float(np.mean(abs_diff) * scale),
        "bias_superior_pct": float(np.mean(diff[superior]) * scale),
        "bias_inferior_pct": float(np.mean(diff[inferior]) * scale),
        "bias_nasal_pct": float(np.mean(diff[nasal]) * scale),
        "bias_temporal_pct": float(np.mean(diff[temporal]) * scale),
        "rays_in_expert_band": in_expert_band,
    }


def collect_dataset_entries(project_root: Path) -> list[dict[str, Any]]:
    """Enumerates all 101 DRISHTI-GS images with their matched SoftMap & cdrValues paths."""
    base = project_root / "data" / "DRISHTI-GS"
    entries: list[dict[str, Any]] = []
    configs = [
        ("Test", "Glaucoma", base / "Test" / "Images" / "glaucoma", base / "Test" / "Test_GT"),
        ("Test", "Normal", base / "Test" / "Images" / "normal", base / "Test" / "Test_GT"),
        ("Training", "Glaucoma", base / "Training" / "Images" / "GLAUCOMA", base / "Training" / "GT"),
        ("Training", "Normal", base / "Training" / "Images" / "NORMAL", base / "Training" / "GT"),
    ]
    for split, label, img_dir, gt_root in configs:
        for img_path in sorted(img_dir.glob("*.png")):
            stem = img_path.stem
            gdir = gt_root / stem
            entries.append(
                {
                    "image_id": stem,
                    "split": split,
                    "label": label,
                    "is_glaucoma": label == "Glaucoma",
                    "image_path": img_path,
                    "od_softmap_path": gdir / "SoftMap" / f"{stem}_ODsegSoftmap.png",
                    "oc_softmap_path": gdir / "SoftMap" / f"{stem}_cupsegSoftmap.png",
                    "cdr_path": gdir / f"{stem}_cdrValues.txt",
                }
            )
    return entries


def evaluate_single_entry(
    entry: dict[str, Any],
    pipeline: dict[str, Any],
    return_arrays: bool = False,
) -> dict[str, Any]:
    """Runs full-resolution 4-layer mask evaluation on a single DRISHTI-GS eye."""
    img_bgr = cv.imread(str(entry["image_path"]))
    od_soft = cv.imread(str(entry["od_softmap_path"]), cv.IMREAD_GRAYSCALE)
    oc_soft = cv.imread(str(entry["oc_softmap_path"]), cv.IMREAD_GRAYSCALE)
    if img_bgr is None or od_soft is None or oc_soft is None:
        raise FileNotFoundError(f"Missing image or SoftMap for {entry['image_id']}")

    with open(entry["cdr_path"], "r", encoding="utf-8") as f:
        exp_cdrs = [float(x) for x in f.read().strip().split()]

    h, w = img_bgr.shape[:2]
    roi_bgr, crop_box = localize_with_crop_coords(
        img_bgr, pipeline["localize_and_crop_od_roi"], target_size=400
    )
    od_roi = pipeline["segment_optic_disk_joshi"](roi_bgr)
    oc_roi = pipeline["segment_optic_cup_joshi"](roi_bgr, od_roi)

    # Predicted vCDR & aCDR in ROI space (identical to teammate's assess_glaucoma)
    od_ry = np.where(od_roi > 0)[0]
    oc_ry = np.where(oc_roi > 0)[0]
    pred_vcdr = float((oc_ry.max() - oc_ry.min()) / (od_ry.max() - od_ry.min() + 1e-6))
    pred_acdr = float(np.count_nonzero(oc_roi > 0) / (np.count_nonzero(od_roi > 0) + 1e-6))

    # Project predicted masks back onto native (H, W) resolution
    pred_od = project_roi_mask_to_full(od_roi, crop_box, (h, w))
    pred_oc = project_roi_mask_to_full(oc_roi, crop_box, (h, w))

    # Majority-consensus 3/4 expert ground truth
    gt_od = od_soft >= SOFTMAP_CONSENSUS_THRESH
    gt_oc = oc_soft >= SOFTMAP_CONSENSUS_THRESH

    # Layer 1: Localization & Crop Coverage
    gt_ys, gt_xs = np.where(gt_od)
    gt_cx, gt_cy = float(gt_xs.mean()), float(gt_ys.mean())
    gt_od_radius = float(np.sqrt(len(gt_xs) / np.pi))

    p_ys, p_xs = np.where(pred_od)
    pred_cx, pred_cy = float(p_xs.mean()), float(p_ys.mean())
    center_err_px = float(np.hypot(pred_cx - gt_cx, pred_cy - gt_cy))
    loc_hit = bool(gt_od[int(np.clip(round(pred_cy), 0, h - 1)), int(np.clip(round(pred_cx), 0, w - 1))])

    x1, y1, x2, y2 = crop_box
    gt_in_crop = int(np.count_nonzero(gt_od[y1:y2, x1:x2]))
    crop_coverage = gt_in_crop / max(1, len(gt_xs))

    # Layer 2: Binary Overlap (OD, OC, and Neuroretinal Rim = OD \ OC)
    od_ov = compute_overlap_metrics(pred_od, gt_od)
    oc_ov = compute_overlap_metrics(pred_oc, gt_oc)
    rim_ov = compute_overlap_metrics(pred_od & ~pred_oc, gt_od & ~gt_oc)

    # Layer 3: Directional Boundary Geometry (360-deg Anatomical Rays + HD95)
    nasal_is_right = infer_nasal_is_right(img_bgr, gt_od, gt_cx)
    max_r = int(min(max(h, w) // 2, round(gt_od_radius * 2.2)))

    r_od_pred = compute_anatomical_radial_profile(pred_od, (gt_cx, gt_cy), nasal_is_right, max_r)
    r_od_gt = compute_anatomical_radial_profile(gt_od, (gt_cx, gt_cy), nasal_is_right, max_r)
    r_od_1 = compute_anatomical_radial_profile(od_soft >= 64, (gt_cx, gt_cy), nasal_is_right, max_r)
    r_od_4 = compute_anatomical_radial_profile(od_soft >= 255, (gt_cx, gt_cy), nasal_is_right, max_r)

    oc_ys, oc_xs = np.where(gt_oc)
    oc_cx, oc_cy = (float(oc_xs.mean()), float(oc_ys.mean())) if len(oc_xs) > 0 else (gt_cx, gt_cy)
    r_oc_pred = compute_anatomical_radial_profile(pred_oc, (oc_cx, oc_cy), nasal_is_right, max_r)
    r_oc_gt = compute_anatomical_radial_profile(gt_oc, (oc_cx, oc_cy), nasal_is_right, max_r)
    r_oc_1 = compute_anatomical_radial_profile(oc_soft >= 64, (oc_cx, oc_cy), nasal_is_right, max_r)
    r_oc_4 = compute_anatomical_radial_profile(oc_soft >= 255, (oc_cx, oc_cy), nasal_is_right, max_r)

    od_rad = summarize_radial_errors(r_od_pred, r_od_gt, r_od_1, r_od_4, gt_od_radius)
    oc_rad = summarize_radial_errors(r_oc_pred, r_oc_gt, r_oc_1, r_oc_4, gt_od_radius)
    od_hd95 = compute_hd95(pred_od, gt_od)
    oc_hd95 = compute_hd95(pred_oc, gt_oc)

    # Layer 4: Multi-Expert SoftMap Uncertainty & Clinical CDR Agreement
    od_unc = compute_soft_uncertainty_metrics(pred_od, od_soft, gt_od)
    oc_unc = compute_soft_uncertainty_metrics(pred_oc, oc_soft, gt_oc)

    exp_mean = float(np.mean(exp_cdrs))
    exp_min, exp_max = float(np.min(exp_cdrs)), float(np.max(exp_cdrs))
    exp_std = float(np.std(exp_cdrs))
    gt_acdr = float(np.count_nonzero(gt_oc) / max(1, np.count_nonzero(gt_od)))

    rec: dict[str, Any] = {
        "image_id": entry["image_id"],
        "split": entry["split"],
        "label": entry["label"],
        "is_glaucoma": entry["is_glaucoma"],
        "nasal_side": "Right" if nasal_is_right else "Left",
        # Layer 1
        "loc_hit": loc_hit,
        "center_err_px": center_err_px,
        "center_err_pct_rod": 100.0 * center_err_px / (gt_od_radius + 1e-6),
        "crop_gt_od_coverage": crop_coverage,
        "gt_od_radius_px": gt_od_radius,
        # Layer 2 (OD, OC, Rim)
        "od_dice": od_ov["dice"],
        "od_iou": od_ov["iou"],
        "od_precision": od_ov["precision"],
        "od_recall": od_ov["recall"],
        "od_area_bias": od_ov["rel_area_bias"],
        "oc_dice": oc_ov["dice"],
        "oc_iou": oc_ov["iou"],
        "oc_precision": oc_ov["precision"],
        "oc_recall": oc_ov["recall"],
        "oc_area_bias": oc_ov["rel_area_bias"],
        "rim_dice": rim_ov["dice"],
        # Layer 3 (Radial & HD95)
        "od_radial_mae_px": od_rad["radial_mae_px"],
        "od_radial_mae_pct_rod": od_rad["radial_mae_pct_rod"],
        "od_hd95_px": od_hd95,
        "od_bias_sup_pct": od_rad["bias_superior_pct"],
        "od_bias_inf_pct": od_rad["bias_inferior_pct"],
        "od_bias_nas_pct": od_rad["bias_nasal_pct"],
        "od_bias_tmp_pct": od_rad["bias_temporal_pct"],
        "od_rays_in_expert_band": od_rad["rays_in_expert_band"],
        "oc_radial_mae_px": oc_rad["radial_mae_px"],
        "oc_radial_mae_pct_rod": oc_rad["radial_mae_pct_rod"],
        "oc_hd95_px": oc_hd95,
        "oc_bias_sup_pct": oc_rad["bias_superior_pct"],
        "oc_bias_inf_pct": oc_rad["bias_inferior_pct"],
        "oc_bias_nas_pct": oc_rad["bias_nasal_pct"],
        "oc_bias_tmp_pct": oc_rad["bias_temporal_pct"],
        "oc_rays_in_expert_band": oc_rad["rays_in_expert_band"],
        # Layer 4 (Multi-expert SoftMap + CDR)
        "od_soft_dice": od_unc["soft_dice"],
        "od_disagreement_err_share": od_unc["disagreement_err_share"],
        "od_strict_err_share": od_unc["strict_unanimous_err_share"],
        "oc_soft_dice": oc_unc["soft_dice"],
        "oc_disagreement_err_share": oc_unc["disagreement_err_share"],
        "oc_strict_err_share": oc_unc["strict_unanimous_err_share"],
        "pred_vcdr": pred_vcdr,
        "exp_vcdr_mean": exp_mean,
        "exp_vcdr_min": exp_min,
        "exp_vcdr_max": exp_max,
        "exp_vcdr_std": exp_std,
        "vcdr_signed_err": pred_vcdr - exp_mean,
        "vcdr_abs_err": abs(pred_vcdr - exp_mean),
        "vcdr_in_expert_range": (exp_min <= pred_vcdr <= exp_max),
        "pred_acdr": pred_acdr,
        "gt_acdr": gt_acdr,
        "acdr_abs_err": abs(pred_acdr - gt_acdr),
        # Full 360-deg signed radial curves (% of R_OD) for population polar plots
        "_od_signed_curve_pct": (r_od_pred - r_od_gt) * (100.0 / (gt_od_radius + 1e-6)),
        "_oc_signed_curve_pct": (r_oc_pred - r_oc_gt) * (100.0 / (gt_od_radius + 1e-6)),
    }

    if return_arrays:
        rec["_arrays"] = {
            "img_rgb": cv.cvtColor(img_bgr, cv.COLOR_BGR2RGB),
            "crop_box": crop_box,
            "od_soft": od_soft,
            "oc_soft": oc_soft,
            "pred_od": pred_od,
            "pred_oc": pred_oc,
            "gt_od": gt_od,
            "gt_oc": gt_oc,
            "r_od_pred": r_od_pred,
            "r_od_gt": r_od_gt,
            "r_od_1": r_od_1,
            "r_od_4": r_od_4,
            "r_oc_pred": r_oc_pred,
            "r_oc_gt": r_oc_gt,
            "r_oc_1": r_oc_1,
            "r_oc_4": r_oc_4,
        }
    return rec


def compute_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Computes exact empirical ROC curve `(fpr, tpr)` and trapezoidal AUC without sklearn."""
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    thresholds = np.r_[np.inf, np.unique(s)[::-1], -np.inf]
    n_pos = max(1, int(np.sum(y)))
    n_neg = max(1, int(np.sum(~y)))
    tpr = np.array([np.sum((s >= t) & y) / n_pos for t in thresholds])
    fpr = np.array([np.sum((s >= t) & ~y) / n_neg for t in thresholds])
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return fpr, tpr, auc


def compute_inter_expert_ceiling(entries: list[dict[str, Any]]) -> dict[str, float]:
    """
    Quantifies inherent inter-expert variability in DRISHTI-GS by comparing the
    4-expert Union (>=1/4) and Unanimous Core (4/4) masks against Majority GT (>=3/4),
    plus mean 4-expert vCDR spread.
    """
    od_u_dices, oc_u_dices = [], []
    od_c_dices, oc_c_dices = [], []
    vcdr_spans, vcdr_stds = [], []
    for e in entries:
        od_s = cv.imread(str(e["od_softmap_path"]), cv.IMREAD_GRAYSCALE)
        oc_s = cv.imread(str(e["oc_softmap_path"]), cv.IMREAD_GRAYSCALE)
        od_gt = od_s >= 191
        oc_gt = oc_s >= 191
        od_u_dices.append(compute_overlap_metrics(od_s >= 64, od_gt)["dice"])
        od_c_dices.append(compute_overlap_metrics(od_s >= 255, od_gt)["dice"])
        oc_u_dices.append(compute_overlap_metrics(oc_s >= 64, oc_gt)["dice"])
        oc_c_dices.append(compute_overlap_metrics(oc_s >= 255, oc_gt)["dice"])
        with open(e["cdr_path"], "r", encoding="utf-8") as f:
            vals = [float(x) for x in f.read().split()]
        vcdr_spans.append(max(vals) - min(vals))
        vcdr_stds.append(float(np.std(vals)))

    return {
        "od_union_vs_maj_dice": float(np.mean(od_u_dices)),
        "od_core_vs_maj_dice": float(np.mean(od_c_dices)),
        "oc_union_vs_maj_dice": float(np.mean(oc_u_dices)),
        "oc_core_vs_maj_dice": float(np.mean(oc_c_dices)),
        "mean_expert_vcdr_span": float(np.mean(vcdr_spans)),
        "mean_expert_vcdr_std": float(np.mean(vcdr_stds)),
    }


def save_results_csv(records: list[dict[str, Any]], out_csv: Path) -> None:
    """Writes per-image scalar evaluation metrics to CSV (excluding internal array fields)."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [k for k in records[0].keys() if not k.startswith("_")]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in records:
            row = {
                k: (f"{r[k]:.5f}" if isinstance(r[k], float) else r[k]) for k in fields
            }
            writer.writerow(row)


# ==============================================================================
# GRAPHICAL VISUALIZATION SUITE
# ==============================================================================


def _union_display_window(
    gt_od: np.ndarray, pred_od: np.ndarray, shape_hw: tuple[int, int], pad_frac: float = 0.28
) -> tuple[int, int, int, int]:
    """Computes a square display window enclosing both GT and Predicted OD with padding."""
    h, w = shape_hw
    ys, xs = np.where(gt_od | pred_od)
    cx = 0.5 * (xs.min() + xs.max())
    cy = 0.5 * (ys.min() + ys.max())
    span = max(xs.max() - xs.min(), ys.max() - ys.min())
    half = int(0.5 * span * (1.0 + 2.0 * pad_frac))
    x1, y1 = max(0, int(cx - half)), max(0, int(cy - half))
    x2, y2 = min(w, int(cx + half)), min(h, int(cy + half))
    return x1, y1, x2, y2


def _make_tp_fp_fn_overlay(
    bg_rgb: np.ndarray, pred: np.ndarray, gt: np.ndarray
) -> np.ndarray:
    """
    Renders a crystal-clear darkened fundus overlay showing pixel-level mask differences:
      - Green: True Positive (Ours & Experts agree)
      - Red/Coral: False Positive (Ours over-segmented beyond Experts)
      - Dodger Blue: False Negative (Experts marked, Ours missed)
    """
    canvas = (bg_rgb.astype(np.float32) * 0.42).astype(np.float32)
    tp = pred & gt
    fp = pred & ~gt
    fn = ~pred & gt

    canvas[tp] = 0.35 * canvas[tp] + 0.65 * np.array([46, 204, 113], dtype=np.float32)
    canvas[fp] = 0.25 * canvas[fp] + 0.75 * np.array([235, 64, 52], dtype=np.float32)
    canvas[fn] = 0.25 * canvas[fn] + 0.75 * np.array([52, 152, 255], dtype=np.float32)
    return np.clip(canvas, 0, 255).astype(np.uint8)


def _draw_mask_contour(
    img_rgb: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 2,
    dashed: bool = False,
) -> None:
    contours, _ = cv.findContours(
        mask.astype(np.uint8) * 255, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE
    )
    if not dashed:
        cv.drawContours(img_rgb, contours, -1, color, thickness, lineType=cv.LINE_AA)
        return
    for cnt in contours:
        pts = cnt.reshape(-1, 2)
        step = 10
        for i in range(0, len(pts) - 1, step * 2):
            seg = pts[i : min(i + step, len(pts))]
            if len(seg) >= 2:
                cv.polylines(
                    img_rgb, [seg.reshape(-1, 1, 2)], False, color, thickness, lineType=cv.LINE_AA
                )


def plot_case_diagnostic_strip(
    entry: dict[str, Any],
    pipeline: dict[str, Any],
    save_path: Path | None = None,
) -> plt.Figure:
    """
    Renders the 4-Panel Per-Image Diagnostic Strip:
      1. Fundus + Expert Uncertainty Halo + Contours (Solid = 3/4 GT, Dashed = Ours)
      2. Optic Disk TP / FP / FN Pixel Difference Map
      3. Optic Cup TP / FP / FN Pixel Difference Map + 1/4 & 4/4 Expert Bounds
      4. Unwrapped 360-deg Anatomical Polar Profile r(theta) across N-S-T-I sectors
    """
    rec = evaluate_single_entry(entry, pipeline, return_arrays=True)
    arr = rec["_arrays"]
    img_rgb = arr["img_rgb"]
    x1, y1, x2, y2 = _union_display_window(arr["gt_od"], arr["pred_od"], img_rgb.shape[:2])

    sub_rgb = img_rgb[y1:y2, x1:x2].copy()
    sub_od_s = arr["od_soft"][y1:y2, x1:x2]
    sub_oc_s = arr["oc_soft"][y1:y2, x1:x2]
    sub_p_od = arr["pred_od"][y1:y2, x1:x2]
    sub_p_oc = arr["pred_oc"][y1:y2, x1:x2]
    sub_g_od = arr["gt_od"][y1:y2, x1:x2]
    sub_g_oc = arr["gt_oc"][y1:y2, x1:x2]

    fig, axes = plt.subplots(
        1, 4, figsize=(18.5, 4.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.35]}
    )

    # Panel 1: Clinical Contours + Cup Expert Uncertainty Band
    p1 = sub_rgb.copy().astype(np.float32)
    cup_unc_band = (sub_oc_s >= 64) & (sub_oc_s < 255)
    p1[cup_unc_band] = 0.62 * p1[cup_unc_band] + 0.38 * np.array([255, 230, 80], dtype=np.float32)
    p1_u8 = np.clip(p1, 0, 255).astype(np.uint8)
    _draw_mask_contour(p1_u8, sub_g_od, (40, 220, 90), thickness=3, dashed=False)
    _draw_mask_contour(p1_u8, sub_p_od, (255, 255, 255), thickness=3, dashed=True)
    _draw_mask_contour(p1_u8, sub_g_oc, (0, 210, 255), thickness=3, dashed=False)
    _draw_mask_contour(p1_u8, sub_p_oc, (255, 90, 220), thickness=3, dashed=True)

    axes[0].imshow(p1_u8)
    axes[0].set_title(
        f"{rec['image_id']} ({rec['label']}, {rec['split']})\n"
        f"vCDR: Ours {rec['pred_vcdr']:.3f} vs Exp {rec['exp_vcdr_mean']:.3f} "
        f"[{rec['exp_vcdr_min']:.2f}-{rec['exp_vcdr_max']:.2f}]",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[0].axis("off")
    p1_leg = [
        mpatches.Patch(color="#28dc5a", label="OD GT (3/4)"),
        mpatches.Patch(color="#ffffff", label="OD Ours (dashed)"),
        mpatches.Patch(color="#00d2ff", label="Cup GT (3/4)"),
        mpatches.Patch(color="#ff5adc", label="Cup Ours (dashed)"),
        mpatches.Patch(color="#ffe650", label="Cup 1/4-3/4 Spread"),
    ]
    axes[0].legend(handles=p1_leg, loc="lower left", fontsize=7, framealpha=0.82)

    # Panel 2: Optic Disk Pixel Error Map
    p2_u8 = _make_tp_fp_fn_overlay(sub_rgb, sub_p_od, sub_g_od)
    _draw_mask_contour(p2_u8, sub_od_s >= 64, (240, 220, 120), thickness=1, dashed=True)
    _draw_mask_contour(p2_u8, sub_od_s >= 255, (220, 220, 220), thickness=1, dashed=True)
    axes[1].imshow(p2_u8)
    axes[1].set_title(
        f"Optic Disk Pixel Diff\n"
        f"Dice={rec['od_dice']:.3f} | IoU={rec['od_iou']:.3f}\n"
        f"Prec={rec['od_precision']:.2f}, Rec={rec['od_recall']:.2f} | D={rec['od_radial_mae_px']:.1f}px",
        fontsize=9.5,
    )
    axes[1].axis("off")

    # Panel 3: Optic Cup Pixel Error Map + 1/4 & 4/4 Bounds
    p3_u8 = _make_tp_fp_fn_overlay(sub_rgb, sub_p_oc, sub_g_oc)
    _draw_mask_contour(p3_u8, sub_oc_s >= 64, (255, 225, 90), thickness=2, dashed=True)
    _draw_mask_contour(p3_u8, sub_oc_s >= 255, (255, 255, 255), thickness=2, dashed=True)
    axes[2].imshow(p3_u8)
    axes[2].set_title(
        f"Optic Cup Pixel Diff (+ 1/4 & 4/4 Bounds)\n"
        f"Dice={rec['oc_dice']:.3f} | SoftDice={rec['oc_soft_dice']:.3f}\n"
        f"Prec={rec['oc_precision']:.2f}, Rec={rec['oc_recall']:.2f} | "
        f"InDisagree={100*rec['oc_disagreement_err_share']:.0f}%",
        fontsize=9.5,
    )
    axes[2].axis("off")
    diff_leg = [
        mpatches.Patch(color="#2ecc71", label="TP (Agreement)"),
        mpatches.Patch(color="#eb4034", label="FP (Over-seg)"),
        mpatches.Patch(color="#3498ff", label="FN (Under-seg)"),
        mpatches.Patch(color="#ffe15a", label="1/4 Expert Outer"),
        mpatches.Patch(color="#ffffff", label="4/4 Expert Core"),
    ]
    axes[2].legend(handles=diff_leg, loc="lower left", fontsize=7, framealpha=0.82)

    # Panel 4: Unwrapped 360-deg Anatomical Polar Boundary Profile
    ang = np.arange(360)
    scale = 100.0 / (rec["gt_od_radius_px"] + 1e-6)
    ax4 = axes[3]
    for start, end, lbl in [
        (45, 135, "Superior"),
        (135, 225, "Temporal"),
        (225, 315, "Inferior"),
    ]:
        ax4.axvspan(start, end, color="#f2f4f8" if lbl == "Temporal" else "#fff6eb", alpha=0.55)
        ax4.text(0.5 * (start + end), 122, lbl, ha="center", va="top", fontsize=8, color="#555")
    ax4.text(22, 122, "Nasal", ha="center", va="top", fontsize=8, color="#555")
    ax4.text(338, 122, "Nasal", ha="center", va="top", fontsize=8, color="#555")

    ax4.fill_between(
        ang,
        arr["r_od_4"] * scale,
        arr["r_od_1"] * scale,
        color="#2ecc71",
        alpha=0.22,
        label="OD 1/4-4/4 Spread",
    )
    ax4.plot(ang, arr["r_od_gt"] * scale, color="#1b8a4b", lw=2.0, label="OD GT (3/4)")
    ax4.plot(ang, arr["r_od_pred"] * scale, color="#0b3d20", lw=1.8, ls="--", label="OD Ours")

    ax4.fill_between(
        ang,
        arr["r_oc_4"] * scale,
        arr["r_oc_1"] * scale,
        color="#00a8e8",
        alpha=0.24,
        label="Cup 1/4-4/4 Spread",
    )
    ax4.plot(ang, arr["r_oc_gt"] * scale, color="#0077b6", lw=2.0, label="Cup GT (3/4)")
    ax4.plot(ang, arr["r_oc_pred"] * scale, color="#d9048e", lw=2.0, ls="--", label="Cup Ours")

    ax4.set_xlim(0, 359)
    ax4.set_ylim(0, 128)
    ax4.set_xticks([0, 90, 180, 270, 359])
    ax4.set_xticklabels(["0° (N)", "90° (S)", "180° (T)", "270° (I)", "360° (N)"], fontsize=8)
    ax4.set_ylabel("Boundary Radius (% of GT $R_{OD}$)", fontsize=9)
    ax4.set_title("Unwrapped Radial Profile $r(\\theta)$ vs. 4-Expert Spread", fontsize=9.5)
    ax4.grid(True, alpha=0.3, linestyle=":")
    ax4.legend(loc="lower right", ncol=2, fontsize=7.2, framealpha=0.88)

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


def plot_overlap_distributions(
    records: list[dict[str, Any]], save_path: Path | None = None
) -> plt.Figure:
    """
    Dataset-wide Figure 1: Side-by-side Box + Jittered Strip distributions of
    Dice, IoU, Precision, and Recall for Optic Disk vs. Optic Cup (Glaucoma vs. Normal).
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), sharey=True)
    rng = np.random.default_rng(42)

    specs = [
        ("Optic Disk (OD) vs. 3/4 Expert Consensus", "od", axes[0]),
        ("Optic Cup (OC) vs. 3/4 Expert Consensus", "oc", axes[1]),
    ]
    metrics = [("dice", "Dice (F1)"), ("iou", "IoU"), ("precision", "Precision"), ("recall", "Recall")]

    for title, prefix, ax in specs:
        positions_g, positions_n = [], []
        data_g, data_n = [], []
        xticks = []
        for idx, (m_key, _) in enumerate(metrics):
            base_x = idx * 2.5
            xticks.append(base_x + 0.4)
            vals_g = [r[f"{prefix}_{m_key}"] for r in records if r["is_glaucoma"]]
            vals_n = [r[f"{prefix}_{m_key}"] for r in records if not r["is_glaucoma"]]
            positions_g.append(base_x)
            positions_n.append(base_x + 0.8)
            data_g.append(vals_g)
            data_n.append(vals_n)

        bp_g = ax.boxplot(
            data_g,
            positions=positions_g,
            widths=0.58,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111", "linewidth": 2},
        )
        bp_n = ax.boxplot(
            data_n,
            positions=positions_n,
            widths=0.58,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111", "linewidth": 2},
        )
        for patch in bp_g["boxes"]:
            patch.set_facecolor("#ff7b72")
            patch.set_alpha(0.65)
        for patch in bp_n["boxes"]:
            patch.set_facecolor("#58a6ff")
            patch.set_alpha(0.65)

        for pos, vals in zip(positions_g, data_g):
            jx = pos + rng.uniform(-0.16, 0.16, size=len(vals))
            ax.scatter(jx, vals, s=16, color="#b62324", alpha=0.65, zorder=3)
        for pos, vals in zip(positions_n, data_n):
            jx = pos + rng.uniform(-0.16, 0.16, size=len(vals))
            ax.scatter(jx, vals, s=16, color="#0550ae", alpha=0.65, zorder=3)

        ax.set_xticks(xticks)
        ax.set_xticklabels([m[1] for m in metrics], fontsize=10, fontweight="bold")
        ax.set_ylim(0.15, 1.03)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_title(title, fontsize=11.5, fontweight="bold")

    axes[0].set_ylabel("Score [0 - 1]", fontsize=10.5)
    leg = [
        mpatches.Patch(color="#ff7b72", alpha=0.75, label="Glaucoma (n=70)"),
        mpatches.Patch(color="#58a6ff", alpha=0.75, label="Normal (n=31)"),
    ]
    axes[1].legend(handles=leg, loc="lower right", fontsize=9.5)
    fig.suptitle(
        "Full-Resolution Region Overlap Metrics Across All 101 DRISHTI-GS Eyes",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


def plot_polar_directional_bias(
    records: list[dict[str, Any]], save_path: Path | None = None
) -> plt.Figure:
    """
    Dataset-wide Figure 2: 360-deg Anatomical Polar Bias Rose Plot showing
    mean +/- 1 SD signed radial error `(r_pred - r_GT)` (% of R_OD) around N-S-T-I.
    """
    thetas = np.deg2rad(np.arange(361))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), subplot_kw={"projection": "polar"})

    for ax, key, title, col_g, col_n in [
        (axes[0], "_od_signed_curve_pct", "Optic Disk Signed Radial Bias (% $R_{OD}$)", "#d62728", "#1f77b4"),
        (axes[1], "_oc_signed_curve_pct", "Optic Cup Signed Radial Bias (% $R_{OD}$)", "#d9048e", "#0077b6"),
    ]:
        curves_g = np.array([r[key] for r in records if r["is_glaucoma"]])
        curves_n = np.array([r[key] for r in records if not r["is_glaucoma"]])

        mg, sg = curves_g.mean(axis=0), curves_g.std(axis=0)
        mn, sn = curves_n.mean(axis=0), curves_n.std(axis=0)
        mg_c, sg_c = np.append(mg, mg[0]), np.append(sg, sg[0])
        mn_c, sn_c = np.append(mn, mn[0]), np.append(sn, sn[0])

        # Zero-error reference circle
        ax.plot(thetas, np.zeros_like(thetas), color="#111", lw=1.6, ls="--", label="Exact GT (0% Bias)")
        ax.plot(thetas, mg_c, color=col_g, lw=2.2, label="Glaucoma Mean")
        ax.fill_between(thetas, mg_c - sg_c, mg_c + sg_c, color=col_g, alpha=0.18)

        ax.plot(thetas, mn_c, color=col_n, lw=2.2, label="Normal Mean")
        ax.fill_between(thetas, mn_c - sn_c, mn_c + sn_c, color=col_n, alpha=0.18)

        ax.set_ylim(-30, 22)
        ax.set_yticks([-20, -10, 0, 10, 20])
        ax.set_yticklabels(["-20%", "-10%", "0%", "+10%", "+20%"], fontsize=8)
        ax.set_xticks(np.deg2rad([0, 90, 180, 270]))
        ax.set_xticklabels(["Nasal (0°)", "Superior (90°)", "Temporal (180°)", "Inferior (270°)"], fontsize=9.5, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=18)
        ax.legend(loc="lower right", bbox_to_anchor=(1.15, -0.10), fontsize=8.5)

    fig.suptitle(
        "Systematic Anatomical Boundary Bias Around N-S-T-I Poles (Negative = Under-Segmentation)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


def plot_uncertainty_cdr_and_roc(
    records: list[dict[str, Any]], save_path: Path | None = None
) -> plt.Figure:
    """
    Dataset-wide Figure 3 (3-panel clinical & uncertainty synthesis):
      - Left: Stacked bar of error pixels inside 1-3 Expert Disagreement Zone vs. Unanimous 0/4 or 4/4.
      - Middle: Predicted vCDR vs. 4-Expert Mean + [min, max] vertical expert range bars.
      - Right: Threshold-free ROC curves comparing Our vCDR, Our Area-CDR, and Clinical Expert Mean vCDR.
    """
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))

    # Panel A: Error Attribution against Inter-Expert Disagreement
    ax0 = axes[0]
    cats = ["OD\n(Normal)", "OD\n(Glaucoma)", "Cup\n(Normal)", "Cup\n(Glaucoma)"]
    groups = [
        ("od", [r for r in records if not r["is_glaucoma"]]),
        ("od", [r for r in records if r["is_glaucoma"]]),
        ("oc", [r for r in records if not r["is_glaucoma"]]),
        ("oc", [r for r in records if r["is_glaucoma"]]),
    ]
    disagree_pcts = [100.0 * np.mean([r[f"{p}_disagreement_err_share"] for r in grp]) for p, grp in groups]
    strict_pcts = [100.0 - d for d in disagree_pcts]

    xs = np.arange(len(cats))
    ax0.bar(xs, disagree_pcts, width=0.56, color="#f4b400", label="Inside 1-3 Expert Gray Zone")
    ax0.bar(xs, strict_pcts, width=0.56, bottom=disagree_pcts, color="#d93025", label="Unanimous Error (0/4 FP or 4/4 FN)")
    for i, d in enumerate(disagree_pcts):
        ax0.text(i, d * 0.5, f"{d:.1f}%", ha="center", va="center", fontweight="bold", color="#111", fontsize=9.5)
        ax0.text(i, d + strict_pcts[i] * 0.5, f"{strict_pcts[i]:.1f}%", ha="center", va="center", fontweight="bold", color="white", fontsize=9.5)
    ax0.set_xticks(xs)
    ax0.set_xticklabels(cats, fontsize=9.5, fontweight="bold")
    ax0.set_ylim(0, 105)
    ax0.set_ylabel("% of Discrepant Pixels (FP + FN)", fontsize=9.5)
    ax0.set_title("Where Do Mask Errors Occur?\n(Expert Gray Zone vs. Unanimous)", fontsize=10.5, fontweight="bold")
    ax0.legend(loc="upper right", fontsize=8.2, framealpha=0.9)
    ax0.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel B: Predicted vCDR vs. 4-Expert Mean + [Min, Max] Spread
    ax1 = axes[1]
    ax1.plot([0.2, 0.95], [0.2, 0.95], color="#222", ls="--", lw=1.4, label="Ideal Parity (y = x)")
    ax1.axhline(0.55, color="#888", ls=":", lw=1.0)
    for is_g, name, col in [(False, "Normal", "#1f77b4"), (True, "Glaucoma", "#d62728")]:
        sub = [r for r in records if r["is_glaucoma"] == is_g]
        xm = np.array([r["exp_vcdr_mean"] for r in sub])
        yp = np.array([r["pred_vcdr"] for r in sub])
        xerr_lo = xm - np.array([r["exp_vcdr_min"] for r in sub])
        xerr_hi = np.array([r["exp_vcdr_max"] for r in sub]) - xm
        ax1.errorbar(
            xm, yp, xerr=[xerr_lo, xerr_hi], fmt="o", ms=5, color=col, alpha=0.68,
            ecolor=col, elinewidth=0.9, capsize=2, label=f"{name} (±4-Exp Range)"
        )
    in_rng = 100.0 * np.mean([r["vcdr_in_expert_range"] for r in records])
    mae_all = float(np.mean([r["vcdr_abs_err"] for r in records]))
    ax1.set_xlim(0.22, 0.94)
    ax1.set_ylim(0.22, 0.94)
    ax1.set_xlabel("4-Expert Ground-Truth vCDR (Mean & [Min, Max])", fontsize=9.5)
    ax1.set_ylabel("Predicted vCDR (Ours)", fontsize=9.5)
    ax1.set_title(
        f"vCDR Agreement vs. Expert Spread\nMAE={mae_all:.3f} | {in_rng:.1f}% Inside 4-Expert Range",
        fontsize=10.5,
        fontweight="bold",
    )
    ax1.legend(loc="upper left", fontsize=8.2)
    ax1.grid(True, linestyle=":", alpha=0.4)

    # Panel C: Threshold-Free Screening ROC-AUC vs. Expert vCDR Ceiling
    ax2 = axes[2]
    y_true = np.array([r["is_glaucoma"] for r in records])
    fpr_exp, tpr_exp, auc_exp = compute_roc_auc(y_true, np.array([r["exp_vcdr_mean"] for r in records]))
    fpr_v, tpr_v, auc_v = compute_roc_auc(y_true, np.array([r["pred_vcdr"] for r in records]))
    fpr_a, tpr_a, auc_a = compute_roc_auc(y_true, np.array([r["pred_acdr"] for r in records]))

    ax2.plot([0, 1], [0, 1], color="#999", ls="--", lw=1.2, label="Random (AUC = 0.500)")
    ax2.plot(fpr_exp, tpr_exp, color="#1b8a4b", lw=2.3, label=f"4-Expert GT vCDR Ceiling (AUC = {auc_exp:.3f})")
    ax2.plot(fpr_v, tpr_v, color="#d62728", lw=2.2, label=f"Our Predicted vCDR (AUC = {auc_v:.3f})")
    ax2.plot(fpr_a, tpr_a, color="#6f42c1", lw=2.0, ls="-.", label=f"Our Predicted Area-CDR (AUC = {auc_a:.3f})")
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.03)
    ax2.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=9.5)
    ax2.set_ylabel("True Positive Rate (Sensitivity)", fontsize=9.5)
    ax2.set_title("Threshold-Free Glaucoma ROC Curve\n(Ours vs. Clinical vCDR Ceiling)", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.2)
    ax2.grid(True, linestyle=":", alpha=0.4)

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


def plot_bland_altman_vcdr(
    records: list[dict[str, Any]], save_path: Path | None = None
) -> plt.Figure:
    """
    Bland-Altman clinical agreement plot: (Predicted vCDR - 4-Expert Mean vCDR)
    against Mean of (Predicted, Expert) vCDR, showing systematic bias and 95% LoA.
    """
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    pred = np.array([r["pred_vcdr"] for r in records])
    exp = np.array([r["exp_vcdr_mean"] for r in records])
    avg = 0.5 * (pred + exp)
    diff = pred - exp
    is_g = np.array([r["is_glaucoma"] for r in records])

    mean_bias = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))
    loa_hi = mean_bias + 1.96 * sd_diff
    loa_lo = mean_bias - 1.96 * sd_diff

    ax.axhline(0.0, color="#333", lw=1.2, ls=":", label="Zero Bias")
    ax.axhline(mean_bias, color="#111", lw=2.0, ls="-", label=f"Mean Bias = {mean_bias:+.3f}")
    ax.axhline(loa_hi, color="#666", lw=1.4, ls="--", label=f"+1.96 SD = {loa_hi:+.3f}")
    ax.axhline(loa_lo, color="#666", lw=1.4, ls="--", label=f"-1.96 SD = {loa_lo:+.3f}")

    ax.scatter(avg[~is_g], diff[~is_g], color="#1f77b4", s=36, alpha=0.8, label="Normal (n=31)")
    ax.scatter(avg[is_g], diff[is_g], color="#d62728", s=36, alpha=0.8, label="Glaucoma (n=70)")

    # Linear trend line to reveal proportional underestimation on large cups
    slope, intercept = np.polyfit(exp, diff, 1)
    xs = np.linspace(avg.min(), avg.max(), 100)
    ax.plot(xs, slope * xs + intercept, color="#9a031e", lw=1.6, ls="-.", label=f"Trend (slope={slope:+.2f})")

    ax.set_xlabel("Average of Predicted & 4-Expert vCDR", fontsize=10)
    ax.set_ylabel("Signed Error: Predicted - Expert Mean vCDR", fontsize=10)
    ax.set_title(
        "Bland-Altman vCDR Agreement Across All 101 Eyes (Negative = Cup Underestimation)",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(loc="lower left", ncol=2, fontsize=8.5, framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.4)
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


def print_comprehensive_report(
    records: list[dict[str, Any]], ceiling: dict[str, float]
) -> None:
    """Prints clean, structured multi-layer evaluation tables to notebook stdout."""
    subsets = [
        ("Test - Glaucoma", [r for r in records if r["split"] == "Test" and r["is_glaucoma"]]),
        ("Test - Normal", [r for r in records if r["split"] == "Test" and not r["is_glaucoma"]]),
        ("Test - All", [r for r in records if r["split"] == "Test"]),
        ("Train - Glaucoma", [r for r in records if r["split"] == "Training" and r["is_glaucoma"]]),
        ("Train - Normal", [r for r in records if r["split"] == "Training" and not r["is_glaucoma"]]),
        ("Train - All", [r for r in records if r["split"] == "Training"]),
        ("ALL 101 IMAGES", records),
    ]

    def m_sd(sub: list[dict[str, Any]], key: str, mult: float = 1.0) -> str:
        vals = np.array([r[key] for r in sub], dtype=np.float64) * mult
        return f"{vals.mean():.3f} ± {vals.std():.3f}"

    print("=" * 98)
    print("LAYER 1: FULL-IMAGE LOCALIZATION & ROI CROP AUDIT")
    print("=" * 98)
    print(f"{'Subset':<18} | {'N':>3} | {'OD Center Hit':>14} | {'Center Err (px)':>16} | {'Center Err (%R_OD)':>18} | {'Crop GT Coverage':>16}")
    print("-" * 98)
    for name, sub in subsets:
        hit_pct = 100.0 * np.mean([r["loc_hit"] for r in sub])
        cov_pct = 100.0 * np.mean([r["crop_gt_od_coverage"] for r in sub])
        print(
            f"{name:<18} | {len(sub):>3d} | {hit_pct:>13.1f}% | "
            f"{m_sd(sub, 'center_err_px'):>16} | {m_sd(sub, 'center_err_pct_rod'):>17}% | {cov_pct:>15.2f}%"
        )

    print("\n" + "=" * 98)
    print("LAYER 2: NATIVE FULL-RESOLUTION BINARY OVERLAP vs. 3/4 EXPERT CONSENSUS (SoftMap >= 191)")
    print("=" * 98)
    print(f"{'Subset':<18} | {'OD Dice (F1)':>15} | {'OD IoU':>15} | {'OC Dice (F1)':>15} | {'OC IoU':>15} | {'Rim Dice':>15}")
    print("-" * 98)
    for name, sub in subsets:
        print(
            f"{name:<18} | {m_sd(sub, 'od_dice'):>15} | {m_sd(sub, 'od_iou'):>15} | "
            f"{m_sd(sub, 'oc_dice'):>15} | {m_sd(sub, 'oc_iou'):>15} | {m_sd(sub, 'rim_dice'):>15}"
        )

    print("\nPrecision vs. Recall Diagnostic Breakdown (Over- vs. Under-Segmentation):")
    print(f"{'Subset':<18} | {'OD Precision':>15} | {'OD Recall':>15} | {'OC Precision':>15} | {'OC Recall':>15} | {'OC Area Bias':>15}")
    print("-" * 98)
    for name, sub in subsets:
        bias_pct = 100.0 * np.mean([r["oc_area_bias"] for r in sub])
        print(
            f"{name:<18} | {m_sd(sub, 'od_precision'):>15} | {m_sd(sub, 'od_recall'):>15} | "
            f"{m_sd(sub, 'oc_precision'):>15} | {m_sd(sub, 'oc_recall'):>15} | {bias_pct:>+14.1f}%"
        )

    print("\n" + "=" * 98)
    print("LAYER 3: DIRECTIONAL BOUNDARY GEOMETRY (Joshi Radial Error D, HD95 & Anatomical N-S-T-I Bias)")
    print("=" * 98)
    print(f"{'Subset':<18} | {'OD D (%R_OD)':>14} | {'OD HD95 (px)':>14} | {'OC D (%R_OD)':>14} | {'OC HD95 (px)':>14} | {'OC Sup/Inf Bias':>17}")
    print("-" * 98)
    for name, sub in subsets:
        sup_b = np.mean([r["oc_bias_sup_pct"] for r in sub])
        inf_b = np.mean([r["oc_bias_inf_pct"] for r in sub])
        print(
            f"{name:<18} | {m_sd(sub, 'od_radial_mae_pct_rod'):>13}% | {m_sd(sub, 'od_hd95_px'):>14} | "
            f"{m_sd(sub, 'oc_radial_mae_pct_rod'):>13}% | {m_sd(sub, 'oc_hd95_px'):>14} | {sup_b:>+6.1f}% / {inf_b:>+6.1f}%"
        )

    print("\n" + "=" * 98)
    print("LAYER 4: MULTI-EXPERT SOFTMAP UNCERTAINTY AUDIT & CLINICAL CDR AGREEMENT")
    print("=" * 98)
    print(
        f"Inter-Expert Human Reference (DRISHTI-GS 4 Experts vs. 3/4 Majority):\n"
        f"  • OD Expert Bounds Dice: >=1/4 Union = {ceiling['od_union_vs_maj_dice']:.3f}, 4/4 Core = {ceiling['od_core_vs_maj_dice']:.3f}\n"
        f"  • OC Expert Bounds Dice: >=1/4 Union = {ceiling['oc_union_vs_maj_dice']:.3f}, 4/4 Core = {ceiling['oc_core_vs_maj_dice']:.3f}\n"
        f"  • Mean 4-Expert vCDR Min-Max Span per Eye: {ceiling['mean_expert_vcdr_span']:.3f} (Mean SD = {ceiling['mean_expert_vcdr_std']:.3f})"
    )
    print("-" * 98)
    print(f"{'Subset':<18} | {'OC SoftDice':>13} | {'OC Err in GrayZone':>18} | {'vCDR MAE':>12} | {'vCDR Bias':>10} | {'In 4-Exp Range':>14}")
    print("-" * 98)
    for name, sub in subsets:
        gz = 100.0 * np.mean([r["oc_disagreement_err_share"] for r in sub])
        vb = np.mean([r["vcdr_signed_err"] for r in sub])
        ir = 100.0 * np.mean([r["vcdr_in_expert_range"] for r in sub])
        print(
            f"{name:<18} | {m_sd(sub, 'oc_soft_dice'):>13} | {gz:>17.1f}% | "
            f"{m_sd(sub, 'vcdr_abs_err'):>12} | {vb:>+10.3f} | {ir:>13.1f}%"
        )

    y_true = np.array([r["is_glaucoma"] for r in records])
    pred_v = np.array([r["pred_vcdr"] for r in records])
    exp_v = np.array([r["exp_vcdr_mean"] for r in records])
    pred_a = np.array([r["pred_acdr"] for r in records])
    corr_r = float(np.corrcoef(pred_v, exp_v)[0, 1])
    rmse_v = float(np.sqrt(np.mean((pred_v - exp_v) ** 2)))
    _, _, auc_exp = compute_roc_auc(y_true, exp_v)
    _, _, auc_v = compute_roc_auc(y_true, pred_v)
    _, _, auc_a = compute_roc_auc(y_true, pred_a)
    print("-" * 98)
    print(
        f"Overall vCDR RMSE = {rmse_v:.3f} | Pearson r = {corr_r:.3f} | "
        f"ROC-AUC: Expert GT vCDR = {auc_exp:.3f} vs. Our vCDR = {auc_v:.3f} (Our Area-CDR = {auc_a:.3f})"
    )
    print("=" * 98)


# ==============================================================================
# SEPARATED OPTIC DISK vs. OPTIC CUP REPORTING & PLOTTING HELPERS
# ==============================================================================


def _subset_rows(records: list[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    return [
        ("Test - Glaucoma", [r for r in records if r["split"] == "Test" and r["is_glaucoma"]]),
        ("Test - Normal", [r for r in records if r["split"] == "Test" and not r["is_glaucoma"]]),
        ("Test - Combined", [r for r in records if r["split"] == "Test"]),
        ("Train - Glaucoma", [r for r in records if r["split"] == "Training" and r["is_glaucoma"]]),
        ("Train - Normal", [r for r in records if r["split"] == "Training" and not r["is_glaucoma"]]),
        ("Train - Combined", [r for r in records if r["split"] == "Training"]),
        ("All 101 Eyes", records),
    ]


def _fmt_msd(sub: list[dict[str, Any]], key: str, mult: float = 1.0) -> str:
    vals = np.array([r[key] for r in sub], dtype=np.float64) * mult
    return f"{vals.mean():.3f} ± {vals.std():.3f}"


def print_localization_check(records: list[dict[str, Any]]) -> None:
    """Prints a compact ROI localization sanity check across all splits."""
    print("ROI Crop & Disk Center Check")
    print("-" * 88)
    print(
        f"{'Group':<18} | {'Eyes':>4} | {'Landed Inside GT Disk':>21} | "
        f"{'Center Offset (px)':>18} | {'GT Disk Captured':>16}"
    )
    print("-" * 88)
    for name, sub in _subset_rows(records):
        hit = 100.0 * np.mean([r["loc_hit"] for r in sub])
        cov = 100.0 * np.mean([r["crop_gt_od_coverage"] for r in sub])
        print(
            f"{name:<18} | {len(sub):>4d} | {hit:>20.1f}% | "
            f"{_fmt_msd(sub, 'center_err_px'):>18} | {cov:>15.2f}%"
        )
    print("-" * 88)


def print_single_structure_report(
    records: list[dict[str, Any]], ceiling: dict[str, float], structure: str = "od"
) -> None:
    """
    Prints a dedicated quantitative evaluation table for either:
      - `structure="od"` (Optic Disk only)
      - `structure="oc"` (Optic Cup only)
    """
    p = structure.lower()
    if p not in ("od", "oc"):
        raise ValueError("structure must be 'od' or 'oc'")
    label = "OPTIC DISK (OD)" if p == "od" else "OPTIC CUP (OC)"

    u_dice = ceiling[f"{p}_union_vs_maj_dice"]
    c_dice = ceiling[f"{p}_core_vs_maj_dice"]

    print(f"=== {label} ACCURACY SUMMARY (vs. >=3/4 Doctors' Consensus) ===")
    print(
        f"Doctors' own agreement reference on {label}: "
        f">=1/4 union Dice = {u_dice:.3f} | 4/4 unanimous core Dice = {c_dice:.3f}"
    )
    print("-" * 98)
    print(
        f"{'Group':<18} | {'Dice (F1)':>15} | {'IoU':>15} | "
        f"{'Precision':>15} | {'Recall':>15} | {'Area Diff':>10}"
    )
    print("-" * 98)
    for name, sub in _subset_rows(records):
        area_pct = 100.0 * np.mean([r[f"{p}_area_bias"] for r in sub])
        print(
            f"{name:<18} | {_fmt_msd(sub, f'{p}_dice'):>15} | {_fmt_msd(sub, f'{p}_iou'):>15} | "
            f"{_fmt_msd(sub, f'{p}_precision'):>15} | {_fmt_msd(sub, f'{p}_recall'):>15} | {area_pct:>+9.1f}%"
        )

    print("\nOutline Distance & Multi-Doctor Gray-Zone Check:")
    print(
        f"{'Group':<18} | {'Avg Gap (px)':>15} | {'Gap (% Disk R)':>15} | "
        f"{'Top / Bottom Bias':>19} | {'Soft Dice':>11} | {'In Gray Zone':>12}"
    )
    print("-" * 98)
    for name, sub in _subset_rows(records):
        sup = np.mean([r[f"{p}_bias_sup_pct"] for r in sub])
        inf = np.mean([r[f"{p}_bias_inf_pct"] for r in sub])
        gz = 100.0 * np.mean([r[f"{p}_disagreement_err_share"] for r in sub])
        sd = np.mean([r[f"{p}_soft_dice"] for r in sub])
        print(
            f"{name:<18} | {_fmt_msd(sub, f'{p}_radial_mae_px'):>15} | "
            f"{_fmt_msd(sub, f'{p}_radial_mae_pct_rod'):>14}% | "
            f"{sup:>+7.1f}% / {inf:>+7.1f}% | {sd:>11.3f} | {gz:>11.1f}%"
        )
    print("-" * 98)


def print_cdr_and_screening_report(
    records: list[dict[str, Any]], ceiling: dict[str, float]
) -> None:
    """Prints how Disk + Cup combine into vCDR, Area-CDR, and ROC-AUC."""
    print("=== COMBINED CUP-TO-DISK RATIO (vCDR) & SCREENING SUMMARY ===")
    print(
        f"Average gap between the 4 doctors' own vCDR measurements on the same eye: "
        f"{ceiling['mean_expert_vcdr_span']:.3f} (avg SD = {ceiling['mean_expert_vcdr_std']:.3f})"
    )
    print("-" * 88)
    print(
        f"{'Group':<18} | {'Avg |Error| (MAE)':>18} | {'Signed Bias':>13} | "
        f"{'Inside 4-Doc Range':>19} | {'Rim Dice':>11}"
    )
    print("-" * 88)
    for name, sub in _subset_rows(records):
        bias = np.mean([r["vcdr_signed_err"] for r in sub])
        in_r = 100.0 * np.mean([r["vcdr_in_expert_range"] for r in sub])
        rim = np.mean([r["rim_dice"] for r in sub])
        print(
            f"{name:<18} | {_fmt_msd(sub, 'vcdr_abs_err'):>18} | {bias:>+13.3f} | "
            f"{in_r:>18.1f}% | {rim:>11.3f}"
        )

    y_true = np.array([r["is_glaucoma"] for r in records])
    pred_v = np.array([r["pred_vcdr"] for r in records])
    exp_v = np.array([r["exp_vcdr_mean"] for r in records])
    pred_a = np.array([r["pred_acdr"] for r in records])
    corr_r = float(np.corrcoef(pred_v, exp_v)[0, 1])
    rmse_v = float(np.sqrt(np.mean((pred_v - exp_v) ** 2)))
    _, _, auc_exp = compute_roc_auc(y_true, exp_v)
    _, _, auc_v = compute_roc_auc(y_true, pred_v)
    _, _, auc_a = compute_roc_auc(y_true, pred_a)
    print("-" * 88)
    print(
        f"Overall vCDR RMSE = {rmse_v:.3f} | Correlation r = {corr_r:.3f}\n"
        f"ROC-AUC (Glaucoma vs Normal): Doctors' GT vCDR = {auc_exp:.3f} | "
        f"Our vCDR = {auc_v:.3f} | Our Area-CDR = {auc_a:.3f}"
    )
    print("-" * 88)


def plot_single_structure_panel(
    records: list[dict[str, Any]],
    structure: str = "od",
    save_path: Path | None = None,
) -> plt.Figure:
    """
    Creates a dedicated 3-panel visual summary for ONE structure (`od` or `oc`):
      1. Overlap scores (Dice, IoU, Precision, Recall) for Glaucoma vs. Normal
      2. 360-deg outline bias around Top / Bottom / Nasal / Temporal edges
      3. Share of mismatched pixels inside the doctors' 1-3 vote gray zone vs unanimous
    """
    p = structure.lower()
    if p not in ("od", "oc"):
        raise ValueError("structure must be 'od' or 'oc'")
    title_name = "Optic Disk (OD)" if p == "od" else "Optic Cup (OC)"
    rng = np.random.default_rng(42)

    fig = plt.figure(figsize=(17.5, 5.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.05, 0.85])
    ax_box = fig.add_subplot(gs[0, 0])
    ax_pol = fig.add_subplot(gs[0, 1], projection="polar")
    ax_bar = fig.add_subplot(gs[0, 2])

    # 1. Box + jittered points for overlap metrics
    metrics = [("dice", "Dice"), ("iou", "IoU"), ("precision", "Precision"), ("recall", "Recall")]
    pos_g, pos_n, dat_g, dat_n, ticks = [], [], [], [], []
    for idx, (m_key, _) in enumerate(metrics):
        bx = idx * 2.5
        ticks.append(bx + 0.4)
        vg = [r[f"{p}_{m_key}"] for r in records if r["is_glaucoma"]]
        vn = [r[f"{p}_{m_key}"] for r in records if not r["is_glaucoma"]]
        pos_g.append(bx)
        pos_n.append(bx + 0.8)
        dat_g.append(vg)
        dat_n.append(vn)

    bpg = ax_box.boxplot(
        dat_g, positions=pos_g, widths=0.58, patch_artist=True, showfliers=False,
        medianprops={"color": "#111", "linewidth": 2},
    )
    bpn = ax_box.boxplot(
        dat_n, positions=pos_n, widths=0.58, patch_artist=True, showfliers=False,
        medianprops={"color": "#111", "linewidth": 2},
    )
    for patch in bpg["boxes"]:
        patch.set_facecolor("#ff7b72")
        patch.set_alpha(0.68)
    for patch in bpn["boxes"]:
        patch.set_facecolor("#58a6ff")
        patch.set_alpha(0.68)

    for pos, vals in zip(pos_g, dat_g):
        ax_box.scatter(pos + rng.uniform(-0.15, 0.15, len(vals)), vals, s=16, color="#b62324", alpha=0.65, zorder=3)
    for pos, vals in zip(pos_n, dat_n):
        ax_box.scatter(pos + rng.uniform(-0.15, 0.15, len(vals)), vals, s=16, color="#0550ae", alpha=0.65, zorder=3)

    ax_box.set_xticks(ticks)
    ax_box.set_xticklabels([m[1] for m in metrics], fontsize=10, fontweight="bold")
    ax_box.set_ylim(0.15 if p == "oc" else 0.65, 1.03)
    ax_box.set_ylabel("Score (0 to 1)", fontsize=10)
    ax_box.set_title(f"{title_name}: Overlap Scores (101 Eyes)", fontsize=11, fontweight="bold")
    ax_box.grid(axis="y", linestyle="--", alpha=0.4)
    ax_box.legend(
        handles=[
            mpatches.Patch(color="#ff7b72", alpha=0.75, label="Glaucoma (n=70)"),
            mpatches.Patch(color="#58a6ff", alpha=0.75, label="Normal (n=31)"),
        ],
        loc="lower left" if p == "od" else "lower right",
        fontsize=8.8,
    )

    # 2. Polar outline bias
    thetas = np.deg2rad(np.arange(361))
    ckey = f"_{p}_signed_curve_pct"
    cg = np.array([r[ckey] for r in records if r["is_glaucoma"]])
    cn = np.array([r[ckey] for r in records if not r["is_glaucoma"]])
    mg, sg = np.append(cg.mean(0), cg.mean(0)[0]), np.append(cg.std(0), cg.std(0)[0])
    mn, sn = np.append(cn.mean(0), cn.mean(0)[0]), np.append(cn.std(0), cn.std(0)[0])

    ax_pol.plot(thetas, np.zeros_like(thetas), color="#111", lw=1.5, ls="--", label="Doctors' 3/4 Outline")
    ax_pol.plot(thetas, mg, color="#d62728", lw=2.1, label="Glaucoma Avg")
    ax_pol.fill_between(thetas, mg - sg, mg + sg, color="#d62728", alpha=0.17)
    ax_pol.plot(thetas, mn, color="#1f77b4", lw=2.1, label="Normal Avg")
    ax_pol.fill_between(thetas, mn - sn, mn + sn, color="#1f77b4", alpha=0.17)

    if p == "od":
        ax_pol.set_ylim(-18, 16)
        ax_pol.set_yticks([-10, 0, 10])
        ax_pol.set_yticklabels(["-10%", "0%", "+10%"], fontsize=8)
    else:
        ax_pol.set_ylim(-30, 22)
        ax_pol.set_yticks([-20, -10, 0, 10, 20])
        ax_pol.set_yticklabels(["-20%", "-10%", "0%", "+10%", "+20%"], fontsize=8)

    ax_pol.set_xticks(np.deg2rad([0, 90, 180, 270]))
    ax_pol.set_xticklabels(["Nasal", "Top (Sup.)", "Temporal", "Bottom (Inf.)"], fontsize=9, fontweight="bold")
    ax_pol.tick_params(axis="x", pad=6)
    ax_pol.set_title(f"{title_name}: Outline Inward/Outward Bias", fontsize=11, fontweight="bold", pad=16)
    ax_pol.legend(loc="lower right", bbox_to_anchor=(1.18, -0.13), fontsize=8)

    # 3. Gray-zone attribution bar chart for this structure only
    sub_n = [r for r in records if not r["is_glaucoma"]]
    sub_g = [r for r in records if r["is_glaucoma"]]
    gz_vals = [
        100.0 * np.mean([r[f"{p}_disagreement_err_share"] for r in sub_n]),
        100.0 * np.mean([r[f"{p}_disagreement_err_share"] for r in sub_g]),
    ]
    un_vals = [100.0 - v for v in gz_vals]
    xs = np.array([0, 1])
    ax_bar.bar(xs, gz_vals, width=0.52, color="#f4b400", label="Doctors Disagreed (1-3 votes)")
    ax_bar.bar(xs, un_vals, width=0.52, bottom=gz_vals, color="#d93025", label="All 4 Doctors Agreed")
    for i, gzv in enumerate(gz_vals):
        ax_bar.text(i, gzv * 0.5, f"{gzv:.1f}%", ha="center", va="center", fontweight="bold", color="#111", fontsize=10)
        ax_bar.text(i, gzv + un_vals[i] * 0.5, f"{un_vals[i]:.1f}%", ha="center", va="center", fontweight="bold", color="white", fontsize=10)
    ax_bar.set_xticks(xs)
    ax_bar.set_xticklabels(["Normal Eyes", "Glaucoma Eyes"], fontsize=9.5, fontweight="bold")
    ax_bar.set_ylim(0, 108)
    ax_bar.set_ylabel("% of Mismatched Pixels", fontsize=9.5)
    ax_bar.set_title(f"{title_name}: Are Errors in the Gray Zone?", fontsize=11, fontweight="bold")
    ax_bar.legend(loc="upper right", fontsize=8.2, framealpha=0.92)
    ax_bar.grid(axis="y", linestyle=":", alpha=0.4)

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


def plot_cdr_and_roc_summary(
    records: list[dict[str, Any]], save_path: Path | None = None
) -> plt.Figure:
    """
    2-panel summary for Part 3 (Combined vCDR & Screening):
      - Left: Predicted vCDR vs. 4-Doctor Mean + [Min, Max] spread
      - Right: ROC curves comparing Doctors' GT vCDR vs. Our vCDR and Area-CDR
    """
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    ax1 = axes[0]
    ax1.plot([0.2, 0.95], [0.2, 0.95], color="#222", ls="--", lw=1.4, label="Perfect Match (y = x)")
    ax1.axhline(0.55, color="#888", ls=":", lw=1.1, label="0.55 Cutoff Used Earlier")
    for is_g, name, col in [(False, "Normal", "#1f77b4"), (True, "Glaucoma", "#d62728")]:
        sub = [r for r in records if r["is_glaucoma"] == is_g]
        xm = np.array([r["exp_vcdr_mean"] for r in sub])
        yp = np.array([r["pred_vcdr"] for r in sub])
        xerr_lo = xm - np.array([r["exp_vcdr_min"] for r in sub])
        xerr_hi = np.array([r["exp_vcdr_max"] for r in sub]) - xm
        ax1.errorbar(
            xm, yp, xerr=[xerr_lo, xerr_hi], fmt="o", ms=5, color=col, alpha=0.70,
            ecolor=col, elinewidth=0.9, capsize=2, label=f"{name} (with 4-doc range)",
        )
    in_rng = 100.0 * np.mean([r["vcdr_in_expert_range"] for r in records])
    mae_all = float(np.mean([r["vcdr_abs_err"] for r in records]))
    ax1.set_xlim(0.22, 0.94)
    ax1.set_ylim(0.22, 0.94)
    ax1.set_xlabel("Doctors' Ground-Truth vCDR (Mean & Min-Max Range)", fontsize=9.8)
    ax1.set_ylabel("Our Predicted vCDR", fontsize=9.8)
    ax1.set_title(
        f"Our vCDR vs. Doctors' vCDR (MAE = {mae_all:.3f}, {in_rng:.1f}% Inside Range)",
        fontsize=10.8,
        fontweight="bold",
    )
    ax1.legend(loc="upper left", fontsize=8.4)
    ax1.grid(True, linestyle=":", alpha=0.4)

    ax2 = axes[1]
    y_true = np.array([r["is_glaucoma"] for r in records])
    fpr_exp, tpr_exp, auc_exp = compute_roc_auc(y_true, np.array([r["exp_vcdr_mean"] for r in records]))
    fpr_v, tpr_v, auc_v = compute_roc_auc(y_true, np.array([r["pred_vcdr"] for r in records]))
    fpr_a, tpr_a, auc_a = compute_roc_auc(y_true, np.array([r["pred_acdr"] for r in records]))

    ax2.plot([0, 1], [0, 1], color="#999", ls="--", lw=1.2, label="Random Guess (AUC = 0.500)")
    ax2.plot(fpr_exp, tpr_exp, color="#1b8a4b", lw=2.3, label=f"Doctors' GT vCDR (AUC = {auc_exp:.3f})")
    ax2.plot(fpr_v, tpr_v, color="#d62728", lw=2.2, label=f"Our vCDR (AUC = {auc_v:.3f})")
    ax2.plot(fpr_a, tpr_a, color="#6f42c1", lw=2.0, ls="-.", label=f"Our Area-CDR (AUC = {auc_a:.3f})")
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.03)
    ax2.set_xlabel("False Positive Rate (Healthy Eyes Flagged)", fontsize=9.8)
    ax2.set_ylabel("True Positive Rate (Glaucoma Eyes Caught)", fontsize=9.8)
    ax2.set_title("Glaucoma Detection Across All Possible Cutoffs (ROC)", fontsize=10.8, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(True, linestyle=":", alpha=0.4)

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


# ==============================================================================
# STEP-BY-STEP PIPELINE & R-BEND VISUAL DEBUGGER (ZERO INVENTED LOGIC)
# ==============================================================================


def run_pipeline_with_trace(
    entry: dict[str, Any], pipeline: dict[str, Any]
) -> dict[str, Any]:
    """
    Executes the exact unmodified functions loaded from `PID_ODandCupSegmentation.ipynb`
    and captures their real intermediate local variables via `sys.setprofile` on return,
    so every intermediate step can be inspected visually without inventing or copying
    any algorithm logic.
    """
    img_bgr = cv.imread(str(entry["image_path"]))
    od_soft = cv.imread(str(entry["od_softmap_path"]), cv.IMREAD_GRAYSCALE)
    oc_soft = cv.imread(str(entry["oc_softmap_path"]), cv.IMREAD_GRAYSCALE)
    if img_bgr is None or od_soft is None or oc_soft is None:
        raise FileNotFoundError(f"Missing image or SoftMap for {entry['image_id']}")

    roi_bgr, crop_box = localize_with_crop_coords(
        img_bgr, pipeline["localize_and_crop_od_roi"], target_size=400
    )

    captured: dict[str, dict[str, Any]] = {}
    tracked_names = {
        "build_od_multidimensional_features",
        "segment_optic_disk_joshi",
        "_compute_crossing_number",
        "detect_rbends_joshi",
        "fit_cup_spline_through_rbends",
        "segment_optic_cup_joshi",
    }

    prev_prof = sys.getprofile()

    def _profiler(frame: Any, event: str, arg: Any) -> None:
        if event == "return" and frame.f_code.co_name in tracked_names:
            captured[frame.f_code.co_name] = dict(frame.f_locals)

    sys.setprofile(_profiler)
    try:
        od_smooth = pipeline["segment_optic_disk_joshi"](roi_bgr)
        oc_final = pipeline["segment_optic_cup_joshi"](roi_bgr, od_smooth)
    finally:
        sys.setprofile(prev_prof)

    # Map expert 3/4 GT masks into the same 400x400 ROI solely for side-by-side reference
    x1, y1, x2, y2 = crop_box
    gt_od_roi = cv.resize(
        (od_soft[y1:y2, x1:x2] >= SOFTMAP_CONSENSUS_THRESH).astype(np.uint8) * 255,
        (400, 400),
        interpolation=cv.INTER_NEAREST,
    ) > 0
    gt_oc_roi = cv.resize(
        (oc_soft[y1:y2, x1:x2] >= SOFTMAP_CONSENSUS_THRESH).astype(np.uint8) * 255,
        (400, 400),
        interpolation=cv.INTER_NEAREST,
    ) > 0

    return {
        "entry": entry,
        "roi_rgb": cv.cvtColor(roi_bgr, cv.COLOR_BGR2RGB),
        "od_smooth": od_smooth,
        "oc_final": oc_final,
        "gt_od_roi": gt_od_roi,
        "gt_oc_roi": gt_oc_roi,
        "captured": captured,
    }


def plot_pipeline_debug_steps(
    entry: dict[str, Any],
    pipeline: dict[str, Any],
    save_path: Path | None = None,
) -> plt.Figure:
    """
    Visualizes all 8 internal stages of the teammate's exact segmentation pipeline
    on the 400x400 ROI, highlighting blood-vessel skeletons, junction splits,
    accepted vs. rejected r-bends, pallor anchors, and spline fitting.
    """
    trace = run_pipeline_with_trace(entry, pipeline)
    roi_rgb = trace["roi_rgb"]
    cap = trace["captured"]

    f_od = cap.get("build_od_multidimensional_features", {})
    s_od = cap.get("segment_optic_disk_joshi", {})
    s_oc = cap.get("segment_optic_cup_joshi", {})
    s_rb = cap.get("detect_rbends_joshi", {})
    s_sp = cap.get("fit_cup_spline_through_rbends", {})

    fig, axes = plt.subplots(2, 4, figsize=(18.5, 9.2))
    ax = axes.ravel()

    # 1. Cropped 400x400 ROI
    ax[0].imshow(roi_rgb)
    ax[0].set_title(
        f"1. Localized 400x400 ROI\n{entry['image_id']} ({entry['label']}, {entry['split']})",
        fontsize=9.8,
        fontweight="bold",
    )
    ax[0].axis("off")

    # 2. 3-Channel OD Features + Active Contour vs Ellipse Fit
    feat_rgb = np.stack(
        [f_od["f1_red"], f_od["f2_gabor"], f_od["f3_std"]], axis=-1
    )
    feat_u8 = np.clip(feat_rgb * 255.0, 0, 255).astype(np.uint8)
    _draw_mask_contour(feat_u8, s_od["od_mask"] > 0, (255, 230, 50), thickness=2, dashed=True)
    _draw_mask_contour(feat_u8, trace["od_smooth"] > 0, (40, 235, 90), thickness=2, dashed=False)
    ax[1].imshow(feat_u8)
    ax[1].set_title(
        "2. OD 3-Ch Features + Chan-Vese\nYellow=Raw Contour | Green=Ellipse Fit",
        fontsize=9.5,
    )
    ax[1].axis("off")

    # 3. CIE L*a*b* Pallor Map, Eroded OD Rim Limit & Pallor Hull
    ax[2].imshow(s_oc["pallor_map"], cmap="inferno")
    od_cnt = extract_boundary_points(trace["od_smooth"] > 0)
    er_cnt = extract_boundary_points(s_oc["eroded_od"] > 0)
    if len(od_cnt) > 0:
        ax[2].scatter(od_cnt[:, 0], od_cnt[:, 1], s=0.6, c="#2ecc71", label="OD Rim")
    if len(er_cnt) > 0:
        ax[2].scatter(er_cnt[:, 0], er_cnt[:, 1], s=0.5, c="white", alpha=0.7, label="eroded_od Limit")
    dp = s_oc["dense_pallor"]
    ax[2].plot(
        np.append(dp[:, 0], dp[0, 0]),
        np.append(dp[:, 1], dp[0, 1]),
        color="#00f5d4",
        lw=1.8,
        ls="--",
        label="Pallor Hull",
    )
    ax[2].set_title(
        "3. L*a*b* Pallor Map & Hull\nCyan=Pallor Hull | White=eroded_od",
        fontsize=9.5,
    )
    ax[2].legend(loc="lower left", fontsize=7.2, framealpha=0.82)
    ax[2].axis("off")

    # 4. Multi-Scale Green Black-Hat Blood Vessels Inside OD
    v_vis = (roi_rgb.astype(np.float32) * 0.45).astype(np.uint8)
    vm = s_oc["vessel_mask"] > 0
    v_vis[vm] = [0, 230, 255]
    _draw_mask_contour(v_vis, trace["od_smooth"] > 0, (40, 220, 90), thickness=2)
    ax[3].imshow(v_vis)
    ax[3].set_title(
        "4. Extracted OD Blood Vessels\n(Green Black-Hat Top 20% Mask)",
        fontsize=9.5,
    )
    ax[3].axis("off")

    # 5. Vessel Skeleton & Rutovitz Crossing-Number Splitting
    sk_vis = (roi_rgb.astype(np.float32) * 0.35).astype(np.uint8)
    skel = s_rb.get("skel", np.zeros((400, 400), dtype=np.uint8)) > 0
    clean_skel = s_rb.get("clean_skel", np.zeros((400, 400), dtype=np.uint8)) > 0
    junctions = skel & ~clean_skel
    # Dilate 1px strictly for human visibility on 400x400 plot
    k3 = np.ones((2, 2), np.uint8)
    cs_show = cv.dilate(clean_skel.astype(np.uint8), k3) > 0
    jn_show = cv.dilate(junctions.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    sk_vis[cs_show] = [80, 220, 255]
    sk_vis[jn_show] = [255, 65, 54]
    _draw_mask_contour(sk_vis, s_rb.get("inner_od", trace["od_smooth"]) > 0, (180, 180, 180), thickness=1, dashed=True)
    ax[4].imshow(sk_vis)
    ax[4].set_title(
        "5. Skeleton & Bifurcation Split\nCyan=Segments (CN<=2) | Red=Junctions (CN>=3)",
        fontsize=9.5,
    )
    ax[4].axis("off")

    # 6. Candidate Bends vs. Accepted R-Bends + Radial & Pallor Gates
    ax[5].imshow((roi_rgb.astype(np.float32) * 0.55).astype(np.uint8))
    if np.any(cs_show):
        ys_s, xs_s = np.where(clean_skel)
        ax[5].scatter(xs_s, ys_s, s=1.2, c="#4cc9f0", alpha=0.75)

    od_cx, od_cy = s_rb.get("od_cx", 200.0), s_rb.get("od_cy", 200.0)
    od_r = s_rb.get("od_r", 100.0)
    th_ring = np.linspace(0, 2 * np.pi, 200)
    for frac, lbl_r in [(0.28, "0.28..0.84 R_OD Gate"), (0.84, None)]:
        ax[5].plot(
            od_cx + frac * od_r * np.cos(th_ring),
            od_cy + frac * od_r * np.sin(th_ring),
            color="white",
            ls=":",
            lw=1.1,
            alpha=0.8,
            label=lbl_r,
        )
    ax[5].plot(
        np.append(dp[:, 0], dp[0, 0]),
        np.append(dp[:, 1], dp[0, 1]),
        color="#ff9f1c",
        lw=1.4,
        ls="--",
        label="Pallor Hull",
    )

    local_minima = s_rb.get("local_minima", [])
    rbends = s_oc.get("rbends", np.empty((0, 2), dtype=np.float32))
    acc_set = {(round(float(p[0]), 2), round(float(p[1]), 2)) for p in rbends}
    rej_pts = [(bx, by, th) for bx, by, th in local_minima if (round(bx, 2), round(by, 2)) not in acc_set]
    acc_pts = [(bx, by, th) for bx, by, th in local_minima if (round(bx, 2), round(by, 2)) in acc_set]

    if rej_pts:
        rx, ry, _ = zip(*rej_pts)
        ax[5].scatter(rx, ry, marker="x", s=55, c="#ff4d4d", linewidths=2.0, zorder=5, label=f"Rejected Bends ({len(rej_pts)})")
    if acc_pts:
        ax_x, ax_y, ax_th = zip(*acc_pts)
        ax[5].scatter(ax_x, ax_y, marker="*", s=155, c="#ffe600", edgecolors="#111", linewidths=0.8, zorder=6, label=f"Accepted r-bends ({len(acc_pts)})")
        for bx, by, th in acc_pts:
            ax[5].text(bx + 5, by - 5, f"{th:.0f}°", color="#ffe600", fontsize=8, fontweight="bold")

    ax[5].set_xlim(0, 399)
    ax[5].set_ylim(399, 0)
    ax[5].set_title(
        f"6. R-Bend Detection (ros_len=6)\n Kept={len(acc_pts)} ★ | Filtered Out={len(rej_pts)} ×",
        fontsize=9.5,
    )
    ax[5].legend(loc="lower left", fontsize=7.0, framealpha=0.85)
    ax[5].axis("off")

    # 7. Periodic CubicSpline Anchors (Pallor Knots + R-Bend Knots)
    ax[6].imshow((roi_rgb.astype(np.float32) * 0.55).astype(np.uint8))
    pts_knots = s_sp.get("pts", np.empty((0, 2)))
    cup_poly = s_oc["cup_poly"]
    ax[6].plot(
        np.append(dp[:, 0], dp[0, 0]),
        np.append(dp[:, 1], dp[0, 1]),
        color="#ff9f1c",
        lw=1.3,
        ls=":",
        label="Pallor Before Bends",
    )
    ax[6].plot(
        np.append(cup_poly[:, 0], cup_poly[0, 0]),
        np.append(cup_poly[:, 1], cup_poly[0, 1]),
        color="#ff5adc",
        lw=2.2,
        label="Fitted CubicSpline",
    )
    if len(pts_knots) > 0:
        ax[6].scatter(pts_knots[:, 0], pts_knots[:, 1], s=28, c="#ff9f1c", edgecolors="#111", zorder=4, label="Spline Knots")
    if len(rbends) > 0:
        ax[6].scatter(rbends[:, 0], rbends[:, 1], marker="*", s=150, c="#ffe600", edgecolors="#111", zorder=5, label="r-bend Knots")
    ax[6].set_xlim(0, 399)
    ax[6].set_ylim(399, 0)
    ax[6].set_title(
        "7. CubicSpline Interpolation\nHow r-bends Pull the Pallor Boundary",
        fontsize=9.5,
    )
    ax[6].legend(loc="lower left", fontsize=7.2, framealpha=0.85)
    ax[6].axis("off")

    # 8. Final Masks + R-Bends vs. Doctors' 3/4 Consensus on 400x400 ROI
    fin_vis = roi_rgb.copy()
    _draw_mask_contour(fin_vis, trace["gt_od_roi"], (40, 220, 90), thickness=2, dashed=False)
    _draw_mask_contour(fin_vis, trace["od_smooth"] > 0, (255, 255, 255), thickness=2, dashed=True)
    _draw_mask_contour(fin_vis, trace["gt_oc_roi"], (0, 210, 255), thickness=2, dashed=False)
    _draw_mask_contour(fin_vis, trace["oc_final"] > 0, (255, 90, 220), thickness=2, dashed=True)
    ax[7].imshow(fin_vis)
    if len(rbends) > 0:
        ax[7].scatter(rbends[:, 0], rbends[:, 1], marker="*", s=145, c="#ffe600", edgecolors="#111", zorder=6)
    ax[7].set_title(
        "8. Final Output vs. Doctors' GT\nSolid=Doctors (3/4) | Dashed=Ours | ★=r-bends",
        fontsize=9.5,
        fontweight="bold",
    )
    ax[7].axis("off")

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig
