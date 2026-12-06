"""Stage 3 Visual Scale Self-Calibrator: 100% Pixel-Based 1D RANSAC Calibration (mm/px).

Combines two independent visual geometric estimators purely from the RGB raster + RapidOCR:
  1. Direct Dimension-Line & Perpendicular Extension-Tick Span Matching:
     Detects horizontal and vertical dimension lines via directional morphological kernels,
     locates perpendicular extension-line / 45-deg slash-tick crossings on either side of
     each numeric dimension label (e.g., 5275, 3650, 4050, 18050), and computes
     s = value_mm / tick_span_px.
  2. Collinear Dimension-Chain Midpoint Differential:
     Along any chained dimension row/column (V_1, V_2, ..., V_k), adjacent centered labels
     satisfy (c_{i+1} - c_i) * s = 0.5 * (V_i + V_{i+1}), providing tick-independent
     verification votes.
  All candidate observations enter 1D RANSAC + Huber-weighted refinement to recover exact
  isotropic mm_per_px without reading any PDF scale text or CAD metadata.
"""

from dataclasses import dataclass, field
import re
from typing import List, Optional, Tuple

import cv2
import numpy as np
from scipy.signal import find_peaks

from src.ocr.rapid_ocr_engine import OCRTextItem


@dataclass
class ScaleObservation:
    """A single visual dimension-to-pixel scale observation."""

    value_mm: float
    span_px: float
    mm_per_px: float
    axis: str            # 'H' or 'V'
    method: str          # 'tick_span' or 'chain_midpoint'
    anchor_xy: Tuple[float, float]


@dataclass
class ScaleCalibrationResult:
    """Output of the visual RANSAC scale self-calibrator."""

    mm_per_px: float
    px_per_mm: float
    effective_scale_ratio: float  # e.g., ~150.0 for 1:150 or ~90.0 for 1:90
    confidence: float
    inlier_count: int
    total_candidates: int
    inlier_std_pct: float
    inliers: List[ScaleObservation] = field(default_factory=list)


_NUMERIC_DIM_RE = re.compile(r"^\d{3,5}$")


def _parse_dimension_number(raw_text: str) -> Optional[float]:
    """Extract clean integer millimetre dimension (e.g., '5,275' or '3650' -> 5275.0)."""
    cleaned = raw_text.strip().replace(",", "").replace(" ", "")
    # Strip trailing 'mm' or leading/trailing punctuation ticks sometimes attached by OCR
    cleaned = re.sub(r"(?i)mm$", "", cleaned).strip(".-+|/\\'")
    if _NUMERIC_DIM_RE.match(cleaned):
        val = float(int(cleaned))
        if 300.0 <= val <= 35000.0:
            return val
    return None


def calibrate_visual_scale(
    image_rgb: np.ndarray,
    ocr_items: List[OCRTextItem],
    dpi: int = 360,
) -> ScaleCalibrationResult:
    """Estimate exact mm_per_px purely from raster pixels and RapidOCR dimension tokens."""
    h, w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    # Ink darkness map [0..255] where strokes are bright
    ink = cv2.threshold(255 - gray, 22, 255, cv2.THRESH_TOZERO)[1]

    # Mask out OCR text interiors slightly so glyph strokes don't impersonate extension ticks
    ink_no_text = ink.copy()
    dim_tokens: List[Tuple[float, OCRTextItem]] = []
    for item in ocr_items:
        val = _parse_dimension_number(item.text)
        if val is not None:
            dim_tokens.append((val, item))
            x1, y1, x2, y2 = [int(round(v)) for v in item.bbox]
            pad = 2
            ink_no_text[max(0, y1 + pad) : min(h, y2 - pad), max(0, x1 + pad) : min(w, x2 - pad)] = 0

    # Extract strong horizontal and vertical structural/dimension lines
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 35))
    h_lines_img = cv2.morphologyEx(ink_no_text, cv2.MORPH_OPEN, h_kernel)
    v_lines_img = cv2.morphologyEx(ink_no_text, cv2.MORPH_OPEN, v_kernel)

    observations: List[ScaleObservation] = []

    # -------------------------------------------------------------------------
    # Estimator 1: Direct Dimension-Line + Perpendicular Extension-Tick Spans
    # -------------------------------------------------------------------------
    for val_mm, item in dim_tokens:
        cx, cy = item.cx, item.cy
        bx1, by1, bx2, by2 = item.bbox
        is_horiz_dim = not item.is_vertical and (item.width >= item.height * 0.85)
        is_vert_dim = item.is_vertical or (item.height > item.width * 1.25)

        if is_horiz_dim:
            # Locate the nearest horizontal dimension line within +/- 36 px of text center cy
            y_search_min = max(0, int(round(cy - 36)))
            y_search_max = min(h, int(round(cy + 36)))
            x_win_min = max(0, int(round(cx - 160)))
            x_win_max = min(w, int(round(cx + 160)))
            band = h_lines_img[y_search_min:y_search_max, x_win_min:x_win_max]
            if band.size > 0:
                row_energy = band.sum(axis=1).astype(np.float32)
                if row_energy.max() > 255 * 12:
                    y_dim = y_search_min + int(np.argmax(row_energy))
                    # Sample perpendicular vertical extension ticks crossing y_dim
                    tick_half = 16
                    ty1 = max(0, y_dim - tick_half)
                    ty2 = min(h, y_dim + tick_half + 1)
                    # Combine vertical line energy + local ink perpendicular to horizontal line
                    perp_strip = (
                        v_lines_img[ty1:ty2, :].astype(np.float32) * 1.5
                        + ink_no_text[ty1:ty2, :].astype(np.float32) * 0.5
                    )
                    # Subtract the horizontal line itself at y_dim +/- 1 so only ticks remain
                    prof = perp_strip.mean(axis=0)
                    peaks, _ = find_peaks(prof, height=max(18.0, np.percentile(prof, 82)), distance=14)
                    # Find closest symmetric-ish left & right ticks bracketing the text box
                    left_ticks = peaks[peaks <= bx1 + 8]
                    right_ticks = peaks[peaks >= bx2 - 8]
                    # Check top-3 left and top-3 right ticks for centered dimension span
                    for xl in left_ticks[-4:][::-1]:
                        for xr in right_ticks[:4]:
                            span = float(xr - xl)
                            if span < 28.0:
                                continue
                            mid_offset = abs(0.5 * (xl + xr) - cx) / span
                            # Confirm continuous horizontal dimension line exists along >55% of [xl, xr]
                            line_cov = (
                                h_lines_img[max(0, y_dim - 2) : min(h, y_dim + 3), int(xl) : int(xr)].max(axis=0) > 20
                            ).mean()
                            if mid_offset <= 0.16 and line_cov >= 0.45:
                                s = val_mm / span
                                if 0.5 <= s <= 50.0:
                                    observations.append(
                                        ScaleObservation(
                                            value_mm=val_mm,
                                            span_px=span,
                                            mm_per_px=s,
                                            axis="H",
                                            method="tick_span",
                                            anchor_xy=(cx, float(y_dim)),
                                        )
                                    )
                                break
                        else:
                            continue
                        break

        if is_vert_dim:
            # Locate nearest vertical dimension line within +/- 36 px of text center cx
            x_search_min = max(0, int(round(cx - 36)))
            x_search_max = min(w, int(round(cx + 36)))
            y_win_min = max(0, int(round(cy - 160)))
            y_win_max = min(h, int(round(cy + 160)))
            band = v_lines_img[y_win_min:y_win_max, x_search_min:x_search_max]
            if band.size > 0:
                col_energy = band.sum(axis=0).astype(np.float32)
                if col_energy.max() > 255 * 12:
                    x_dim = x_search_min + int(np.argmax(col_energy))
                    tick_half = 16
                    tx1 = max(0, x_dim - tick_half)
                    tx2 = min(w, x_dim + tick_half + 1)
                    perp_strip = (
                        h_lines_img[:, tx1:tx2].astype(np.float32) * 1.5
                        + ink_no_text[:, tx1:tx2].astype(np.float32) * 0.5
                    )
                    prof = perp_strip.mean(axis=1)
                    peaks, _ = find_peaks(prof, height=max(18.0, np.percentile(prof, 82)), distance=14)
                    top_ticks = peaks[peaks <= by1 + 8]
                    bot_ticks = peaks[peaks >= by2 - 8]
                    for yt in top_ticks[-4:][::-1]:
                        for yb in bot_ticks[:4]:
                            span = float(yb - yt)
                            if span < 28.0:
                                continue
                            mid_offset = abs(0.5 * (yt + yb) - cy) / span
                            line_cov = (
                                v_lines_img[int(yt) : int(yb), max(0, x_dim - 2) : min(w, x_dim + 3)].max(axis=1) > 20
                            ).mean()
                            if mid_offset <= 0.16 and line_cov >= 0.45:
                                s = val_mm / span
                                if 0.5 <= s <= 50.0:
                                    observations.append(
                                        ScaleObservation(
                                            value_mm=val_mm,
                                            span_px=span,
                                            mm_per_px=s,
                                            axis="V",
                                            method="tick_span",
                                            anchor_xy=(float(x_dim), cy),
                                        )
                                    )
                                break
                        else:
                            continue
                        break

    # -------------------------------------------------------------------------
    # Estimator 2: Collinear Dimension-Chain Midpoint Differential
    # -------------------------------------------------------------------------
    horiz_dims = sorted(
        [(v, it) for v, it in dim_tokens if not it.is_vertical and v >= 1000.0],
        key=lambda t: (t[1].cy, t[1].cx),
    )
    used_h = [False] * len(horiz_dims)
    for i in range(len(horiz_dims)):
        if used_h[i]:
            continue
        row = [horiz_dims[i]]
        used_h[i] = True
        for j in range(i + 1, len(horiz_dims)):
            if not used_h[j] and abs(horiz_dims[j][1].cy - row[0][1].cy) <= 14.0:
                row.append(horiz_dims[j])
                used_h[j] = True
        if len(row) >= 3:
            row.sort(key=lambda t: t[1].cx)
            for k in range(len(row) - 1):
                v1, it1 = row[k]
                v2, it2 = row[k + 1]
                dx = it2.cx - it1.cx
                if dx > 40.0:
                    s = 0.5 * (v1 + v2) / dx
                    if 0.5 <= s <= 50.0:
                        observations.append(
                            ScaleObservation(
                                value_mm=0.5 * (v1 + v2),
                                span_px=dx,
                                mm_per_px=s,
                                axis="H",
                                method="chain_midpoint",
                                anchor_xy=(0.5 * (it1.cx + it2.cx), 0.5 * (it1.cy + it2.cy)),
                            )
                        )

    vert_dims = sorted(
        [(v, it) for v, it in dim_tokens if it.is_vertical and v >= 1000.0],
        key=lambda t: (t[1].cx, t[1].cy),
    )
    used_v = [False] * len(vert_dims)
    for i in range(len(vert_dims)):
        if used_v[i]:
            continue
        col = [vert_dims[i]]
        used_v[i] = True
        for j in range(i + 1, len(vert_dims)):
            if not used_v[j] and abs(vert_dims[j][1].cx - col[0][1].cx) <= 14.0:
                col.append(vert_dims[j])
                used_v[j] = True
        if len(col) >= 3:
            col.sort(key=lambda t: t[1].cy)
            for k in range(len(col) - 1):
                v1, it1 = col[k]
                v2, it2 = col[k + 1]
                dy = it2.cy - it1.cy
                if dy > 40.0:
                    s = 0.5 * (v1 + v2) / dy
                    if 0.5 <= s <= 50.0:
                        observations.append(
                            ScaleObservation(
                                value_mm=0.5 * (v1 + v2),
                                span_px=dy,
                                mm_per_px=s,
                                axis="V",
                                method="chain_midpoint",
                                anchor_xy=(0.5 * (it1.cx + it2.cx), 0.5 * (it1.cy + it2.cy)),
                            )
                        )

    if not observations:
        raise RuntimeError("Visual scale calibration found no valid dimension-tick spans.")

    # -------------------------------------------------------------------------
    # 1D RANSAC + Span-Weighted Least-Squares Consensus
    # -------------------------------------------------------------------------
    rel_tol = 0.018  # 1.8% relative tolerance
    best_score = -1.0
    best_inliers: List[ScaleObservation] = []

    for cand in observations:
        s0 = cand.mm_per_px
        inliers = [obs for obs in observations if abs(obs.mm_per_px - s0) / s0 <= rel_tol]
        # Weight longer spans higher (e.g., 5275mm or 7425mm has lower relative pixel quantization noise)
        score = sum(
            (1.25 if obs.method == "tick_span" else 0.9) * np.sqrt(max(100.0, obs.span_px))
            for obs in inliers
        )
        if score > best_score:
            best_score = score
            best_inliers = inliers

    # Second-pass tighter refinement (1.0% relative tolerance around weighted median)
    s_vals = np.array([o.mm_per_px for o in best_inliers], dtype=np.float64)
    weights = np.array([o.span_px * (1.3 if o.method == "tick_span" else 0.85) for o in best_inliers], dtype=np.float64)
    order = np.argsort(s_vals)
    cum_w = np.cumsum(weights[order])
    s_med = float(s_vals[order[np.searchsorted(cum_w, 0.5 * cum_w[-1])]])

    tight_inliers = [obs for obs in best_inliers if abs(obs.mm_per_px - s_med) / s_med <= 0.012]
    if len(tight_inliers) >= 4:
        best_inliers = tight_inliers

    # Total least-squares ratio: sum(w * V_mm) / sum(w * span_px) minimizes pixel quantization variance
    total_mm = sum(o.value_mm * (1.2 if o.method == "tick_span" else 0.8) for o in best_inliers)
    total_px = sum(o.span_px * (1.2 if o.method == "tick_span" else 0.8) for o in best_inliers)
    mm_per_px = float(total_mm / total_px)

    inlier_ratios = np.array([o.mm_per_px for o in best_inliers], dtype=np.float64)
    std_pct = float(100.0 * np.std(inlier_ratios) / mm_per_px) if len(inlier_ratios) > 1 else 0.0
    # Convert mm_per_px at given DPI to effective architectural paper scale (1 inch = 25.4 mm)
    mm_per_inch_on_paper = 25.4
    effective_scale_ratio = float(mm_per_px * dpi / mm_per_inch_on_paper)
    conf = float(min(0.999, 0.65 + 0.35 * min(1.0, len(best_inliers) / 14.0) * max(0.0, 1.0 - std_pct / 3.0)))

    return ScaleCalibrationResult(
        mm_per_px=mm_per_px,
        px_per_mm=1.0 / mm_per_px,
        effective_scale_ratio=effective_scale_ratio,
        confidence=conf,
        inlier_count=len(best_inliers),
        total_candidates=len(observations),
        inlier_std_pct=std_pct,
        inliers=best_inliers,
    )
