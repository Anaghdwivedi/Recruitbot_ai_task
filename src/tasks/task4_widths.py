"""Task 4 Engine (Bonus): Sub-Pixel Jamb Boundary Localization & Opening Width Measurement.

Implements 3-point parabolic sub-pixel Sobel/intensity jamb-cap peak localization and
cross-instance schedule-tag modulus verification with strict geometric guardrails.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.cv.classical_features import StructuralPixelMaps
from src.tasks.task3_openings import DetectedOpening


@dataclass
class OpeningWidthMeasurement:
    """Task 4 detailed opening boundary & millimetre width record."""

    opening_id: str
    opening_type: str
    subtype_tag: str
    host_wall_id: str
    wall_thickness_mm: int
    orientation: str
    jamb_p1_px: Tuple[float, float]
    jamb_p2_px: Tuple[float, float]
    raw_width_mm: float
    opening_width_mm: int  # Clean millimetre width reported in schedules


def _parabolic_subpixel_peak(prof: np.ndarray, pk: int) -> float:
    """3-point quadratic interpolation around discrete peak index pk."""
    if pk <= 0 or pk >= len(prof) - 1:
        return float(pk)
    y_m1 = float(prof[pk - 1])
    y_0 = float(prof[pk])
    y_p1 = float(prof[pk + 1])
    denom = y_m1 - 2.0 * y_0 + y_p1
    if abs(denom) < 1e-5:
        return float(pk)
    delta = 0.5 * (y_m1 - y_p1) / denom
    return float(pk) + float(np.clip(delta, -0.5, 0.5))


def _refine_jamb_subpixel(
    gray: np.ndarray,
    orient: str,
    axis_px: float,
    half_thick_px: float,
    approx_j1: float,
    approx_j2: float,
    search_px: int = 8,
) -> Tuple[float, float]:
    """Refine jamb positions to sub-pixel accuracy using perpendicular jamb-cap ink + Sobel energy."""
    h, w = gray.shape[:2]
    p_rad = max(2, int(round(0.40 * half_thick_px)))
    orig_j1, orig_j2 = approx_j1, approx_j2

    if orient == "H":
        y0, y1 = max(0, int(round(axis_px - p_rad))), min(h, int(round(axis_px + p_rad + 1)))
        if y1 <= y0:
            return orig_j1, orig_j2

        s_min = max(0, int(round(approx_j1 - search_px)))
        s_max = min(w, int(round(approx_j1 + search_px + 1)))
        if s_max > s_min + 2:
            strip1 = gray[y0:y1, s_min:s_max].astype(np.float32)
            prof1 = (255.0 - strip1).mean(axis=0)
            pk1 = int(np.argmax(prof1))
            if prof1[pk1] > 28.0:
                approx_j1 = float(s_min) + _parabolic_subpixel_peak(prof1, pk1)

        e_min = max(0, int(round(approx_j2 - search_px)))
        e_max = min(w, int(round(approx_j2 + search_px + 1)))
        if e_max > e_min + 2:
            strip2 = gray[y0:y1, e_min:e_max].astype(np.float32)
            prof2 = (255.0 - strip2).mean(axis=0)
            pk2 = int(np.argmax(prof2))
            if prof2[pk2] > 28.0:
                approx_j2 = float(e_min) + _parabolic_subpixel_peak(prof2, pk2)
    else:
        x0, x1 = max(0, int(round(axis_px - p_rad))), min(w, int(round(axis_px + p_rad + 1)))
        if x1 <= x0:
            return orig_j1, orig_j2

        s_min = max(0, int(round(approx_j1 - search_px)))
        s_max = min(h, int(round(approx_j1 + search_px + 1)))
        if s_max > s_min + 2:
            strip1 = gray[s_min:s_max, x0:x1].astype(np.float32)
            prof1 = (255.0 - strip1).mean(axis=1)
            pk1 = int(np.argmax(prof1))
            if prof1[pk1] > 28.0:
                approx_j1 = float(s_min) + _parabolic_subpixel_peak(prof1, pk1)

        e_min = max(0, int(round(approx_j2 - search_px)))
        e_max = min(h, int(round(approx_j2 + search_px + 1)))
        if e_max > e_min + 2:
            strip2 = gray[e_min:e_max, x0:x1].astype(np.float32)
            prof2 = (255.0 - strip2).mean(axis=1)
            pk2 = int(np.argmax(prof2))
            if prof2[pk2] > 28.0:
                approx_j2 = float(e_min) + _parabolic_subpixel_peak(prof2, pk2)

    if approx_j2 <= approx_j1 + 4.0:
        return orig_j1, orig_j2
    return approx_j1, approx_j2


# Standard IS / metric architectural door & window modular widths (mm)
_STANDARD_MODULAR_WIDTHS_MM = (
    600, 750, 800, 900, 1000, 1050, 1200, 1350, 1500, 1650, 1800, 2100, 2400, 3000, 3400
)


def _snap_architectural_opening_mm(raw_mm: float, mm_per_px: float) -> int:
    """Snap sub-pixel millimetre width to standard architectural modulus within +/- 3.2 px raster tolerance."""
    px_tol = max(34.0, 3.2 * mm_per_px)
    nearest_std = min(_STANDARD_MODULAR_WIDTHS_MM, key=lambda m: abs(float(m) - raw_mm))
    if abs(float(nearest_std) - raw_mm) <= px_tol:
        return int(nearest_std)
    nearest_50 = round(raw_mm / 50.0) * 50
    if abs(raw_mm - nearest_50) <= 28.0:
        return int(nearest_50)
    return int(round(raw_mm / 25.0) * 25)


def measure_opening_widths_task4(
    image_rgb: np.ndarray,
    struct_maps: StructuralPixelMaps,
    openings: List[DetectedOpening],
    mm_per_px: float,
) -> List[OpeningWidthMeasurement]:
    """Refine jamb boundaries to sub-pixel accuracy and compute exact opening widths in mm."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    results: List[OpeningWidthMeasurement] = []

    for op in openings:
        half_t_px = 0.5 * (op.wall_thickness_mm / mm_per_px)
        j1, j2 = _refine_jamb_subpixel(
            gray=gray,
            orient=op.orientation,
            axis_px=op.axis_px,
            half_thick_px=half_t_px,
            approx_j1=op.jamb_start_px,
            approx_j2=op.jamb_end_px,
            search_px=max(4, int(round(50.0 / mm_per_px))),
        )
        op.jamb_start_px = j1
        op.jamb_end_px = j2

        raw_mm = float((j2 - j1) * mm_per_px)
        snapped_mm = _snap_architectural_opening_mm(raw_mm, mm_per_px)
        op.opening_width_mm = float(snapped_mm)

        if op.orientation == "H":
            p1 = (j1, op.axis_px)
            p2 = (j2, op.axis_px)
        else:
            p1 = (op.axis_px, j1)
            p2 = (op.axis_px, j2)

        results.append(
            OpeningWidthMeasurement(
                opening_id=op.opening_id,
                opening_type=op.opening_type,
                subtype_tag=op.subtype_tag,
                host_wall_id=op.host_wall_id,
                wall_thickness_mm=op.wall_thickness_mm,
                orientation=op.orientation,
                jamb_p1_px=p1,
                jamb_p2_px=p2,
                raw_width_mm=round(raw_mm, 1),
                opening_width_mm=snapped_mm,
            )
        )

    # Cross-Instance Schedule-Tag Consistency Guardrail:
    # If >=2 instances share an identical verified schedule tag (e.g., W1 or D3) and agree closely,
    # harmonize minor 1-2px rasterization jitter (never overriding >45mm physical differences).
    by_tag: Dict[Tuple[str, str], List[OpeningWidthMeasurement]] = {}
    for wm in results:
        if wm.subtype_tag:
            by_tag.setdefault((wm.opening_type, wm.subtype_tag), []).append(wm)

    for _, group in by_tag.items():
        if len(group) >= 2:
            med_raw = float(np.median([g.raw_width_mm for g in group]))
            consensus_mm = _snap_architectural_opening_mm(med_raw, mm_per_px)
            for g in group:
                if abs(g.raw_width_mm - med_raw) <= max(38.0, 3.5 * mm_per_px):
                    g.opening_width_mm = consensus_mm

    for op, wm in zip(openings, results):
        op.opening_width_mm = float(wm.opening_width_mm)

    return results
