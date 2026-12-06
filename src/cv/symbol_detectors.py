"""Stage 4B Visual Symbol Detectors: Grid Bubbles/Leaders, Door Arcs & Window Strips.

100% pixel-based detection using OpenCV Hough/Contour geometry, HSV/ink projections,
leader-line tracing, and RapidOCR Pass-3 symbol recognition.
"""

from dataclasses import dataclass
import math
import re
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from src.cv.classical_features import StructuralPixelMaps
from src.ocr.rapid_ocr_engine import OCRTextItem, RapidOCREngine


@dataclass
class GridBubble:
    """Detected circular margin grid bubble in pixel space."""

    raw_label: str
    label: str
    category: str       # 'alphabetical' or 'numbered'
    side: str           # 'top', 'bottom', 'left', 'right'
    cx: float
    cy: float
    radius: float
    traced_axis_px: float  # Inward-traced coordinate past any leader elbow jog


@dataclass
class DetectedGridLine:
    """Resolved spanning architectural grid line in pixel space."""

    label: str
    category: str          # 'alphabetical' or 'numbered'
    orientation: str       # 'V' (vertical line at x=coord_px) or 'H' (horizontal line at y=coord_px)
    coord_px: float
    span_start_px: float
    span_end_px: float
    bubbles: List[GridBubble]


_CONFUSABLE_TO_DIGIT = {"I": "1", "l": "1", "|": "1", "O": "0", "o": "0", "S": "5", "B": "8", "Z": "2"}
_CONFUSABLE_TO_ALPHA = {"1": "I", "|": "I", "l": "I", "0": "O", "8": "B", "5": "S", "2": "Z"}


def _clean_bubble_token(txt: str) -> str:
    t = txt.strip().strip("()[]{}.,-_:;/\\'")
    t = re.sub(r"\s+", "", t)
    return t


def _trace_leader_inward(
    ink_or_grid: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    side: str,
    max_trace_px: int = 260,
) -> float:
    """Trace grid leader polyline inward from bubble perimeter past any 45/90-deg elbow jog."""
    h, w = ink_or_grid.shape[:2]
    # Walk inward in steps from 1.15*r to max_trace_px, tracking connected stroke centroid
    if side in ("left", "right"):
        # Grid line is Horizontal -> we want its true inward Y coordinate!
        cur_y = cy
        step_dir = 1 if side == "left" else -1
        start_x = int(round(cx + step_dir * (radius + 4)))
        end_x = int(np.clip(cx + step_dir * max_trace_px, 0, w - 1))
        xs = range(start_x, end_x, step_dir * 4)
        tracked_ys: List[float] = []
        for x in xs:
            x0, x1 = max(0, x - 2), min(w, x + 3)
            y0, y1 = max(0, int(round(cur_y - 22))), min(h, int(round(cur_y + 23)))
            patch = ink_or_grid[y0:y1, x0:x1]
            if patch.size == 0:
                break
            ys_rel, _ = np.where(patch > 0)
            if len(ys_rel) == 0:
                continue
            # Pick stroke pixels closest to cur_y
            abs_ys = y0 + ys_rel.astype(np.float32)
            close = abs_ys[np.abs(abs_ys - cur_y) <= 16.0]
            if len(close) > 0:
                cur_y = float(np.median(close))
                tracked_ys.append(cur_y)
        # Once past the elbow (~last 40% of trace), median Y equals the straight grid line!
        if len(tracked_ys) >= 4:
            tail = tracked_ys[len(tracked_ys) // 2 :]
            return float(np.median(tail))
        return float(cur_y)
    else:
        # side in ('top', 'bottom') -> Grid line is Vertical -> we want its inward X coordinate!
        cur_x = cx
        step_dir = 1 if side == "top" else -1
        start_y = int(round(cy + step_dir * (radius + 4)))
        end_y = int(np.clip(cy + step_dir * max_trace_px, 0, h - 1))
        ys = range(start_y, end_y, step_dir * 4)
        tracked_xs: List[float] = []
        for y in ys:
            y0, y1 = max(0, y - 2), min(h, y + 3)
            x0, x1 = max(0, int(round(cur_x - 22))), min(w, int(round(cur_x + 23)))
            patch = ink_or_grid[y0:y1, x0:x1]
            if patch.size == 0:
                break
            _, xs_rel = np.where(patch > 0)
            if len(xs_rel) == 0:
                continue
            abs_xs = x0 + xs_rel.astype(np.float32)
            close = abs_xs[np.abs(abs_xs - cur_x) <= 16.0]
            if len(close) > 0:
                cur_x = float(np.median(close))
                tracked_xs.append(cur_x)
        if len(tracked_xs) >= 4:
            tail = tracked_xs[len(tracked_xs) // 2 :]
            return float(np.median(tail))
        return float(cur_x)


def detect_grid_system(
    image_rgb: np.ndarray,
    struct_maps: StructuralPixelMaps,
    ocr_engine: RapidOCREngine,
    ocr_items: List[OCRTextItem],
    dpi: int = 360,
) -> List[DetectedGridLine]:
    """Detect margin grid bubbles, disambiguate labels, trace elbows, and lock spanning grid lines."""
    h, w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    scale_f = dpi / 360.0

    # 1. Detect candidate grid bubble circles via HoughCircles + Ring Perimeter Verification
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    min_r = max(16, int(round(22 * scale_f)))
    max_r = max(min_r + 12, int(round(68 * scale_f)))
    min_dist = max(24, int(round(36 * scale_f)))

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.0,
        minDist=min_dist,
        param1=90,
        param2=23,
        minRadius=min_r,
        maxRadius=max_r,
    )

    ink_dark = (gray < 215).astype(np.uint8)
    trace_mask = np.logical_or(ink_dark > 0, struct_maps.grid_line_mask > 0).astype(np.uint8)

    # Bounding box of structural walls to know where the building footprint sits
    wy, wx = np.where(struct_maps.wall_mask > 0)
    if len(wx) > 50:
        bldg_x1, bldg_x2 = float(np.percentile(wx, 1)), float(np.percentile(wx, 99))
        bldg_y1, bldg_y2 = float(np.percentile(wy, 1)), float(np.percentile(wy, 99))
    else:
        bldg_x1, bldg_x2 = 0.15 * w, 0.85 * w
        bldg_y1, bldg_y2 = 0.15 * h, 0.85 * h

    raw_circles: List[Tuple[float, float, float]] = []
    margin_clear = 115.0 * scale_f  # Strictly outside wall-mounted W1/D3 callout circles!
    if circles is not None:
        for c in circles[0]:
            cx, cy, r = float(c[0]), float(c[1]), float(c[2])
            # True architectural grid bubbles sit in the outer sheet margins well clear of exterior walls
            in_outer_margin = (
                cx < bldg_x1 - margin_clear
                or cx > bldg_x2 + margin_clear
                or cy < bldg_y1 - margin_clear
                or cy > bldg_y2 + margin_clear
            )
            if not in_outer_margin:
                continue
            # Check circular ring ink coverage along 36 angular samples
            angles = np.linspace(0, 2 * np.pi, 36, endpoint=False)
            ring_hits = 0
            for ang in angles:
                hit = False
                for dr in (-2.0, -1.0, 0.0, 1.0, 2.0):
                    px = int(round(cx + (r + dr) * math.cos(ang)))
                    py = int(round(cy + (r + dr) * math.sin(ang)))
                    if 0 <= px < w and 0 <= py < h and ink_dark[py, px] > 0:
                        hit = True
                        break
                if hit:
                    ring_hits += 1
            # Also ensure interior isn't solid dark fill (like section arrow circle)
            iy0, iy1 = max(0, int(cy - 0.5 * r)), min(h, int(cy + 0.5 * r))
            ix0, ix1 = max(0, int(cx - 0.5 * r)), min(w, int(cx + 0.5 * r))
            interior_dark_frac = float(ink_dark[iy0:iy1, ix0:ix1].mean()) if iy1 > iy0 and ix1 > ix0 else 1.0
            if ring_hits >= 23 and 0.015 <= interior_dark_frac <= 0.48:
                raw_circles.append((cx, cy, r))

    # Assign each circle to a margin side ('top', 'bottom', 'left', 'right') and read label
    side_groups: Dict[str, List[Tuple[float, float, float, str]]] = {
        "top": [],
        "bottom": [],
        "left": [],
        "right": [],
    }
    for cx, cy, r in raw_circles:
        # Determine which side of the building footprint this bubble belongs to
        d_top = max(0.0, bldg_y1 - cy)
        d_bot = max(0.0, cy - bldg_y2)
        d_left = max(0.0, bldg_x1 - cx)
        d_right = max(0.0, cx - bldg_x2)
        best_side, best_d = max(
            [("top", d_top), ("bottom", d_bot), ("left", d_left), ("right", d_right)],
            key=lambda kv: kv[1],
        )
        if best_d <= 0.0:
            # Fallback to sheet edge proximity
            best_side = min(
                [("top", cy), ("bottom", h - cy), ("left", cx), ("right", w - cx)],
                key=lambda kv: kv[1],
            )[0]

        # First check if Pass 1/2 OCR already found a clean centered token inside this circle
        inside_tokens = [
            it
            for it in ocr_items
            if math.hypot(it.cx - cx, it.cy - cy) <= r * 0.72 and len(_clean_bubble_token(it.text)) <= 2
        ]
        txt = ""
        conf = 0.0
        if inside_tokens:
            best_it = max(inside_tokens, key=lambda t: t.confidence)
            txt = _clean_bubble_token(best_it.text)
            conf = best_it.confidence

        # Always cross-verify with Pass 3 Circle-Masked Direct SVTR Recognizer
        x0, y0 = max(0, int(round(cx - r))), max(0, int(round(cy - r)))
        x1, y1 = min(w, int(round(cx + r))), min(h, int(round(cy + r)))
        p3_txt, p3_conf = ocr_engine.recognize_symbol_crop(
            image_rgb[y0:y1, x0:x1], mask_circle_border=True, try_rotations=False
        )
        p3_clean = _clean_bubble_token(p3_txt)
        if p3_clean and len(p3_clean) <= 2 and (not txt or p3_conf >= conf - 0.05):
            txt = p3_clean

        if txt:
            side_groups[best_side].append((cx, cy, r, txt))

    # Filter each side to its coherent collinear bubble band (rejecting stray detail callout circles)
    bubbles: List[GridBubble] = []
    for side, entries in side_groups.items():
        if len(entries) < 2:
            continue
        # Cluster along perpendicular margin coordinate (cy for top/bottom, cx for left/right)
        perp_vals = np.array([e[1] if side in ("top", "bottom") else e[0] for e in entries])
        # Find dominant margin band within +/- 80 px AND consistent circle radius (+/- 22%)
        best_band: List[Tuple[float, float, float, str]] = []
        for p0, r0 in zip(perp_vals, [e[2] for e in entries]):
            band = [
                e
                for e, pv in zip(entries, perp_vals)
                if abs(pv - p0) <= 80.0 * scale_f and abs(e[2] - r0) <= 0.22 * r0
            ]
            if len(band) > len(best_band):
                best_band = band

        if len(best_band) < 2:
            continue

        med_r = float(np.median([e[2] for e in best_band]))
        best_band = [e for e in best_band if abs(e[2] - med_r) <= 0.20 * med_r]

        # Determine whether this margin band is predominantly Alphabetical (A, B, C...) or Numbered (1, 2, 3...)
        alpha_votes = sum(1 for _, _, _, t in best_band if t.isalpha() and t.upper() not in ("I", "O"))
        digit_votes = sum(1 for _, _, _, t in best_band if t.isdigit() and t not in ("0", "1"))
        is_alpha_band = alpha_votes >= digit_votes and alpha_votes > 0

        # Sort along the axis and repair confusable 1-char glyphs ('I' <-> '1', 'O' <-> '0')
        best_band.sort(key=lambda e: e[0] if side in ("top", "bottom") else e[1])
        for cx, cy, r, raw_t in best_band:
            norm = raw_t.upper() if is_alpha_band else raw_t
            if is_alpha_band:
                if norm in _CONFUSABLE_TO_ALPHA:
                    norm = _CONFUSABLE_TO_ALPHA[norm]
                if not (len(norm) == 1 and "A" <= norm <= "Z"):
                    continue
                cat = "alphabetical"
            else:
                if norm in _CONFUSABLE_TO_DIGIT:
                    norm = _CONFUSABLE_TO_DIGIT[norm]
                if not (norm.isdigit() and 1 <= int(norm) <= 30):
                    continue
                norm = str(int(norm))
                cat = "numbered"

            traced = _trace_leader_inward(
                trace_mask, cx, cy, r, side=side, max_trace_px=int(round(270 * scale_f))
            )
            bubbles.append(
                GridBubble(
                    raw_label=raw_t,
                    label=norm,
                    category=cat,
                    side=side,
                    cx=cx,
                    cy=cy,
                    radius=r,
                    traced_axis_px=traced,
                )
            )

    # 2. Extract Long Spanning Cyan/Grid Axis Peaks across the Building Interior
    bx0, bx1 = max(0, int(bldg_x1 - 40)), min(w, int(bldg_x2 + 40))
    by0, by1 = max(0, int(bldg_y1 - 40)), min(h, int(bldg_y2 + 40))

    # Vertical grid line peaks (summed over building Y span)
    v_grid_proj = struct_maps.grid_line_mask[by0:by1, :].sum(axis=0).astype(np.float32)
    v_grid_smooth = cv2.GaussianBlur(v_grid_proj.reshape(1, -1), (1, 5), 0.8).ravel()
    v_peaks, _ = find_peaks(
        v_grid_smooth,
        height=max(25.0, 0.08 * (by1 - by0)),
        distance=max(7, int(round(9 * scale_f))),  # Allows 75mm twin grids (~12px apart at 360 DPI)!
    )

    # Horizontal grid line peaks (summed over building X span)
    h_grid_proj = struct_maps.grid_line_mask[:, bx0:bx1].sum(axis=1).astype(np.float32)
    h_grid_smooth = cv2.GaussianBlur(h_grid_proj.reshape(-1, 1), (5, 1), 0.8).ravel()
    h_peaks, _ = find_peaks(
        h_grid_smooth,
        height=max(25.0, 0.08 * (bx1 - bx0)),
        distance=max(7, int(round(9 * scale_f))),
    )

    # 3. Group bubbles by (orientation, label) and snap to exact spanning grid axis peaks!
    resolved: List[DetectedGridLine] = []

    for orient, valid_sides, peaks, span_a, span_b in (
        ("V", ("top", "bottom"), v_peaks, float(by0), float(by1)),
        ("H", ("left", "right"), h_peaks, float(bx0), float(bx1)),
    ):
        orient_bubbles = [b for b in bubbles if b.side in valid_sides]
        if not orient_bubbles:
            continue

        by_label: Dict[str, List[GridBubble]] = {}
        for b in orient_bubbles:
            by_label.setdefault(b.label, []).append(b)

        # Estimate initial axis coordinate for each unique label:
        # Notice when one side has an elbow jog and the opposite side goes straight into the grid line,
        # the bubble/traced coord closest to an actual cyan grid peak is dead-on!
        label_items: List[Tuple[str, str, float, List[GridBubble]]] = []
        for lbl, b_list in by_label.items():
            cat = b_list[0].category
            cand_coords = [b.traced_axis_px for b in b_list] + [
                (b.cx if orient == "V" else b.cy) for b in b_list
            ]
            if len(peaks) > 0:
                # Score each candidate coordinate by distance to nearest actual cyan grid line peak
                best_c = min(cand_coords, key=lambda c: float(np.min(np.abs(peaks - c))))
            else:
                best_c = float(np.median([b.traced_axis_px for b in b_list]))
            label_items.append((lbl, cat, best_c, b_list))

        # Filter out isolated OCR hallucinations (e.g., 'O' in title text far from A..H sequence)
        if label_items and label_items[0][1] == "alphabetical" and len(label_items) >= 4:
            ords = sorted(ord(t[0]) for t in label_items if len(t[0]) == 1)
            valid_ords: set[int] = {ords[0]}
            for o in ords[1:]:
                if o - max(valid_ords) <= 2:
                    valid_ords.add(o)
            label_items = [t for t in label_items if ord(t[0]) in valid_ords]
        label_items.sort(key=lambda t: t[2])

        # Optimal 1-to-1 assignment to detected cyan grid line peaks within 120 px
        if len(peaks) >= len(label_items):
            cost = np.zeros((len(label_items), len(peaks)), dtype=np.float64)
            for i, (_, _, est_c, b_list) in enumerate(label_items):
                cands = [est_c] + [b.traced_axis_px for b in b_list] + [
                    (b.cx if orient == "V" else b.cy) for b in b_list
                ]
                for j, pk in enumerate(peaks):
                    cost[i, j] = min(abs(float(pk) - c) for c in cands)
            row_ind, col_ind = linear_sum_assignment(cost)
            assigned_coord: Dict[int, float] = {}
            for r_i, c_j in zip(row_ind, col_ind):
                if cost[r_i, c_j] <= 115.0 * scale_f:
                    assigned_coord[r_i] = float(peaks[c_j])
        else:
            assigned_coord = {}
            for i, (_, _, est_c, _) in enumerate(label_items):
                if len(peaks) > 0:
                    nearest_pk = float(peaks[int(np.argmin(np.abs(peaks - est_c)))])
                    if abs(nearest_pk - est_c) <= 65.0 * scale_f:
                        assigned_coord[i] = nearest_pk

        for i, (lbl, cat, est_c, b_list) in enumerate(label_items):
            final_px = assigned_coord.get(i, est_c)
            # Ensure resolved grid line actually spans through or borders the building footprint
            if orient == "V" and not (bldg_x1 - 75.0 * scale_f <= final_px <= bldg_x2 + 75.0 * scale_f):
                continue
            if orient == "H" and not (bldg_y1 - 75.0 * scale_f <= final_px <= bldg_y2 + 75.0 * scale_f):
                continue
            resolved.append(
                DetectedGridLine(
                    label=lbl,
                    category=cat,
                    orientation=orient,
                    coord_px=final_px,
                    span_start_px=span_a,
                    span_end_px=span_b,
                    bubbles=b_list,
                )
            )

    return resolved
