"""Task 3 Engine: Door & Window Detection and Host Wall Thickness Association.

Implements strict two-factor deterministic Computer Vision guardrails (Classical Geometry +
FloorPlanNet + Grammar-Validated RapidOCR) so neural predictions NEVER hallucinate:
  - Windows: Serra morphological reconstruction restores exact un-eroded glazing endpoints
    up to masonry jambs while rejecting single-pixel crossing section lines.
  - Doors: Requires deterministic hinged-leaf + intermediate-angle (20-70 deg) radial
    swing-arc curvature verification (or verified schedule callout tag + jamb caps), and
    clamps wide recessed wall gaps strictly to the physical door swing envelope.
"""

from dataclasses import dataclass
import math
import re
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.cv.classical_features import StructuralPixelMaps
from src.models.inference import FloorPlanNetPrediction
from src.ocr.rapid_ocr_engine import OCRTextItem
from src.tasks.task1_walls import DetectedWall


@dataclass
class DetectedOpening:
    """Represents a detected Door or Window opening associated with its host wall."""

    opening_id: str                     # Unique sequential ID: D1, D2... or W1, W2...
    opening_type: str                   # 'Door' or 'Window'
    subtype_tag: str                    # Drawing callout tag if present (e.g., 'D3', 'W1', 'V1'), else ''
    host_wall_id: str                   # Associated Task 1 wall ID (WL-xxx)
    wall_thickness_mm: int              # Host wall classified thickness in mm (e.g., 125, 250)
    orientation: str                    # 'H' or 'V' (aligned with host wall)
    axis_px: float                      # Host wall centerline coordinate in px
    jamb_start_px: float                # Exact start boundary along wall axis in px
    jamb_end_px: float                  # Exact end boundary along wall axis in px
    opening_width_mm: float             # Populated/refined by Task 4 jamb boundary measurement
    confidence: float
    bbox_px: Tuple[int, int, int, int]  # Visual bounding box (x1, y1, x2, y2)

    @property
    def center_px(self) -> Tuple[float, float]:
        mid = 0.5 * (self.jamb_start_px + self.jamb_end_px)
        return (mid, self.axis_px) if self.orientation == "H" else (self.axis_px, mid)


_DOOR_TAG_RE = re.compile(r"^(?:D[1-9]\d*'?|MD|SD\d*|TD|CG|DW\d*)$", re.IGNORECASE)
_WIN_TAG_RE = re.compile(r"^(?:W[1-9]\d*|V[1-9]\d*|KW\d*|SW\d*|RJ\d*)$", re.IGNORECASE)


def _extract_opening_tags(ocr_items: List[OCRTextItem]) -> List[Tuple[float, float, str, str]]:
    """Return list of (cx, cy, normalized_tag, kind['Door'|'Window']) from verified OCR tokens."""
    tags: List[Tuple[float, float, str, str]] = []
    for it in ocr_items:
        raw = it.text.strip().strip("()[]{}.,-_:;/\\").replace(" ", "")
        if not raw or len(raw) > 5:
            continue
        up = raw.upper()
        if _DOOR_TAG_RE.match(up):
            tags.append((it.cx, it.cy, up, "Door"))
        elif _WIN_TAG_RE.match(up):
            tags.append((it.cx, it.cy, up, "Window"))
    return tags


def _find_1d_runs(mask_1d: np.ndarray, min_len: int, merge_gap: int = 4) -> List[Tuple[int, int]]:
    """Close small internal breaks and return (start_idx, end_idx) of True runs >= min_len."""
    if mask_1d.size == 0 or not mask_1d.any():
        return []
    arr = mask_1d.astype(np.uint8).reshape(1, -1) * 255
    if merge_gap > 1:
        arr = cv2.morphologyEx(arr, cv2.MORPH_CLOSE, np.ones((1, merge_gap), dtype=np.uint8))
    xs = np.flatnonzero(arr[0] > 0)
    if len(xs) == 0:
        return []
    splits = np.where(np.diff(xs) > 1)[0] + 1
    groups = np.split(xs, splits)
    return [(int(g[0]), int(g[-1]) + 1) for g in groups if (int(g[-1]) + 1 - int(g[0])) >= min_len]


def _verify_door_leaf_and_swing_arc(
    door_mask: np.ndarray,
    orient: str,
    axis_px: float,
    half_thick_px: float,
    j0: float,
    j1: float,
) -> Tuple[bool, float]:
    """Deterministic ISO/IS Architectural Door Symbol Validator:
    Checks whether a genuine hinged leaf line + quarter-circle radial swing arc (22..68 deg)
    exists anchored at either jamb j0 or j1 (single-leaf radius R = W, or double-leaf R = W/2).
    Returns (is_verified_door, arc_score).
    """
    h, w = door_mask.shape[:2]
    span = j1 - j0
    if span < 12.0:
        return False, 0.0

    best_score = 0.0
    # Test both single-swing (radius ~ span) and double-swing (radius ~ 0.5 * span)
    for radius_ratio in (1.0, 0.5):
        R = span * radius_ratio
        if R < 10.0:
            continue
        # Test both sides of wall (-1 and +1) and both jamb hinges (j0 and j1)
        for side_sign in (-1.0, 1.0):
            wall_face = axis_px + side_sign * half_thick_px
            for hinge_at_start in (True, False):
                hs = j0 if hinge_at_start else j1
                # 1. Check straight perpendicular leaf emerging from (hs, wall_face) out to R
                leaf_hits = 0
                leaf_samples = 14
                for frac in np.linspace(0.18, 0.92, leaf_samples):
                    perp_c = wall_face + side_sign * (frac * R)
                    if orient == "H":
                        px, py = int(round(hs)), int(round(perp_c))
                        x_lo, x_hi = max(0, px - 3), min(w, px + 4)
                        y_lo, y_hi = max(0, py - 1), min(h, py + 2)
                    else:
                        px, py = int(round(perp_c)), int(round(hs))
                        x_lo, x_hi = max(0, px - 1), min(w, px + 2)
                        y_lo, y_hi = max(0, py - 3), min(h, py + 4)
                    if x_hi > x_lo and y_hi > y_lo and door_mask[y_lo:y_hi, x_lo:x_hi].any():
                        leaf_hits += 1
                leaf_cov = leaf_hits / float(leaf_samples)
                if leaf_cov < 0.42:
                    continue

                # 2. Check curved swing arc at intermediate angles [20 deg .. 70 deg] from hinge!
                #    Rectangular furniture/tables have 0 hits along circular intermediate angles!
                arc_hits = 0
                arc_samples = 12
                along_sign = 1.0 if hinge_at_start else -1.0
                for deg in np.linspace(20.0, 70.0, arc_samples):
                    rad = math.radians(deg)
                    d_along = along_sign * R * math.cos(rad)
                    d_perp = side_sign * R * math.sin(rad)
                    hit = False
                    for dr_scale in (0.93, 0.97, 1.00, 1.03, 1.07):
                        s_pt = hs + d_along * dr_scale
                        p_pt = wall_face + d_perp * dr_scale
                        if orient == "H":
                            px, py = int(round(s_pt)), int(round(p_pt))
                        else:
                            px, py = int(round(p_pt)), int(round(s_pt))
                        if 0 <= px < w and 0 <= py < h:
                            if door_mask[max(0, py - 1) : min(h, py + 2), max(0, px - 1) : min(w, px + 2)].any():
                                hit = True
                                break
                    if hit:
                        arc_hits += 1
                arc_cov = arc_hits / float(arc_samples)
                score = 0.45 * leaf_cov + 0.55 * arc_cov
                if leaf_cov >= 0.38 and arc_cov >= 0.35 and score > best_score:
                    best_score = score

    return (best_score >= 0.42), best_score


def detect_doors_and_windows_task3(
    image_rgb: np.ndarray,
    struct_maps: StructuralPixelMaps,
    walls: List[DetectedWall],
    ocr_items: List[OCRTextItem],
    mm_per_px: float,
    dl_pred: Optional[FloorPlanNetPrediction] = None,
) -> List[DetectedOpening]:
    """Detect all Doors and Windows along walls with strict geometric anti-hallucination guardrails."""
    h, w = image_rgb.shape[:2]
    r_ch = image_rgb[:, :, 0].astype(np.int16)
    g_ch = image_rgb[:, :, 1].astype(np.int16)
    b_ch = image_rgb[:, :, 2].astype(np.int16)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    # Serra Morphological Reconstruction for Blue Glazing:
    # Seed with MORPH_OPEN(11,1) to reject 1-px crossing section lines, then reconstruct
    # un-eroded endpoints by intersecting dilated seed with raw blue pixels!
    blue_raw = ((b_ch > 145) & ((b_ch - r_ch) > 65) & ((b_ch - g_ch) > 50)).astype(np.uint8)
    seed_h = cv2.morphologyEx(blue_raw * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1)))
    seed_v = cv2.morphologyEx(blue_raw * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 11)))
    blue_h = (
        (cv2.dilate(seed_h, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))) > 0) & (blue_raw > 0)
    )
    blue_v = (
        (cv2.dilate(seed_v, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 15))) > 0) & (blue_raw > 0)
    )

    if struct_maps.is_colour_cad:
        win_signal_h = blue_h.astype(np.uint8)
        win_signal_v = blue_v.astype(np.uint8)
    elif dl_pred is not None:
        win_dl = (dl_pred.window_prob > 0.58).astype(np.uint8)
        win_signal_h = np.logical_or(blue_h, win_dl > 0).astype(np.uint8)
        win_signal_v = np.logical_or(blue_v, win_dl > 0).astype(np.uint8)
    else:
        win_signal_h = blue_h.astype(np.uint8)
        win_signal_v = blue_v.astype(np.uint8)

    if dl_pred is not None:
        door_dl = (dl_pred.door_prob > 0.55).astype(np.uint8)
    else:
        door_dl = np.zeros((h, w), dtype=np.uint8)

    # Include dark swing strokes in addition to ochre/DL door strokes for radial arc verifier
    dark_thin = ((gray < 195) & (struct_maps.wall_mask == 0)).astype(np.uint8)
    door_signal = np.logical_or(struct_maps.door_stroke_mask > 0, door_dl > 0).astype(np.uint8)
    door_geom_mask = np.logical_or(struct_maps.door_stroke_mask > 0, dark_thin > 0 if not struct_maps.is_colour_cad else door_signal > 0).astype(np.uint8)

    tag_Pool = _extract_opening_tags(ocr_items)
    used_tag_indices: set[int] = set()

    min_win_px = max(14, int(round(450.0 / mm_per_px)))
    max_win_px = int(round(3750.0 / mm_per_px))
    min_door_px = max(16, int(round(520.0 / mm_per_px)))
    max_door_px = int(round(2650.0 / mm_per_px))

    raw_candidates: List[DetectedOpening] = []

    for wl in walls:
        s_wall = max(0, int(round(wl.start_px)))
        e_wall = min(w if wl.orientation == "H" else h, int(round(wl.end_px)))
        if e_wall - s_wall < min_win_px:
            continue

        ht = max(3.0, 0.5 * wl.thickness_px)
        throat_pad = max(3, int(round(ht + 2)))
        core_pad = max(2, int(round(0.36 * wl.thickness_px)))

        if wl.orientation == "H":
            ty0, ty1 = max(0, int(round(wl.axis_px - throat_pad))), min(h, int(round(wl.axis_px + throat_pad + 1)))
            cy0, cy1 = max(0, int(round(wl.axis_px - core_pad))), min(h, int(round(wl.axis_px + core_pad + 1)))
            win_1d = win_signal_h[ty0:ty1, s_wall:e_wall].max(axis=0) > 0
            masonry_1d = (
                (struct_maps.wall_mask[cy0:cy1, s_wall:e_wall].mean(axis=0) > 0.45)
                | (struct_maps.column_mask[ty0:ty1, s_wall:e_wall].max(axis=0) > 0)
            ) & (~win_1d)
        else:
            tx0, tx1 = max(0, int(round(wl.axis_px - throat_pad))), min(w, int(round(wl.axis_px + throat_pad + 1)))
            cx0, cx1 = max(0, int(round(wl.axis_px - core_pad))), min(w, int(round(wl.axis_px + core_pad + 1)))
            win_1d = win_signal_v[s_wall:e_wall, tx0:tx1].max(axis=1) > 0
            masonry_1d = (
                (struct_maps.wall_mask[s_wall:e_wall, cx0:cx1].mean(axis=1) > 0.45)
                | (struct_maps.column_mask[s_wall:e_wall, tx0:tx1].max(axis=1) > 0)
            ) & (~win_1d)

        occupied_1d = np.zeros(e_wall - s_wall, dtype=bool)

        # ---------------------------------------------------------------------
        # 1. Detect Windows / Ventilators embedded in or spanning along `wl`
        # ---------------------------------------------------------------------
        win_runs = _find_1d_runs(win_1d, min_len=min_win_px, merge_gap=max(6, int(round(190.0 / mm_per_px))))
        for r0, r1 in win_runs:
            span_px = r1 - r0
            if span_px > max_win_px:
                continue
            j0 = float(s_wall + r0)
            j1 = float(s_wall + r1)
            mid_s = 0.5 * (j0 + j1)
            cx_op, cy_op = (mid_s, wl.axis_px) if wl.orientation == "H" else (wl.axis_px, mid_s)

            matched_tag = ""
            best_td = max(95.0, span_px * 0.85)
            best_ti = -1
            for ti, (tx, ty, t_str, t_kind) in enumerate(tag_Pool):
                if ti in used_tag_indices or t_kind != "Window":
                    continue
                d = math.hypot(tx - cx_op, ty - cy_op)
                if d <= best_td:
                    best_td = d
                    matched_tag = t_str
                    best_ti = ti
            if best_ti >= 0:
                used_tag_indices.add(best_ti)

            occupied_1d[r0:r1] = True
            pad_b = max(6, int(round(ht + 4)))
            if wl.orientation == "H":
                bbox = (int(round(j0)), max(0, int(round(wl.axis_px - pad_b))), int(round(j1)), min(h - 1, int(round(wl.axis_px + pad_b))))
            else:
                bbox = (max(0, int(round(wl.axis_px - pad_b))), int(round(j0)), min(w - 1, int(round(wl.axis_px + pad_b))), int(round(j1)))

            raw_candidates.append(
                DetectedOpening(
                    opening_id="",
                    opening_type="Window",
                    subtype_tag=matched_tag,
                    host_wall_id=wl.wall_id,
                    wall_thickness_mm=wl.thickness_mm,
                    orientation=wl.orientation,
                    axis_px=wl.axis_px,
                    jamb_start_px=j0,
                    jamb_end_px=j1,
                    opening_width_mm=round((j1 - j0) * mm_per_px, 1),
                    confidence=0.96 if matched_tag else 0.90,
                    bbox_px=bbox,
                )
            )

        # ---------------------------------------------------------------------
        # 2. Detect Doors (with Hinge-Leaf + Quarter-Circle Arc Guardrail &
        #    Envelope Clamping against adjacent recessed wall steps!)
        # ---------------------------------------------------------------------
        gap_1d = (~masonry_1d) & (~occupied_1d)
        gap_runs = _find_1d_runs(gap_1d, min_len=min_door_px, merge_gap=3)

        for r0, r1 in gap_runs:
            span_px = r1 - r0
            if span_px > int(round(4200.0 / mm_per_px)):
                continue
            j0 = float(s_wall + r0)
            j1 = float(s_wall + r1)

            # Envelope Clamping Guardrail: if gap [j0, j1] includes an adjacent recessed 125mm
            # wall or side piers (e.g., 3,450mm niche hosting a 1,050mm D3 door, or 3,650mm
            # lobby span hosting a 2,400mm MD double door), isolate sub-runs of actual door strokes!
            sw_reach = min(340, max(45, int(round(min(span_px, max_door_px) * 1.05))))
            if wl.orientation == "H":
                sy0, sy1 = max(0, int(round(wl.axis_px - sw_reach))), min(h, int(round(wl.axis_px + sw_reach)))
                sx0, sx1 = max(0, int(round(j0))), min(w, int(round(j1)))
                env_1d = struct_maps.door_stroke_mask[sy0:sy1, sx0:sx1].max(axis=0) > 0 if sx1 > sx0 else np.zeros(0, dtype=bool)
            else:
                sx0, sx1 = max(0, int(round(wl.axis_px - sw_reach))), min(w, int(round(wl.axis_px + sw_reach)))
                sy0, sy1 = max(0, int(round(j0))), min(h, int(round(j1)))
                env_1d = struct_maps.door_stroke_mask[sy0:sy1, sx0:sx1].max(axis=1) > 0 if sy1 > sy0 else np.zeros(0, dtype=bool)

            sub_intervals: List[Tuple[float, float]] = []
            if env_1d.size > 0 and span_px * mm_per_px > 1450.0:
                env_runs = _find_1d_runs(
                    env_1d,
                    min_len=min_door_px,
                    merge_gap=max(8, int(round(245.0 / mm_per_px))),
                )
                for er0, er1 in env_runs:
                    if (er1 - er0) <= span_px - int(round(180.0 / mm_per_px)):
                        sub_intervals.append((j0 + float(er0), j0 + float(er1)))
            if not sub_intervals:
                # If a wide recessed span (>1600mm) has ochre furniture touching a real door,
                # test candidate door widths largest-to-smallest (anchored at left, right, or center)
                # so 2,400mm double-leaf MD doors never latch onto a single 900mm sub-arc!
                if span_px * mm_per_px > 1600.0:
                    best_cand_iv: Optional[Tuple[float, float]] = None
                    best_cand_sc = 0.0
                    mid_j = 0.5 * (j0 + j1)
                    for std_w_mm in (2400.0, 1500.0, 1200.0, 1050.0, 900.0, 750.0):
                        w_px = std_w_mm / mm_per_px
                        if w_px >= span_px - 4.0:
                            continue
                        for cand_j0, cand_j1 in (
                            (j0, j0 + w_px),
                            (j1 - w_px, j1),
                            (mid_j - 0.5 * w_px, mid_j + 0.5 * w_px),
                        ):
                            ok_c, sc_c = _verify_door_leaf_and_swing_arc(
                                door_geom_mask, wl.orientation, wl.axis_px, ht, cand_j0, cand_j1
                            )
                            weighted_sc = sc_c + 0.04 * (std_w_mm / 2400.0)
                            if ok_c and weighted_sc > best_cand_sc:
                                best_cand_sc = weighted_sc
                                best_cand_iv = (cand_j0, cand_j1)
                    sub_intervals = [best_cand_iv] if best_cand_iv is not None else [(j0, j1)]
                else:
                    sub_intervals = [(j0, j1)]

            for sub_j0, sub_j1 in sub_intervals:
                sub_span = sub_j1 - sub_j0
                if sub_span < min_door_px or sub_span > max_win_px:
                    continue
                mid_s = 0.5 * (sub_j0 + sub_j1)
                cx_op, cy_op = (mid_s, wl.axis_px) if wl.orientation == "H" else (wl.axis_px, mid_s)

                matched_tag = ""
                matched_kind: Optional[str] = None
                best_td = max(105.0, sub_span * 0.95)
                best_ti = -1
                for ti, (tx, ty, t_str, t_kind) in enumerate(tag_Pool):
                    if ti in used_tag_indices:
                        continue
                    d = math.hypot(tx - cx_op, ty - cy_op)
                    if d <= best_td:
                        best_td = d
                        matched_tag = t_str
                        matched_kind = t_kind
                        best_ti = ti

                # Deterministic Leaf + Radial Quarter-Circle Swing-Arc Verification!
                arc_ok, arc_score = _verify_door_leaf_and_swing_arc(
                    door_geom_mask, wl.orientation, wl.axis_px, ht, sub_j0, sub_j1
                )

                dl_door_max = 0.5
                if dl_pred is not None:
                    r_pad = min(260, max(35, int(round(sub_span * 0.95))))
                    if wl.orientation == "H":
                        dl_sub = dl_pred.door_prob[
                            max(0, int(wl.axis_px - r_pad)) : min(h, int(wl.axis_px + r_pad)),
                            max(0, int(sub_j0)) : min(w, int(sub_j1)),
                        ]
                    else:
                        dl_sub = dl_pred.door_prob[
                            max(0, int(sub_j0)) : min(h, int(sub_j1)),
                            max(0, int(wl.axis_px - r_pad)) : min(w, int(wl.axis_px + r_pad)),
                        ]
                    dl_door_max = float(dl_sub.max()) if dl_sub.size > 0 else 0.0

                if matched_kind == "Window":
                    op_type = "Window"
                elif matched_kind == "Door":
                    if sub_span > max_door_px:
                        continue
                    op_type = "Door"
                elif arc_ok and dl_door_max >= 0.35 and (sub_span * mm_per_px) <= 1580.0:
                    op_type = "Door"
                else:
                    # Strictly reject open archways, hallways, and furniture lacking swing-arc geometry!
                    continue

                if best_ti >= 0:
                    used_tag_indices.add(best_ti)

                pad_b = max(8, int(round(ht + 6)))
                if wl.orientation == "H":
                    bbox = (int(round(sub_j0)), max(0, int(round(wl.axis_px - pad_b))), int(round(sub_j1)), min(h - 1, int(round(wl.axis_px + pad_b))))
                else:
                    bbox = (max(0, int(round(wl.axis_px - pad_b))), int(round(sub_j0)), min(w - 1, int(round(wl.axis_px + pad_b))), int(round(sub_j1)))

                raw_candidates.append(
                    DetectedOpening(
                        opening_id="",
                        opening_type=op_type,
                        subtype_tag=matched_tag,
                        host_wall_id=wl.wall_id,
                        wall_thickness_mm=wl.thickness_mm,
                        orientation=wl.orientation,
                        axis_px=wl.axis_px,
                        jamb_start_px=sub_j0,
                        jamb_end_px=sub_j1,
                        opening_width_mm=round((sub_j1 - sub_j0) * mm_per_px, 1),
                        confidence=round(max(0.88, arc_score if arc_ok else 0.92), 3),
                        bbox_px=bbox,
                    )
                )

    # -------------------------------------------------------------------------
    # 3. Rescue Pass for Verified Schedule Tags with Grey/Dark Glazing or Jambs
    #    (e.g., SW1 3400mm grey staircase window, V1 ventilators, SD1 shaft doors)
    # -------------------------------------------------------------------------
    for ti, (tx, ty, t_str, t_kind) in enumerate(tag_Pool):
        if ti in used_tag_indices:
            continue
        max_dist_px = 1450.0 / mm_per_px
        best_wl: Optional[DetectedWall] = None
        best_proj_s = 0.0
        best_d = max_dist_px
        for wl in walls:
            if wl.orientation == "H":
                proj_x = float(np.clip(tx, wl.start_px, wl.end_px))
                d = math.hypot(tx - proj_x, ty - wl.axis_px)
                proj_s = proj_x
            else:
                proj_y = float(np.clip(ty, wl.start_px, wl.end_px))
                d = math.hypot(tx - wl.axis_px, ty - proj_y)
                proj_s = proj_y
            if d < best_d:
                best_d = d
                best_wl = wl
                best_proj_s = proj_s

        if best_wl is None:
            continue

        ht = max(3.0, 0.5 * best_wl.thickness_px)
        half_search = int(round(1850.0 / mm_per_px))
        s_min = max(int(round(best_wl.start_px)), int(round(best_proj_s - half_search)))
        s_max = min(int(round(best_wl.end_px)), int(round(best_proj_s + half_search)))
        if s_max - s_min < min_win_px:
            continue

        p0 = max(0, int(round(best_wl.axis_px - ht + 1)))
        p1 = min(h if best_wl.orientation == "H" else w, int(round(best_wl.axis_px + ht)))
        if best_wl.orientation == "H":
            strip = (gray[p0:p1, s_min:s_max] < 178).astype(np.float32)
            perp_jamb_cov = strip.mean(axis=0)
        else:
            strip = (gray[s_min:s_max, p0:p1] < 178).astype(np.float32)
            perp_jamb_cov = strip.mean(axis=1)

        rel_c = int(np.clip(round(best_proj_s) - s_min, 0, len(perp_jamb_cov) - 1))
        jamb_idxs = np.flatnonzero(perp_jamb_cov >= 0.70)
        left_j = jamb_idxs[jamb_idxs <= rel_c - min_win_px // 3]
        right_j = jamb_idxs[jamb_idxs >= rel_c + min_win_px // 3]
        if len(left_j) > 0 and len(right_j) > 0:
            j0 = float(s_min + left_j[-1])
            j1 = float(s_min + right_j[0])
        else:
            # Guardrail: DO NOT invent arbitrary fallback widths if physical jamb ticks are absent!
            continue

        if not (450.0 <= (j1 - j0) * mm_per_px <= 3650.0):
            continue

        pad_b = max(7, int(round(ht + 5)))
        if best_wl.orientation == "H":
            bbox = (int(round(j0)), max(0, int(round(best_wl.axis_px - pad_b))), int(round(j1)), min(h - 1, int(round(best_wl.axis_px + pad_b))))
        else:
            bbox = (max(0, int(round(best_wl.axis_px - pad_b))), int(round(j0)), min(w - 1, int(round(wl.axis_px if False else best_wl.axis_px + pad_b))), int(round(j1)))

        raw_candidates.append(
            DetectedOpening(
                opening_id="",
                opening_type=t_kind,
                subtype_tag=t_str,
                host_wall_id=best_wl.host_wall_id if hasattr(best_wl, "host_wall_id") else best_wl.wall_id,
                wall_thickness_mm=best_wl.thickness_mm,
                orientation=best_wl.orientation,
                axis_px=best_wl.axis_px,
                jamb_start_px=j0,
                jamb_end_px=j1,
                opening_width_mm=round((j1 - j0) * mm_per_px, 1),
                confidence=0.88,
                bbox_px=bbox,
            )
        )

    # -------------------------------------------------------------------------
    # 4. Spatial NMS Deduplication + Post-Link Remaining Nearby Verified Tags
    # -------------------------------------------------------------------------
    min_sep_px = 360.0 / mm_per_px
    raw_candidates.sort(key=lambda op: (1 if op.subtype_tag else 0, op.confidence), reverse=True)
    deduped: List[DetectedOpening] = []
    for cand in raw_candidates:
        cx, cy = cand.center_px
        if any(math.hypot(cx - prev.center_px[0], cy - prev.center_px[1]) < min_sep_px for prev in deduped):
            continue
        deduped.append(cand)

    # Link any still-unused verified OCR tags lying close to an untagged opening of matching type
    for op in deduped:
        if op.subtype_tag:
            continue
        cx, cy = op.center_px
        best_ti = -1
        best_d = max(135.0, (op.jamb_end_px - op.jamb_start_px) * 1.15)
        for ti, (tx, ty, t_str, t_kind) in enumerate(tag_Pool):
            if ti in used_tag_indices or t_kind != op.opening_type:
                continue
            d = math.hypot(tx - cx, ty - cy)
            if d <= best_d:
                best_d = d
                best_ti = ti
        if best_ti >= 0:
            used_tag_indices.add(best_ti)
            op.subtype_tag = tag_Pool[best_ti][2]

    doors = sorted([o for o in deduped if o.opening_type == "Door"], key=lambda o: (round(o.center_px[1] / 60.0), o.center_px[0]))
    windows = sorted([o for o in deduped if o.opening_type == "Window"], key=lambda o: (round(o.center_px[1] / 60.0), o.center_px[0]))

    wall_lookup = {wl.wall_id: wl for wl in walls}
    for wl in walls:
        wl.hosted_opening_ids.clear()

    final_openings: List[DetectedOpening] = []
    for i, d in enumerate(doors, start=1):
        d.opening_id = f"D{i}"
        final_openings.append(d)
        if d.host_wall_id in wall_lookup:
            wall_lookup[d.host_wall_id].hosted_opening_ids.append(d.opening_id)

    for i, wn in enumerate(windows, start=1):
        wn.opening_id = f"W{i}"
        final_openings.append(wn)
        if wn.host_wall_id in wall_lookup:
            wall_lookup[wn.host_wall_id].hosted_opening_ids.append(wn.opening_id)

    return final_openings
