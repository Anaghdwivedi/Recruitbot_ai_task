"""Task 1 Engine: Architectural Wall Detection, Thickness Classification & Opening Bridging.

Implements all mandatory Task 1 requirements strictly from raster pixels:
  1. Decomposes fused structural wall masks into crisp horizontal & vertical primitives,
     splitting wherever perpendicular caliper thickness transitions between classes.
  2. Quantizes perpendicular caliper thickness (mm) into architectural standard classes
     (e.g., 125 mm -> Red, 150 mm -> Blue, 230/250 mm -> Green) using OCR dimension priors
     when available plus standard IS/metric masonry tolerances.
  3. Bridges collinear wall segments AND inline RCC columns across Door, Window,
     Ventilator, Gate, and Jali openings so reported total wall length ALWAYS includes
     door and window openings (e.g., 5,000 mm wall with 900 mm door = 5,000 mm).
"""

from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from scipy.ndimage import median_filter

from src.config import (
    STANDARD_WALL_THICKNESSES_MM,
    get_thickness_color_bgr,
    get_thickness_color_rgb,
    rgb_to_hex,
)
from src.cv.classical_features import StructuralPixelMaps
from src.ocr.rapid_ocr_engine import OCRTextItem


@dataclass
class WallPrimitive:
    """A solid masonry wall sub-segment or inline structural column node."""

    orientation: str         # 'H' or 'V'
    axis_px: float           # Centerline y (for 'H') or x (for 'V')
    start_px: float          # Min x (for 'H') or min y (for 'V')
    end_px: float            # Max x (for 'H') or max y (for 'V')
    raw_thickness_px: float
    raw_thickness_mm: float
    thickness_class_mm: int
    is_column_node: bool = False


@dataclass
class BridgedGap:
    """An opening or column-bounded gap bridged inside a continuous logical wall."""

    start_px: float
    end_px: float
    kind: str  # 'door', 'window', 'opening', 'column', 'junction'


@dataclass
class DetectedWall:
    """Final Task 1 Continuous Logical Wall Segment (including hosted openings)."""

    wall_id: str                        # Unique ID: WL-001, WL-002, ...
    orientation: str                    # 'H' or 'V'
    axis_px: float                      # Centerline coordinate in px
    start_px: float                     # Start coordinate along axis in px
    end_px: float                       # End coordinate along axis in px
    thickness_px: float                 # Measured perpendicular caliper thickness in px
    measured_thickness_mm: float        # Raw measured thickness in mm
    thickness_mm: int                   # Classified architectural thickness (e.g., 125, 150, 250)
    total_length_mm: float              # Total wall length INCLUDING doors & windows (mm)
    solid_length_mm: float              # Net masonry/column solid length (mm)
    openings_length_mm: float           # Sum of bridged door/window opening spans (mm)
    color_rgb: Tuple[int, int, int]
    color_bgr: Tuple[int, int, int]
    color_hex: str
    bbox_px: Tuple[int, int, int, int]  # (x1, y1, x2, y2) polygon envelope
    bridged_gaps: List[BridgedGap] = field(default_factory=list)
    hosted_opening_ids: List[str] = field(default_factory=list)

    @property
    def p1_px(self) -> Tuple[float, float]:
        return (self.start_px, self.axis_px) if self.orientation == "H" else (self.axis_px, self.start_px)

    @property
    def p2_px(self) -> Tuple[float, float]:
        return (self.end_px, self.axis_px) if self.orientation == "H" else (self.axis_px, self.end_px)

    @property
    def length_px(self) -> float:
        return max(0.0, self.end_px - self.start_px)


_OPENING_TAG_RE = re.compile(r"^(?:D\d+'?|W\d+|V\d+|KW\d*|SD\d*|SW\d*|MD|TD|RJ\d*|CG|DW\d*)$", re.IGNORECASE)


def _active_thickness_buckets(ocr_items: List[OCRTextItem]) -> List[int]:
    """Identify standard wall thickness classes active on the drawing (with safe defaults)."""
    counts: Dict[int, int] = {}
    for it in ocr_items:
        t = it.text.strip().replace(",", "")
        if t.isdigit():
            v = int(t)
            if v in STANDARD_WALL_THICKNESSES_MM:
                counts[v] = counts.get(v, 0) + 1

    # Always keep core thicknesses available, resolving close brick-vs-plaster pairs (115/125, 230/250)
    use_115 = counts.get(115, 0) > counts.get(125, 0) and counts.get(115, 0) >= 2
    use_230 = counts.get(230, 0) > counts.get(250, 0) and counts.get(230, 0) >= 2

    buckets = [
        75,
        115 if use_115 else 125,
        150,
        200,
        230 if use_230 else 250,
        300,
    ]
    return sorted(set(buckets))


def quantize_thickness_mm(raw_mm: float, buckets: List[int]) -> int:
    """Snap raw caliper millimetre measurement to the closest architectural thickness class."""
    return min(buckets, key=lambda b: abs(float(b) - raw_mm))


def _extract_directional_primitives(
    struct_maps: StructuralPixelMaps,
    mm_per_px: float,
    buckets: List[int],
    min_seg_mm: float = 190.0,
) -> Tuple[List[WallPrimitive], List[Tuple[float, float, float, float]]]:
    """Extract horizontal & vertical masonry primitives + column bounding boxes."""
    h, w = struct_maps.wall_mask.shape
    min_seg_px = max(14, int(round(min_seg_mm / mm_per_px)))
    min_split_run_px = max(18, int(round(240.0 / mm_per_px)))

    # Use true directional parallel-face wall masks so thick 250mm horizontal walls
    # never spawn bogus transverse vertical primitives across their own thickness!
    h_band = (struct_maps.h_wall_mask * 255).astype(np.uint8)
    v_band = (struct_maps.v_wall_mask * 255).astype(np.uint8)

    primitives: List[WallPrimitive] = []

    # 1. Process Horizontal Components (splitting if thickness class transitions mid-run)
    num_h, labels_h, stats_h, _ = cv2.connectedComponentsWithStats(h_band, connectivity=8)
    for cid in range(1, num_h):
        x0, y0, bw, bh, area = stats_h[cid]
        if bw < min_seg_px or area < min_seg_px * 4:
            continue
        comp = labels_h[y0 : y0 + bh, x0 : x0 + bw] == cid
        t_sub = struct_maps.thickness_px_map[y0 : y0 + bh, x0 : x0 + bw]

        col_thick = np.zeros(bw, dtype=np.float32)
        col_yc = np.zeros(bw, dtype=np.float32)
        valid_cols = np.zeros(bw, dtype=bool)
        for dx in range(bw):
            ys = np.flatnonzero(comp[:, dx])
            if len(ys) >= 3:
                valid_cols[dx] = True
                col_yc[dx] = y0 + 0.5 * float(ys[0] + ys[-1])
                t_vals = t_sub[ys, dx]
                t_pos = t_vals[t_vals > 0]
                span_h = float(ys[-1] - ys[0])
                col_thick[dx] = float(np.median(t_pos)) if len(t_pos) > 0 else span_h

        if valid_cols.sum() < min_seg_px // 2:
            continue
        # Fill invalid columns by nearest valid
        valid_idx = np.flatnonzero(valid_cols)
        all_idx = np.arange(bw)
        col_thick = np.interp(all_idx, valid_idx, col_thick[valid_idx]).astype(np.float32)
        col_yc = np.interp(all_idx, valid_idx, col_yc[valid_idx]).astype(np.float32)

        smooth_t = median_filter(col_thick, size=min(bw, 17))
        col_classes = np.array([quantize_thickness_mm(float(tp * mm_per_px), buckets) for tp in smooth_t])

        # Suppress short class flickers (< min_split_run_px) caused by crossing perpendicular walls
        runs: List[List[int]] = []
        cur_c = int(col_classes[0])
        cur_start = 0
        for i in range(1, bw):
            if int(col_classes[i]) != cur_c:
                runs.append([cur_c, cur_start, i])
                cur_c = int(col_classes[i])
                cur_start = i
        runs.append([cur_c, cur_start, bw])

        # Merge short flicker runs into adjacent longer runs
        changed = True
        while changed and len(runs) > 1:
            changed = False
            for idx_r, (rc, rs, re_) in enumerate(runs):
                if (re_ - rs) < min_split_run_px:
                    if idx_r > 0:
                        runs[idx_r - 1][2] = re_
                    else:
                        runs[idx_r + 1][1] = rs
                    runs.pop(idx_r)
                    changed = True
                    break

        # Merge adjacent runs that ended up with identical class
        merged_runs: List[List[int]] = []
        for rc, rs, re_ in runs:
            if merged_runs and merged_runs[-1][0] == rc:
                merged_runs[-1][2] = re_
            else:
                merged_runs.append([rc, rs, re_])

        for rc, rs, re_ in merged_runs:
            if (re_ - rs) < max(10, min_seg_px // 2):
                continue
            seg_t_px = float(np.median(smooth_t[rs:re_]))
            seg_yc = float(np.median(col_yc[rs:re_]))
            raw_mm = seg_t_px * mm_per_px
            t_cls = quantize_thickness_mm(raw_mm, buckets)
            primitives.append(
                WallPrimitive(
                    orientation="H",
                    axis_px=seg_yc,
                    start_px=float(x0 + rs),
                    end_px=float(x0 + re_),
                    raw_thickness_px=seg_t_px,
                    raw_thickness_mm=raw_mm,
                    thickness_class_mm=t_cls,
                    is_column_node=False,
                )
            )

    # 2. Process Vertical Components
    num_v, labels_v, stats_v, _ = cv2.connectedComponentsWithStats(v_band, connectivity=8)
    for cid in range(1, num_v):
        x0, y0, bw, bh, area = stats_v[cid]
        if bh < min_seg_px or area < min_seg_px * 4:
            continue
        comp = labels_v[y0 : y0 + bh, x0 : x0 + bw] == cid
        t_sub = struct_maps.thickness_px_map[y0 : y0 + bh, x0 : x0 + bw]

        row_thick = np.zeros(bh, dtype=np.float32)
        row_xc = np.zeros(bh, dtype=np.float32)
        valid_rows = np.zeros(bh, dtype=bool)
        for dy in range(bh):
            xs = np.flatnonzero(comp[dy, :])
            if len(xs) >= 3:
                valid_rows[dy] = True
                row_xc[dy] = x0 + 0.5 * float(xs[0] + xs[-1])
                t_vals = t_sub[dy, xs]
                t_pos = t_vals[t_vals > 0]
                span_w = float(xs[-1] - xs[0])
                row_thick[dy] = float(np.median(t_pos)) if len(t_pos) > 0 else span_w

        if valid_rows.sum() < min_seg_px // 2:
            continue
        valid_idx = np.flatnonzero(valid_rows)
        all_idx = np.arange(bh)
        row_thick = np.interp(all_idx, valid_idx, row_thick[valid_idx]).astype(np.float32)
        row_xc = np.interp(all_idx, valid_idx, row_xc[valid_idx]).astype(np.float32)

        smooth_t = median_filter(row_thick, size=min(bh, 17))
        row_classes = np.array([quantize_thickness_mm(float(tp * mm_per_px), buckets) for tp in smooth_t])

        runs = []
        cur_c = int(row_classes[0])
        cur_start = 0
        for i in range(1, bh):
            if int(row_classes[i]) != cur_c:
                runs.append([cur_c, cur_start, i])
                cur_c = int(row_classes[i])
                cur_start = i
        runs.append([cur_c, cur_start, bh])

        changed = True
        while changed and len(runs) > 1:
            changed = False
            for idx_r, (rc, rs, re_) in enumerate(runs):
                if (re_ - rs) < min_split_run_px:
                    if idx_r > 0:
                        runs[idx_r - 1][2] = re_
                    else:
                        runs[idx_r + 1][1] = rs
                    runs.pop(idx_r)
                    changed = True
                    break

        merged_runs = []
        for rc, rs, re_ in runs:
            if merged_runs and merged_runs[-1][0] == rc:
                merged_runs[-1][2] = re_
            else:
                merged_runs.append([rc, rs, re_])

        for rc, rs, re_ in merged_runs:
            if (re_ - rs) < max(10, min_seg_px // 2):
                continue
            seg_t_px = float(np.median(smooth_t[rs:re_]))
            seg_xc = float(np.median(row_xc[rs:re_]))
            raw_mm = seg_t_px * mm_per_px
            t_cls = quantize_thickness_mm(raw_mm, buckets)
            primitives.append(
                WallPrimitive(
                    orientation="V",
                    axis_px=seg_xc,
                    start_px=float(y0 + rs),
                    end_px=float(y0 + re_),
                    raw_thickness_px=seg_t_px,
                    raw_thickness_mm=raw_mm,
                    thickness_class_mm=t_cls,
                    is_column_node=False,
                )
            )

    # 3. Extract Column Boxes (used to bridge inline columns & door-next-to-column ends!)
    col_boxes: List[Tuple[float, float, float, float]] = []
    num_c, _, stats_c, _ = cv2.connectedComponentsWithStats(struct_maps.column_mask, connectivity=8)
    for cid in range(1, num_c):
        cx0, cy0, cw, ch, area = stats_c[cid]
        if area >= 25:
            col_boxes.append((float(cx0), float(cy0), float(cx0 + cw), float(cy0 + ch)))

    return primitives, col_boxes


def _check_gap_is_bridgeable(
    orient: str,
    axis_px: float,
    half_thick_px: float,
    gap_start: float,
    gap_end: float,
    struct_maps: StructuralPixelMaps,
    opening_tag_points: List[Tuple[float, float, str]],
    mm_per_px: float,
) -> Optional[str]:
    """Verify whether a collinear gap [gap_start, gap_end] is a column, door, window, or micro-junction."""
    gap_px = gap_end - gap_start
    gap_mm = gap_px * mm_per_px
    if gap_px <= 0:
        return "junction"
    if gap_mm <= 230.0:
        return "junction"
    if gap_mm > 3900.0:
        return None

    h, w = struct_maps.wall_mask.shape
    pad_t = max(4, int(round(half_thick_px + 4)))
    s0 = max(0, int(round(gap_start)))
    s1 = min(w if orient == "H" else h, int(round(gap_end)))
    if s1 <= s0:
        return "junction"

    if orient == "H":
        y0 = max(0, int(round(axis_px - pad_t)))
        y1 = min(h, int(round(axis_px + pad_t + 1)))
        col_cov = (struct_maps.column_mask[y0:y1, s0:s1].max(axis=0) > 0).astype(np.float32)
        win_cov = (struct_maps.window_stroke_mask[y0:y1, s0:s1].max(axis=0) > 0).astype(np.float32)
        wall_cov = (struct_maps.wall_mask[y0:y1, s0:s1].max(axis=0) > 0).astype(np.float32)
        # Check door strokes in wider perpendicular swing zone (+/- 1.05 * gap_px)
        sw_pad = min(int(round(max(gap_px * 1.05, 50.0))), 380)
        sy0, sy1 = max(0, int(round(axis_px - sw_pad))), min(h, int(round(axis_px + sw_pad)))
        door_zone = struct_maps.door_stroke_mask[sy0:sy1, s0:s1]
        door_cov = (door_zone.max(axis=0) > 0).astype(np.float32) if door_zone.size > 0 else np.zeros_like(col_cov)
        mid_x, mid_y = 0.5 * (gap_start + gap_end), axis_px
    else:
        x0 = max(0, int(round(axis_px - pad_t)))
        x1 = min(w, int(round(axis_px + pad_t + 1)))
        col_cov = (struct_maps.column_mask[s0:s1, x0:x1].max(axis=1) > 0).astype(np.float32)
        win_cov = (struct_maps.window_stroke_mask[s0:s1, x0:x1].max(axis=1) > 0).astype(np.float32)
        wall_cov = (struct_maps.wall_mask[s0:s1, x0:x1].max(axis=1) > 0).astype(np.float32)
        sw_pad = min(int(round(max(gap_px * 1.05, 50.0))), 380)
        sx0, sx1 = max(0, int(round(axis_px - sw_pad))), min(w, int(round(axis_px + sw_pad)))
        door_zone = struct_maps.door_stroke_mask[s0:s1, sx0:sx1]
        door_cov = (door_zone.max(axis=1) > 0).astype(np.float32) if door_zone.size > 0 else np.zeros_like(col_cov)
        mid_x, mid_y = axis_px, 0.5 * (gap_start + gap_end)

    # Pure inline column bridge
    if float(col_cov.mean()) >= 0.58 and gap_mm <= 850.0:
        return "column"

    # Combined coverage of {column + window + wall} for window-next-to-column or pure window
    non_col_mask = col_cov < 0.5
    rem_len = max(1, int(non_col_mask.sum()))
    win_rem_frac = float(win_cov[non_col_mask].mean()) if non_col_mask.any() else 0.0
    door_rem_frac = float(door_cov[non_col_mask].mean()) if non_col_mask.any() else 0.0

    # Check if an explicit OCR opening tag (D1..D5, W1..W5, V1, KW, MD, SW1, RJ1, CG, SD1, TD) sits near gap
    near_tag: Optional[str] = None
    search_r = max(65.0, gap_px * 0.95)
    for tx, ty, tlabel in opening_tag_points:
        if abs(tx - mid_x) <= search_r and abs(ty - mid_y) <= search_r:
            near_tag = tlabel.upper()
            break

    if win_rem_frac >= 0.48:
        return "window"
    if near_tag is not None and any(near_tag.startswith(p) for p in ("W", "V", "KW", "SW", "RJ")):
        if win_rem_frac >= 0.18 or gap_mm <= 3600.0:
            return "window"
    # Unlabeled gaps > 1580 mm without glazing or an explicit MD/D1/CG/SD/TD callout tag are open
    # corridors/archways (e.g., 2400 mm wide corridor crossings), NOT doors!
    if door_rem_frac >= 0.48 and 480.0 <= (rem_len * mm_per_px) <= 1580.0:
        return "door"
    if near_tag is not None and any(near_tag.startswith(p) for p in ("D", "MD", "SD", "TD", "CG")):
        if door_rem_frac >= 0.15 or 500.0 <= (rem_len * mm_per_px) <= 2750.0:
            return "door"

    # Total structural bridge coverage (column + window + door + wall) for compact standard spans
    any_bridge = np.clip(col_cov + win_cov + door_cov + wall_cov, 0.0, 1.0)
    if float(any_bridge.mean()) >= 0.72 and gap_mm <= 1580.0:
        return "window" if win_rem_frac >= door_rem_frac else "door"

    return None


def detect_walls_task1(
    struct_maps: StructuralPixelMaps,
    ocr_items: List[OCRTextItem],
    mm_per_px: float,
    min_wall_length_mm: float = 240.0,
) -> List[DetectedWall]:
    """Run complete Task 1 wall detection, thickness classification & opening bridging."""
    h, w = struct_maps.wall_mask.shape
    buckets = _active_thickness_buckets(ocr_items)
    primitives, col_boxes = _extract_directional_primitives(struct_maps, mm_per_px, buckets)

    opening_tag_points: List[Tuple[float, float, str]] = []
    for it in ocr_items:
        clean = it.text.strip().strip("()[]{}").replace(" ", "")
        if _OPENING_TAG_RE.match(clean):
            opening_tag_points.append((it.cx, it.cy, clean))

    merged_walls: List[DetectedWall] = []

    for orient in ("H", "V"):
        orient_prims = [p for p in primitives if p.orientation == orient]
        if not orient_prims:
            continue

        # Group collinear masonry primitives of the SAME thickness class into axis tracks
        # Sort longest first so dominant wall centerlines anchor each track
        orient_prims.sort(key=lambda p: (p.end_px - p.start_px), reverse=True)
        tracks: List[List[WallPrimitive]] = []

        for prim in orient_prims:
            placed = False
            tol_axis = max(6.0, 0.48 * prim.raw_thickness_px)
            for tr in tracks:
                ref = tr[0]
                if (
                    ref.thickness_class_mm == prim.thickness_class_mm
                    and abs(ref.axis_px - prim.axis_px) <= tol_axis
                ):
                    tr.append(prim)
                    placed = True
                    break
            if not placed:
                tracks.append([prim])

        # For each track, also attach inline RCC Columns lying along the same axis line
        # so [Column -- Door -- Wall -- Column] spans capture doors pinned against columns!
        for tr in tracks:
            ref = tr[0]
            # Weighted centerline of masonry primitives in this track
            w_lens = np.array([max(1.0, p.end_px - p.start_px) for p in tr])
            track_axis = float(np.sum(np.array([p.axis_px for p in tr]) * w_lens) / np.sum(w_lens))
            track_t_px = float(np.sum(np.array([p.raw_thickness_px for p in tr]) * w_lens) / np.sum(w_lens))
            half_t = 0.5 * track_t_px

            for cx0, cy0, cx1, cy1 in col_boxes:
                if orient == "H":
                    # Column vertically straddles or touches track_axis within half_t + 4px
                    if (cy0 - 4.0) <= track_axis <= (cy1 + 4.0):
                        tr.append(
                            WallPrimitive(
                                orientation="H",
                                axis_px=track_axis,
                                start_px=cx0,
                                end_px=cx1,
                                raw_thickness_px=track_t_px,
                                raw_thickness_mm=track_t_px * mm_per_px,
                                thickness_class_mm=ref.thickness_class_mm,
                                is_column_node=True,
                            )
                        )
                else:
                    if (cx0 - 4.0) <= track_axis <= (cx1 + 4.0):
                        tr.append(
                            WallPrimitive(
                                orientation="V",
                                axis_px=track_axis,
                                start_px=cy0,
                                end_px=cy1,
                                raw_thickness_px=track_t_px,
                                raw_thickness_mm=track_t_px * mm_per_px,
                                thickness_class_mm=ref.thickness_class_mm,
                                is_column_node=True,
                            )
                        )

            # Sort primitives along axis coordinate and merge overlapping / opening-bridged chains
            tr.sort(key=lambda p: (p.start_px, p.end_px))

            chains: List[Tuple[List[WallPrimitive], List[BridgedGap]]] = []
            cur_list = [tr[0]]
            cur_gaps: List[BridgedGap] = []
            cur_end = tr[0].end_px

            for nxt in tr[1:]:
                if nxt.start_px <= cur_end + 3.0:
                    # Overlapping or touching primitive (e.g. wall meeting inline column)
                    cur_list.append(nxt)
                    cur_end = max(cur_end, nxt.end_px)
                else:
                    gap_kind = _check_gap_is_bridgeable(
                        orient=orient,
                        axis_px=track_axis,
                        half_thick_px=half_t,
                        gap_start=cur_end,
                        gap_end=nxt.start_px,
                        struct_maps=struct_maps,
                        opening_tag_points=opening_tag_points,
                        mm_per_px=mm_per_px,
                    )
                    if gap_kind is not None:
                        cur_gaps.append(BridgedGap(start_px=cur_end, end_px=nxt.start_px, kind=gap_kind))
                        cur_list.append(nxt)
                        cur_end = max(cur_end, nxt.end_px)
                    else:
                        chains.append((cur_list, cur_gaps))
                        cur_list = [nxt]
                        cur_gaps = []
                        cur_end = nxt.end_px
            chains.append((cur_list, cur_gaps))

            # Emit valid logical walls (must contain at least one real masonry wall primitive!)
            for p_chain, g_chain in chains:
                masonry_nodes = [p for p in p_chain if not p.is_column_node]
                if not masonry_nodes:
                    continue

                # Trim leading/trailing standalone columns that were ONLY linked across empty/false gaps?
                # No: if a column was bridged via a verified door/window or touches the masonry wall,
                # check whether a trailing column without an opening merely extends into an orthogonal wall:
                # Keep exact outer bounds of the structural wall run!
                s_px = min(p.start_px for p in p_chain)
                e_px = max(p.end_px for p in p_chain)
                total_len_mm = (e_px - s_px) * mm_per_px
                m_weights = np.array([max(1.0, p.end_px - p.start_px) for p in masonry_nodes])
                t_px_refined = float(
                    np.sum(np.array([p.raw_thickness_px for p in masonry_nodes]) * m_weights) / np.sum(m_weights)
                )
                # Reject transverse corner stubs shorter than 1.35x their own wall thickness
                if total_len_mm < max(min_wall_length_mm, 1.35 * t_px_refined * mm_per_px):
                    continue

                axis_refined = float(
                    np.sum(np.array([p.axis_px for p in masonry_nodes]) * m_weights) / np.sum(m_weights)
                )
                raw_t_mm = t_px_refined * mm_per_px
                cls_t_mm = quantize_thickness_mm(raw_t_mm, buckets)

                open_px = sum(
                    (g.end_px - g.start_px) for g in g_chain if g.kind in ("door", "window", "opening")
                )
                open_mm = open_px * mm_per_px
                solid_mm = max(0.0, total_len_mm - open_mm)

                ht = 0.5 * t_px_refined
                if orient == "H":
                    bbox = (
                        max(0, int(round(s_px))),
                        max(0, int(round(axis_refined - ht))),
                        min(w - 1, int(round(e_px))),
                        min(h - 1, int(round(axis_refined + ht))),
                    )
                else:
                    bbox = (
                        max(0, int(round(axis_refined - ht))),
                        max(0, int(round(s_px))),
                        min(w - 1, int(round(axis_refined + ht))),
                        min(h - 1, int(round(e_px))),
                    )

                c_rgb = get_thickness_color_rgb(cls_t_mm)
                c_bgr = get_thickness_color_bgr(cls_t_mm)
                merged_walls.append(
                    DetectedWall(
                        wall_id="",  # Assigned after spatial sorting
                        orientation=orient,
                        axis_px=axis_refined,
                        start_px=s_px,
                        end_px=e_px,
                        thickness_px=t_px_refined,
                        measured_thickness_mm=round(raw_t_mm, 1),
                        thickness_mm=cls_t_mm,
                        total_length_mm=round(total_len_mm, 1),
                        solid_length_mm=round(solid_mm, 1),
                        openings_length_mm=round(open_mm, 1),
                        color_rgb=c_rgb,
                        color_bgr=c_bgr,
                        color_hex=rgb_to_hex(c_rgb),
                        bbox_px=bbox,
                        bridged_gaps=g_chain,
                    )
                )

    # Post-Pass: Extend wall endpoints across end-pinned Doors/Windows terminating at a
    # perpendicular wall face (e.g., toilet cubicle doors D5 between a partition end & T-wall!)
    perp_wall_lookup = {"H": [wl for wl in merged_walls if wl.orientation == "V"],
                        "V": [wl for wl in merged_walls if wl.orientation == "H"]}

    for wl in merged_walls:
        ht = 0.5 * wl.thickness_px
        perp_candidates = perp_wall_lookup[wl.orientation]

        # Check leading end (before start_px)
        best_lead: Optional[Tuple[float, str]] = None
        for pw in perp_candidates:
            # Perpendicular wall must span across wl.axis_px
            if not (pw.start_px - pw.thickness_px <= wl.axis_px <= pw.end_px + pw.thickness_px):
                continue
            pw_near_face = pw.axis_px + 0.5 * pw.thickness_px
            gap_len = wl.start_px - pw_near_face
            if 420.0 <= gap_len * mm_per_px <= 2500.0:
                kind = _check_gap_is_bridgeable(
                    wl.orientation, wl.axis_px, ht, pw_near_face, wl.start_px,
                    struct_maps, opening_tag_points, mm_per_px
                )
                if kind in ("door", "window"):
                    if best_lead is None or gap_len < (wl.start_px - best_lead[0]):
                        best_lead = (pw_near_face, kind)

        if best_lead is not None:
            new_s, kind = best_lead
            wl.bridged_gaps.insert(0, BridgedGap(start_px=new_s, end_px=wl.start_px, kind=kind))
            wl.start_px = new_s

        # Check trailing end (after end_px)
        best_trail: Optional[Tuple[float, str]] = None
        for pw in perp_candidates:
            if not (pw.start_px - pw.thickness_px <= wl.axis_px <= pw.end_px + pw.thickness_px):
                continue
            pw_near_face = pw.axis_px - 0.5 * pw.thickness_px
            gap_len = pw_near_face - wl.end_px
            if 420.0 <= gap_len * mm_per_px <= 2500.0:
                kind = _check_gap_is_bridgeable(
                    wl.orientation, wl.axis_px, ht, wl.end_px, pw_near_face,
                    struct_maps, opening_tag_points, mm_per_px
                )
                if kind in ("door", "window"):
                    if best_trail is None or gap_len < (best_trail[0] - wl.end_px):
                        best_trail = (pw_near_face, kind)

        if best_trail is not None:
            new_e, kind = best_trail
            wl.bridged_gaps.append(BridgedGap(start_px=wl.end_px, end_px=new_e, kind=kind))
            wl.end_px = new_e

        # Recompute lengths & bbox if extended
        total_mm = (wl.end_px - wl.start_px) * mm_per_px
        open_mm = sum((g.end_px - g.start_px) for g in wl.bridged_gaps if g.kind in ("door", "window", "opening")) * mm_per_px
        wl.total_length_mm = round(total_mm, 1)
        wl.openings_length_mm = round(open_mm, 1)
        wl.solid_length_mm = round(max(0.0, total_mm - open_mm), 1)
        if wl.orientation == "H":
            wl.bbox_px = (
                max(0, int(round(wl.start_px))),
                max(0, int(round(wl.axis_px - ht))),
                min(w - 1, int(round(wl.end_px))),
                min(h - 1, int(round(wl.axis_px + ht))),
            )
        else:
            wl.bbox_px = (
                max(0, int(round(wl.axis_px - ht))),
                max(0, int(round(wl.start_px))),
                min(w - 1, int(round(wl.axis_px + ht))),
                min(h - 1, int(round(wl.end_px))),
            )

    # Suppress thinner parallel sill/chajja shadow strips hugging a thicker structural wall
    # (e.g., outer window sill projection line running alongside a 250mm exterior wall)
    filtered_walls: List[DetectedWall] = []
    for i, cand in enumerate(merged_walls):
        shadowed = False
        for j, other in enumerate(merged_walls):
            if i == j or cand.orientation != other.orientation:
                continue
            if other.thickness_mm <= cand.thickness_mm:
                continue
            # Check close parallel adjacency (within combined half-thicknesses + 8 px)
            perp_dist = abs(cand.axis_px - other.axis_px)
            touch_limit = 0.5 * (cand.thickness_px + other.thickness_px) + 10.0
            if perp_dist <= touch_limit:
                ov = min(cand.end_px, other.end_px) - max(cand.start_px, other.start_px)
                if ov >= 0.60 * cand.length_px:
                    shadowed = True
                    break
        if not shadowed:
            filtered_walls.append(cand)
    merged_walls = filtered_walls

    # Sort deterministically: Horizontal top-to-bottom (left-to-right), then Vertical left-to-right (top-to-bottom)
    merged_walls.sort(
        key=lambda wl: (
            0 if wl.orientation == "H" else 1,
            round(wl.axis_px / 15.0),
            wl.start_px,
        )
    )
    for idx, wl in enumerate(merged_walls, start=1):
        wl.wall_id = f"WL-{idx:03d}"

    return merged_walls
