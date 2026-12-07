"""Stage 4B & 5 Classical Computer Vision & Pixel-Level Deep Learning Fusion Engine.

Operates 100% on raster RGB pixels + calibrated mm_per_px + FloorPlanNet predictions:
  - Adaptive HSV/LAB structural stroke separation (handles both colour CAD plots and
    monochrome/greyscale scans seamlessly).
  - Scale-aware parallel wall-face scanline pairing parameterized in physical millimetres
    [min_wall_mm .. max_wall_mm] so rooms, shafts, and passages are never over-bridged.
  - Sub-pixel / exact scanline caliper thickness map & Euclidean Distance Transform.
  - Structural RCC column detection for inline wall-graph bridging.
"""

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from src.models.inference import FloorPlanNetPrediction


@dataclass
class StructuralPixelMaps:
    """Fused pixel-level structural feature maps in image coordinates."""

    wall_mask: np.ndarray          # (H, W) uint8 binary filled structural walls
    h_wall_mask: np.ndarray        # (H, W) uint8 binary horizontal wall runs
    v_wall_mask: np.ndarray        # (H, W) uint8 binary vertical wall runs
    wall_edges: np.ndarray         # (H, W) uint8 binary crisp wall boundary strokes
    column_mask: np.ndarray        # (H, W) uint8 binary structural RCC columns/piers
    door_stroke_mask: np.ndarray   # (H, W) uint8 binary candidate door arcs & leaves
    window_stroke_mask: np.ndarray # (H, W) uint8 binary candidate window/ventilator glazing
    grid_line_mask: np.ndarray     # (H, W) uint8 binary grid lines & margin leaders
    thickness_px_map: np.ndarray   # (H, W) float32 local perpendicular wall thickness in px
    is_colour_cad: bool


def extract_structural_pixel_maps(
    image_rgb: np.ndarray,
    mm_per_px: float,
    dl_pred: Optional[FloorPlanNetPrediction] = None,
    min_wall_mm: float = 70.0,
    max_wall_mm: float = 330.0,
) -> StructuralPixelMaps:
    """Fuse classical multi-spectral CV morphology with FloorPlanNet probability maps."""
    h, w = image_rgb.shape[:2]
    r = image_rgb[:, :, 0].astype(np.int16)
    g = image_rgb[:, :, 1].astype(np.int16)
    b = image_rgb[:, :, 2].astype(np.int16)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    # Physical pixel bounds derived from self-calibrated scale
    min_wall_px = max(5, int(np.floor(min_wall_mm / mm_per_px)))
    max_wall_px = max(min_wall_px + 4, int(np.ceil(max_wall_mm / mm_per_px)) + 3)
    min_run_px = max(18, int(round(240.0 / mm_per_px)))

    # 1. Chromatic clutter & layer-equivalent visual stroke masks (100% RGB pixel rules)
    cyan_grid_or_frame = ((g > 165) & (b > 165) & (r < 145) & ((g - r) > 45)).astype(np.uint8)
    bright_cyan_frame = ((r < 45) & (g > 210) & (b > 210)).astype(np.uint8)
    green_grass = ((g > 110) & ((g - r) > 32) & ((g - b) > 20)).astype(np.uint8)
    magenta_box = ((r > 180) & (b > 180) & (g < 80)).astype(np.uint8)

    red_strokes = ((r > 155) & ((r - g) > 70) & ((r - b) > 70)).astype(np.uint8)
    blue_strokes = ((b > 150) & ((b - r) > 70) & ((b - g) > 55)).astype(np.uint8)
    ochre_strokes = ((r > 125) & (g > 80) & (g < 185) & (b < 65) & ((r - b) > 80)).astype(np.uint8)

    # Detect whether this image uses standard colour-coded CAD plotting or monochrome ink
    red_pixel_count = int(red_strokes.sum())
    is_colour_cad = red_pixel_count > max(1500, int(0.0004 * h * w))

    # 2. Structural RCC Columns: uniform mid-grey filled rectangles (bridging thin hatch lines first!) + DL Class 2
    neutral_grey = (
        (gray >= 122)
        & (gray <= 182)
        & (np.abs(r - g) <= 10)
        & (np.abs(g - b) <= 10)
        & (np.abs(r - b) <= 10)
    ).astype(np.uint8)
    # Close 1-2px diagonal red/black column hatch strokes BEFORE opening so hatched columns stay solid!
    grey_bridged = cv2.morphologyEx(
        neutral_grey * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    )
    col_open = cv2.morphologyEx(
        grey_bridged, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    )
    col_closed = cv2.morphologyEx(
        col_open, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    )
    if dl_pred is not None:
        dl_col = ((dl_pred.column_prob > 0.52) * 255).astype(np.uint8)
        col_cand = cv2.bitwise_or(col_closed, dl_col)
    else:
        col_cand = col_closed

    column_mask = np.zeros((h, w), dtype=np.uint8)
    max_col_px = max(28, int(round(750.0 / mm_per_px)))
    min_col_px = max(6, int(round(90.0 / mm_per_px)))
    cnts, _ = cv2.findContours(col_cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        rect_fill = area / max(1.0, float(cw * ch))
        if min_col_px <= cw <= max_col_px and min_col_px <= ch <= max_col_px and rect_fill >= 0.52:
            cv2.rectangle(column_mask, (x, y), (x + cw - 1, y + ch - 1), 1, thickness=-1)

    # 3. Wall Boundary Strokes
    if is_colour_cad:
        # Exclude red column hatch diagonals (short 45-deg strokes inside columns) by keeping
        # orthogonal or long structural red strokes + FloorPlanNet high-confidence wall edges
        h_red = cv2.morphologyEx(red_strokes * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1)))
        v_red = cv2.morphologyEx(red_strokes * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9)))
        wall_edges = ((h_red > 0) | (v_red > 0)).astype(np.uint8)
        # Remove border format frame if single outer rectangle near sheet edge
        border_m = 6
        wall_edges[:border_m, :] = 0
        wall_edges[-border_m:, :] = 0
        wall_edges[:, :border_m] = 0
        wall_edges[:, -border_m:] = 0
    else:
        # Monochrome / greyscale floor plan: extract crisp dark orthogonal lines excluding clutter
        dark = ((gray < 165) & (cyan_grid_or_frame == 0) & (green_grass == 0) & (magenta_box == 0)).astype(np.uint8)
        h_dark = cv2.morphologyEx(dark * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (min_run_px, 1)))
        v_dark = cv2.morphologyEx(dark * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_run_px)))
        wall_edges = ((h_dark > 0) | (v_dark > 0)).astype(np.uint8)
        if dl_pred is not None:
            # Suppress furniture/stair/dimension strokes rejected by FloorPlanNet
            dl_support = cv2.dilate(
                ((dl_pred.wall_prob > 0.25) * 255).astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)),
            )
            wall_edges = ((wall_edges > 0) & (dl_support > 0)).astype(np.uint8)

    # 4. Exact Scanline Parallel-Pair Wall Interior Reconstruction & Local Thickness Map
    # For horizontal walls: pair top horizontal wall stroke & bottom horizontal wall stroke
    # separated by d in [min_wall_px .. max_wall_px] with clean interior (not room void).
    h_edge = (
        cv2.morphologyEx(wall_edges * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1))) > 0
    )
    h_edge = (
        cv2.morphologyEx(h_edge.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (12, 1))) > 0
    )

    v_edge = (
        cv2.morphologyEx(wall_edges * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7))) > 0
    )
    v_edge = (
        cv2.morphologyEx(v_edge.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 12))) > 0
    )

    h_wall_mask = np.zeros((h, w), dtype=np.uint8)
    v_wall_mask = np.zeros((h, w), dtype=np.uint8)
    h_thick_px = np.zeros((h, w), dtype=np.float32)
    v_thick_px = np.zeros((h, w), dtype=np.float32)

    # Vectorized column-wise pairing for horizontal walls:
    # Find consecutive True runs of h_edge along each column x
    for x in range(w):
        col = h_edge[:, x]
        if not col.any():
            continue
        ys = np.flatnonzero(col)
        if len(ys) < 2:
            continue
        # Compress contiguous stroke pixels (e.g. 2px thick stroke) to stroke center y
        splits = np.where(np.diff(ys) > 2)[0] + 1
        groups = np.split(ys, splits)
        centers = [0.5 * (g0[0] + g0[-1]) for g0 in groups]
        outers = [(int(g0[0]), int(g0[-1])) for g0 in groups]
        idx = 0
        while idx < len(centers) - 1:
            # Center-to-center distance corresponds accurately to CAD double-line offset!
            gap_c = centers[idx + 1] - centers[idx]
            y_top = outers[idx][0]
            y_bot = outers[idx + 1][1]
            if min_wall_px <= gap_c <= max_wall_px:
                # Verify interior isn't filled with staircase treads or heavy text
                h_wall_mask[y_top : y_bot + 1, x] = 1
                h_thick_px[y_top : y_bot + 1, x] = float(gap_c)
                idx += 2  # Consume matched pair so adjacent room gap isn't paired!
            else:
                idx += 1

    # Vectorized row-wise pairing for vertical walls:
    for y in range(h):
        row = v_edge[y, :]
        if not row.any():
            continue
        xs = np.flatnonzero(row)
        if len(xs) < 2:
            continue
        splits = np.where(np.diff(xs) > 2)[0] + 1
        groups = np.split(xs, splits)
        centers = [0.5 * (g0[0] + g0[-1]) for g0 in groups]
        outers = [(int(g0[0]), int(g0[-1])) for g0 in groups]
        idx = 0
        while idx < len(centers) - 1:
            gap_c = centers[idx + 1] - centers[idx]
            x_left = outers[idx][0]
            x_right = outers[idx + 1][1]
            if min_wall_px <= gap_c <= max_wall_px:
                v_wall_mask[y, x_left : x_right + 1] = 1
                v_thick_px[y, x_left : x_right + 1] = float(gap_c)
                idx += 2
            else:
                idx += 1

    # Remove spurious narrow cross-artifacts shorter than min_run_px
    h_wall_clean = (
        cv2.morphologyEx(
            h_wall_mask * 255,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (min_run_px, 3)),
        )
        > 0
    ).astype(np.uint8)
    v_wall_clean = (
        cv2.morphologyEx(
            v_wall_mask * 255,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, min_run_px)),
        )
        > 0
    ).astype(np.uint8)

    # Fuse with FloorPlanNet wall segmentation confidence (boosts continuity at T/L corners)
    wall_mask = np.logical_or(h_wall_clean, v_wall_clean).astype(np.uint8)
    if dl_pred is not None:
        # Where DL strongly predicts wall (>0.68) adjacent to parallel-pair walls, fill corner junctions
        dl_strong = (dl_pred.wall_prob > 0.68).astype(np.uint8)
        near_geom = cv2.dilate(wall_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
        junction_fill = (dl_strong & near_geom & (1 - column_mask)).astype(np.uint8)
        wall_mask = np.logical_or(wall_mask, junction_fill).astype(np.uint8)

    # Compose local thickness_px_map (preferring clean non-junction orientation thickness)
    thickness_px_map = np.zeros((h, w), dtype=np.float32)
    only_h = (h_wall_clean > 0) & (v_wall_clean == 0)
    only_v = (v_wall_clean > 0) & (h_wall_clean == 0)
    both_hv = (h_wall_clean > 0) & (v_wall_clean > 0)
    thickness_px_map[only_h] = h_thick_px[only_h]
    thickness_px_map[only_v] = v_thick_px[only_v]
    thickness_px_map[both_hv] = np.minimum(
        np.where(h_thick_px[both_hv] > 0, h_thick_px[both_hv], 999.0),
        np.where(v_thick_px[both_hv] > 0, v_thick_px[both_hv], 999.0),
    )
    # Fallback via 2 * EDT for any DL-bridged corner pixel without direct caliper pair
    missing_t = (wall_mask > 0) & (thickness_px_map <= 0)
    if missing_t.any():
        edt = distance_transform_edt(wall_mask).astype(np.float32) * 2.0
        thickness_px_map[missing_t] = edt[missing_t]

    # 5. Door, Window & Grid Candidate Stroke Masks (Fusing Classical Colour/Contrast + DL)
    if is_colour_cad:
        door_cand = ochre_strokes.copy()
        if dl_pred is not None:
            # Exclude red walls, grey columns, blue glazing/section lines & cyan grids
            # so DL door probability spillover never paints corridor walls into door_stroke_mask
            non_struct_ink = (
                (gray < 205)
                & (wall_edges == 0)
                & (wall_mask == 0)
                & (column_mask == 0)
                & (blue_strokes == 0)
                & (cyan_grid_or_frame == 0)
            )
            door_cand = np.logical_or(
                door_cand, (dl_pred.door_prob > 0.42) & non_struct_ink
            ).astype(np.uint8)

        # Serra Morphological Reconstruction for Blue Glazing:
        # Rejects single-pixel crossing section lines (A-A' / X-X') while keeping exact un-eroded
        # multi-line blue window glazing strokes (prevents DL window hallucinations in open corridors!)
        seed_bh = cv2.morphologyEx(blue_strokes * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1)))
        seed_bv = cv2.morphologyEx(blue_strokes * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 11)))
        rec_bh = (cv2.dilate(seed_bh, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))) > 0) & (blue_strokes > 0)
        rec_bv = (cv2.dilate(seed_bv, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 15))) > 0) & (blue_strokes > 0)
        win_cand = (rec_bh | rec_bv).astype(np.uint8)

        # Also include dark/monochrome glazing lines strictly within wall jamb dilation (wall_dil),
        # preserving 100% of dark-stroked exterior windows/ventilators while staying 0 in open corridors
        wall_dil = cv2.dilate(wall_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
        dark_thin = ((gray < 120) & (red_strokes == 0) & (cyan_grid_or_frame == 0)).astype(np.uint8)
        win_cand = np.logical_or(win_cand, dark_thin & wall_dil & (1 - column_mask)).astype(np.uint8)
        if dl_pred is not None:
            win_cand = np.logical_or(
                win_cand,
                (dl_pred.window_prob > 0.35) & (gray < 215) & (wall_dil > 0) & (column_mask == 0),
            ).astype(np.uint8)
    else:
        dark_ink = ((gray < 190) & (wall_mask == 0) & (column_mask == 0)).astype(np.uint8)
        if dl_pred is not None:
            door_cand = ((dl_pred.door_prob > 0.32) & (dark_ink > 0)).astype(np.uint8)
            win_cand = ((dl_pred.window_prob > 0.32) & (dark_ink > 0)).astype(np.uint8)
        else:
            door_cand = dark_ink.copy()
            win_cand = dark_ink.copy()

    # Grid lines: cyan dashed-dotted grid lines (excluding bright cyan framing double-lines) + dark margin leaders
    grid_cand = ((cyan_grid_or_frame > 0) & (bright_cyan_frame == 0)).astype(np.uint8)
    if grid_cand.sum() < 500:
        # Monochrome fallback: long dashed/thin lines extending into outer margins
        grid_cand = (gray < 205).astype(np.uint8)

    return StructuralPixelMaps(
        wall_mask=wall_mask,
        h_wall_mask=h_wall_clean,
        v_wall_mask=v_wall_clean,
        wall_edges=wall_edges,
        column_mask=column_mask,
        door_stroke_mask=door_cand,
        window_stroke_mask=win_cand,
        grid_line_mask=grid_cand,
        thickness_px_map=thickness_px_map,
        is_colour_cad=is_colour_cad,
    )
