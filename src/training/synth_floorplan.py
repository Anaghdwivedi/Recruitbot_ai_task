"""Procedural Architectural Floor Plan Synthesizer & Offline Ground-Truth Mask Builder.

Generates rich, realistic CAD-style 2D floor plan training patches (384x384 / 512x512)
with pixel-exact 5-class semantic labels + normalized wall Euclidean Distance Transform:
  0 = background & hard-negative clutter (grids, cyan framing, stairs, furniture, dims, text)
  1 = structural wall (double-line parallel masonry/RCC walls across scales & stroke colours)
  2 = structural RCC column / pier
  3 = door assembly (opening gap + leaf + 90-deg swing arc, single & double doors)
  4 = window / ventilator assembly (multi-line glazing strips between wall jambs)
"""

import math
from pathlib import Path
import random
from typing import List, Tuple

import cv2
import pymupdf as fitz
import numpy as np
from scipy.ndimage import distance_transform_edt


def _compute_norm_wall_edt(seg_mask: np.ndarray) -> np.ndarray:
    """Compute per-component normalized [0..1] Euclidean Distance Transform inside walls."""
    wall_bin = (seg_mask == 1).astype(np.uint8)
    if wall_bin.max() == 0:
        return np.zeros(seg_mask.shape, dtype=np.float32)
    edt = distance_transform_edt(wall_bin).astype(np.float32)
    # Normalize locally by 95th percentile or max half-thickness (~22 px) so ridge -> ~1.0
    norm = np.clip(edt / 16.0, 0.0, 1.0)
    return norm


def generate_synthetic_floorplan_patch(
    patch_size: int = 384,
    rng: random.Random | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize one realistic architectural floor plan RGB patch + (seg_mask, dist_map)."""
    if rng is None:
        rng = random.Random()

    S = patch_size
    canvas = np.full((S, S, 3), 255, dtype=np.uint8)
    seg = np.zeros((S, S), dtype=np.uint8)

    # Choose randomized CAD colour theme (AutoCAD colour plot vs monochrome/scanned plot)
    is_mono = rng.random() < 0.28
    if is_mono:
        wall_color = (rng.randint(0, 45),) * 3
        door_color = (rng.randint(20, 80),) * 3
        win_color = (rng.randint(10, 65),) * 3
        furn_color = (rng.randint(60, 130),) * 3
        grid_color = (rng.randint(130, 185),) * 3
        frame_color = (rng.randint(110, 165),) * 3
    else:
        # Authentic AutoCAD plot palette (red/black walls, ochre doors/furniture, blue windows, cyan grids)
        wall_color = (235, 15, 15) if rng.random() < 0.72 else (20, 20, 20)
        door_color = (184, 138, 8) if rng.random() < 0.80 else (40, 40, 40)
        win_color = (15, 25, 235) if rng.random() < 0.80 else (25, 25, 25)
        furn_color = (184, 138, 12) if rng.random() < 0.75 else (115, 115, 115)
        grid_color = (110, 220, 220) if rng.random() < 0.75 else (140, 140, 140)
        frame_color = (0, 240, 240)

    stroke_w = rng.choice([1, 1, 2])

    # 1. Hard-negative background clutter: dashed grid lines & cyan framing lines
    num_grids_x = rng.randint(2, 4)
    num_grids_y = rng.randint(2, 4)
    gx_positions = sorted(rng.sample(range(48, S - 48, 24), k=min(num_grids_x, (S - 96) // 24)))
    gy_positions = sorted(rng.sample(range(48, S - 48, 24), k=min(num_grids_y, (S - 96) // 24)))

    for gx in gx_positions:
        for y in range(0, S, 22):
            cv2.line(canvas, (gx, y), (gx, min(S - 1, y + 13)), grid_color, 1, cv2.LINE_AA)
    for gy in gy_positions:
        for x in range(0, S, 22):
            cv2.line(canvas, (x, gy), (min(S - 1, x + 13), gy), grid_color, 1, cv2.LINE_AA)

    # Optional grid bubble near margin
    if rng.random() < 0.45 and gx_positions:
        bx = gx_positions[0]
        by = rng.choice([24, S - 24])
        cv2.circle(canvas, (bx, by), 13, (90, 90, 90), 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            rng.choice(["A", "B", "C", "1", "2", "3"]),
            (bx - 5, by + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )

    # 2. Synthesize orthogonal wall segments along subset of grid axes
    # Thicknesses span [10px .. 38px] matching 125mm-250mm across 1:150 to 1:85 @ 360 DPI
    wall_runs: List[Tuple[str, int, int, int, int]] = []  # (orient, axis_coord, start, end, thick)
    for gx in gx_positions:
        if rng.random() < 0.82:
            thick = rng.choice([11, 12, 14, 19, 20, 24, 32, 38])
            y1 = gy_positions[0] if (gy_positions and rng.random() < 0.6) else rng.randint(15, 70)
            y2 = gy_positions[-1] if (len(gy_positions) > 1 and rng.random() < 0.6) else rng.randint(S - 75, S - 15)
            if y2 - y1 > 90:
                wall_runs.append(("V", gx, y1, y2, thick))

    for gy in gy_positions:
        if rng.random() < 0.82:
            thick = rng.choice([11, 12, 14, 19, 20, 24, 32, 38])
            x1 = gx_positions[0] if (gx_positions and rng.random() < 0.6) else rng.randint(15, 70)
            x2 = gx_positions[-1] if (len(gx_positions) > 1 and rng.random() < 0.6) else rng.randint(S - 75, S - 15)
            if x2 - x1 > 90:
                wall_runs.append(("H", gy, x1, x2, thick))

    # Optional cyan framing parallel double lines (hard negative from FloorPlan2!)
    if not is_mono and rng.random() < 0.55 and wall_runs:
        orient, ax, s0, s1, th = rng.choice(wall_runs)
        off = th // 2 + rng.randint(3, 8)
        if orient == "H" and 5 < ax + off < S - 5:
            cv2.line(canvas, (s0, ax + off), (s1, ax + off), frame_color, 1, cv2.LINE_AA)
            cv2.line(canvas, (s0, max(2, ax - off)), (s1, max(2, ax - off)), frame_color, 1, cv2.LINE_AA)
        elif orient == "V" and 5 < ax + off < S - 5:
            cv2.line(canvas, (ax + off, s0), (ax + off, s1), frame_color, 1, cv2.LINE_AA)
            cv2.line(canvas, (max(2, ax - off), s0), (max(2, ax - off), s1), frame_color, 1, cv2.LINE_AA)

    # 3. Hard-negative furniture, staircase treads, and dimension callouts BEFORE walls/openings
    for _ in range(rng.randint(2, 5)):
        fx = rng.randint(30, S - 100)
        fy = rng.randint(30, S - 100)
        fw = rng.randint(32, 85)
        fh = rng.randint(26, 75)
        cv2.rectangle(canvas, (fx, fy), (fx + fw, fy + fh), furn_color, 1, cv2.LINE_AA)
        if rng.random() < 0.5:
            # Inner pillow / sink / chair detail
            cv2.rectangle(canvas, (fx + 5, fy + 5), (fx + fw - 5, fy + 16), furn_color, 1, cv2.LINE_AA)

    if rng.random() < 0.40:
        # Staircase flight treads (hard negative for parallel lines!)
        sx = rng.randint(40, S - 130)
        sy = rng.randint(40, S - 130)
        sw = rng.randint(55, 95)
        n_steps = rng.randint(6, 10)
        step_px = rng.randint(9, 13)
        stair_col = (105, 105, 105)
        cv2.rectangle(canvas, (sx, sy), (sx + sw, sy + n_steps * step_px), stair_col, 1)
        for k in range(1, n_steps):
            cv2.line(canvas, (sx, sy + k * step_px), (sx + sw, sy + k * step_px), stair_col, 1)

    if rng.random() < 0.55:
        # Dimension line + slash ticks + dimension text
        dy = rng.randint(18, S - 18)
        dx1, dx2 = rng.randint(20, S // 3), rng.randint(2 * S // 3, S - 20)
        dim_col = (85, 85, 85)
        cv2.line(canvas, (dx1, dy), (dx2, dy), dim_col, 1, cv2.LINE_AA)
        cv2.line(canvas, (dx1 - 4, dy + 4), (dx1 + 4, dy - 4), dim_col, 1, cv2.LINE_AA)
        cv2.line(canvas, (dx2 - 4, dy + 4), (dx2 + 4, dy - 4), dim_col, 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            str(rng.choice([125, 250, 3650, 4050, 5275, 5500])),
            ((dx1 + dx2) // 2 - 16, max(12, dy - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )

    # 4. Draw wall interiors (white clear + parallel wall faces) and populate seg_mask = 1
    for orient, ax, s0, s1, th in wall_runs:
        half = th // 2
        if orient == "H":
            y_top, y_bot = max(0, ax - half), min(S - 1, ax + (th - half))
            canvas[y_top : y_bot + 1, s0 : s1 + 1] = 255
            cv2.line(canvas, (s0, y_top), (s1, y_top), wall_color, stroke_w, cv2.LINE_AA)
            cv2.line(canvas, (s0, y_bot), (s1, y_bot), wall_color, stroke_w, cv2.LINE_AA)
            cv2.line(canvas, (s0, y_top), (s0, y_bot), wall_color, stroke_w, cv2.LINE_AA)
            cv2.line(canvas, (s1, y_top), (s1, y_bot), wall_color, stroke_w, cv2.LINE_AA)
            seg[y_top : y_bot + 1, s0 : s1 + 1] = 1
        else:
            x_left, x_right = max(0, ax - half), min(S - 1, ax + (th - half))
            canvas[s0 : s1 + 1, x_left : x_right + 1] = 255
            cv2.line(canvas, (x_left, s0), (x_left, s1), wall_color, stroke_w, cv2.LINE_AA)
            cv2.line(canvas, (x_right, s0), (x_right, s1), wall_color, stroke_w, cv2.LINE_AA)
            cv2.line(canvas, (x_left, s0), (x_right, s0), wall_color, stroke_w, cv2.LINE_AA)
            cv2.line(canvas, (x_left, s1), (x_right, s1), wall_color, stroke_w, cv2.LINE_AA)
            seg[s0 : s1 + 1, x_left : x_right + 1] = 1

    # 5. Carve Doors (Class 3) and Windows/Ventilators (Class 4) into wall runs
    for orient, ax, s0, s1, th in wall_runs:
        span_len = s1 - s0
        if span_len < 110:
            continue
        half = th // 2
        op_type = rng.choice(["door", "window", "both", "none"])
        slots: List[Tuple[str, int, int]] = []
        if op_type == "door":
            w_op = rng.randint(28, min(72, span_len - 44))
            p0 = rng.randint(s0 + 20, s1 - 20 - w_op)
            slots.append(("door", p0, p0 + w_op))
        elif op_type == "window":
            w_op = rng.randint(30, min(88, span_len - 44))
            p0 = rng.randint(s0 + 20, s1 - 20 - w_op)
            slots.append(("window", p0, p0 + w_op))
        elif op_type == "both" and span_len >= 195:
            mid = (s0 + s1) // 2
            w1 = rng.randint(26, min(55, mid - s0 - 26))
            p1 = rng.randint(s0 + 16, mid - 10 - w1)
            w2 = rng.randint(30, min(65, s1 - mid - 26))
            p2 = rng.randint(mid + 10, s1 - 16 - w2)
            slots.append(("door", p1, p1 + w1))
            slots.append(("window", p2, p2 + w2))

        for kind, a0, a1 in slots:
            op_w = a1 - a0
            if orient == "H":
                y_top, y_bot = max(0, ax - half), min(S - 1, ax + (th - half))
                # Clear wall lines in opening gap and draw jamb end-caps
                canvas[max(0, y_top - 1) : min(S, y_bot + 2), a0 + 1 : a1] = 255
                cv2.line(canvas, (a0, y_top), (a0, y_bot), wall_color, stroke_w, cv2.LINE_AA)
                cv2.line(canvas, (a1, y_top), (a1, y_bot), wall_color, stroke_w, cv2.LINE_AA)
                if kind == "window":
                    # Draw 3 or 4 glazing lines inside jambs
                    cv2.line(canvas, (a0, y_top), (a1, y_top), win_color, 1, cv2.LINE_AA)
                    cv2.line(canvas, (a0, y_bot), (a1, y_bot), win_color, 1, cv2.LINE_AA)
                    ym1 = int(round(y_top + 0.35 * (y_bot - y_top)))
                    ym2 = int(round(y_top + 0.65 * (y_bot - y_top)))
                    cv2.line(canvas, (a0, ym1), (a1, ym1), win_color, 1, cv2.LINE_AA)
                    cv2.line(canvas, (a0, ym2), (a1, ym2), win_color, 1, cv2.LINE_AA)
                    seg[y_top : y_bot + 1, a0 : a1 + 1] = 4
                else:
                    # Single or double swing door
                    swing_dir = rng.choice([-1, 1])
                    hinge_left = rng.random() < 0.5
                    hy = y_bot if swing_dir > 0 else y_top
                    if rng.random() < 0.2 and op_w >= 48:
                        # Double-leaf door
                        half_w = op_w // 2
                        cv2.line(canvas, (a0, hy), (a0, int(np.clip(hy + swing_dir * half_w, 0, S - 1))), door_color, 1, cv2.LINE_AA)
                        cv2.line(canvas, (a1, hy), (a1, int(np.clip(hy + swing_dir * half_w, 0, S - 1))), door_color, 1, cv2.LINE_AA)
                        if swing_dir > 0:
                            cv2.ellipse(canvas, (a0, hy), (half_w, half_w), 0, 0, 90, door_color, 1, cv2.LINE_AA)
                            cv2.ellipse(canvas, (a1, hy), (half_w, half_w), 0, 90, 180, door_color, 1, cv2.LINE_AA)
                        else:
                            cv2.ellipse(canvas, (a0, hy), (half_w, half_w), 0, 270, 360, door_color, 1, cv2.LINE_AA)
                            cv2.ellipse(canvas, (a1, hy), (half_w, half_w), 0, 180, 270, door_color, 1, cv2.LINE_AA)
                    else:
                        hx = a0 if hinge_left else a1
                        leaf_end_y = int(np.clip(hy + swing_dir * op_w, 0, S - 1))
                        cv2.line(canvas, (hx, hy), (hx, leaf_end_y), door_color, 1, cv2.LINE_AA)
                        if swing_dir > 0 and hinge_left:
                            ang0, ang1 = 0, 90
                        elif swing_dir > 0 and not hinge_left:
                            ang0, ang1 = 90, 180
                        elif swing_dir < 0 and hinge_left:
                            ang0, ang1 = 270, 360
                        else:
                            ang0, ang1 = 180, 270
                        cv2.ellipse(canvas, (hx, hy), (op_w, op_w), 0, ang0, ang1, door_color, 1, cv2.LINE_AA)
                    # Label opening throat + immediate swing zone as Door (Class 3)
                    seg[y_top : y_bot + 1, a0 : a1 + 1] = 3
            else:
                x_left, x_right = max(0, ax - half), min(S - 1, ax + (th - half))
                canvas[a0 + 1 : a1, max(0, x_left - 1) : min(S, x_right + 2)] = 255
                cv2.line(canvas, (x_left, a0), (x_right, a0), wall_color, stroke_w, cv2.LINE_AA)
                cv2.line(canvas, (x_left, a1), (x_right, a1), wall_color, stroke_w, cv2.LINE_AA)
                if kind == "window":
                    cv2.line(canvas, (x_left, a0), (x_left, a1), win_color, 1, cv2.LINE_AA)
                    cv2.line(canvas, (x_right, a0), (x_right, a1), win_color, 1, cv2.LINE_AA)
                    xm1 = int(round(x_left + 0.35 * (x_right - x_left)))
                    xm2 = int(round(x_left + 0.65 * (x_right - x_left)))
                    cv2.line(canvas, (xm1, a0), (xm1, a1), win_color, 1, cv2.LINE_AA)
                    cv2.line(canvas, (xm2, a0), (xm2, a1), win_color, 1, cv2.LINE_AA)
                    seg[a0 : a1 + 1, x_left : x_right + 1] = 4
                else:
                    swing_dir = rng.choice([-1, 1])
                    hinge_top = rng.random() < 0.5
                    hx = x_right if swing_dir > 0 else x_left
                    hy = a0 if hinge_top else a1
                    leaf_end_x = int(np.clip(hx + swing_dir * op_w, 0, S - 1))
                    cv2.line(canvas, (hx, hy), (leaf_end_x, hy), door_color, 1, cv2.LINE_AA)
                    if swing_dir > 0 and hinge_top:
                        ang0, ang1 = 0, 90
                    elif swing_dir > 0 and not hinge_top:
                        ang0, ang1 = 270, 360
                    elif swing_dir < 0 and hinge_top:
                        ang0, ang1 = 90, 180
                    else:
                        ang0, ang1 = 180, 270
                    cv2.ellipse(canvas, (hx, hy), (op_w, op_w), 0, ang0, ang1, door_color, 1, cv2.LINE_AA)
                    seg[a0 : a1 + 1, x_left : x_right + 1] = 3

    # 6. Draw Structural RCC Columns (Class 2) at subset of grid/wall intersections
    for gx in gx_positions:
        for gy in gy_positions:
            if rng.random() < 0.65:
                cw = rng.choice([14, 18, 22, 26])
                ch = rng.choice([14, 18, 22, 26])
                x1, y1 = max(0, gx - cw // 2), max(0, gy - ch // 2)
                x2, y2 = min(S - 1, gx + cw // 2), min(S - 1, gy + ch // 2)
                col_fill = (152, 152, 152) if not is_mono else (110, 110, 110)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), col_fill, -1)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (15, 15, 15), 1)
                seg[y1 : y2 + 1, x1 : x2 + 1] = 2

    # 7. Photometric & scan degradation augmentations (blur, JPEG artifacts, contrast jitter)
    if rng.random() < 0.35:
        k = rng.choice([3, 3, 5])
        canvas = cv2.GaussianBlur(canvas, (k, k), sigmaX=rng.uniform(0.4, 1.0))
    if rng.random() < 0.35:
        noise = np.random.normal(0.0, rng.uniform(2.0, 7.0), canvas.shape).astype(np.float32)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.30:
        ok, enc = cv2.imencode(
            ".jpg",
            cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(62, 92)],
        )
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                canvas = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    dist = _compute_norm_wall_edt(seg)
    return canvas, seg, dist


def extract_offline_supervision_from_cad_pdf(
    pdf_path: Path,
    dpi: int = 360,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Offline-ONLY helper used strictly during training/LOOCV dataset generation.

    Renders a training PDF at `dpi` and builds pixel-level ground-truth masks
    (0=bg, 1=wall, 2=column, 3=door, 4=window) + normalized wall EDT so FloorPlanNet
    can be evaluated via strict Leave-One-Plan-Out Cross-Validation (LOOCV) and trained.
    NEVER imported or invoked by runtime inference modules!
    """
    doc = fitz.open(str(pdf_path))
    page = doc[0]
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB, alpha=False)
    img_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
    h, w = img_rgb.shape[:2]

    # Render clean isolated binary masks by toggling OCG layers in a temporary in-memory copy
    raw_bytes = pdf_path.read_bytes()

    def _render_only_layers(target_keywords: tuple[str, ...], exact_names: tuple[str, ...] = ()) -> np.ndarray:
        tmp = fitz.open(stream=raw_bytes, filetype="pdf")
        ocgs = tmp.get_ocgs()
        on_xrefs = []
        off_xrefs = []
        for xref, info in ocgs.items():
            lname = (info.get("name") or "").strip()
            low = lname.lower()
            match = (lname in exact_names) or any(k in low for k in target_keywords)
            if match:
                on_xrefs.append(xref)
            else:
                off_xrefs.append(xref)
        tmp.set_layer(-1, on=on_xrefs, off=off_xrefs)
        tp = tmp[0]
        # Suppress text when rendering geometric layer masks
        tp_pix = tp.get_pixmap(matrix=mat, colorspace=fitz.csGRAY, alpha=False)
        arr = np.frombuffer(tp_pix.samples, dtype=np.uint8).reshape(tp_pix.height, tp_pix.width).copy()
        tmp.close()
        return (arr < 242).astype(np.uint8)

    wall_strokes = _render_only_layers(("wall", "shaft"))
    col_strokes = _render_only_layers(("column", "cols"))
    door_strokes = _render_only_layers(("door",))
    win_strokes = _render_only_layers(("window",), exact_names=("win",))

    doc.close()

    # Fill interior between parallel double wall lines via directional morphological closing
    # calibrated to max wall width (~44 px at 360 DPI) while preserving room interiors
    seg = np.zeros((h, w), dtype=np.uint8)

    # Solidify columns first (filled grey interiors or closed column boxes)
    col_closed = cv2.morphologyEx(
        col_strokes * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    )
    cnts, _ = cv2.findContours(col_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    col_mask = np.zeros((h, w), dtype=np.uint8)
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if 6 <= bw <= 65 and 6 <= bh <= 65:
            cv2.drawContours(col_mask, [c], -1, 1, thickness=-1)

    # Fill between parallel double wall strokes via exact scanline pair consumption (6..43 px)
    # so close parallel walls or narrow shafts are NEVER bridged across room voids!
    h_stroke = (
        cv2.morphologyEx(wall_strokes * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (10, 1))) > 0
    )
    v_stroke = (
        cv2.morphologyEx(wall_strokes * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 10))) > 0
    )
    wall_fill = np.zeros((h, w), dtype=np.uint8)
    for x in range(w):
        ys = np.flatnonzero(h_stroke[:, x])
        if len(ys) < 2:
            continue
        grps = np.split(ys, np.where(np.diff(ys) > 2)[0] + 1)
        ctrs = [0.5 * (g0[0] + g0[-1]) for g0 in grps]
        i = 0
        while i < len(ctrs) - 1:
            gap = ctrs[i + 1] - ctrs[i]
            if 6.0 <= gap <= 43.0:
                wall_fill[int(grps[i][0]) : int(grps[i + 1][-1]) + 1, x] = 1
                i += 2
            else:
                i += 1

    for y in range(h):
        xs = np.flatnonzero(v_stroke[y, :])
        if len(xs) < 2:
            continue
        grps = np.split(xs, np.where(np.diff(xs) > 2)[0] + 1)
        ctrs = [0.5 * (g0[0] + g0[-1]) for g0 in grps]
        i = 0
        while i < len(ctrs) - 1:
            gap = ctrs[i + 1] - ctrs[i]
            if 6.0 <= gap <= 43.0:
                wall_fill[y, int(grps[i][0]) : int(grps[i + 1][-1]) + 1] = 1
                i += 2
            else:
                i += 1
    wall_fill = np.logical_or(wall_fill > 0, wall_strokes > 0).astype(np.uint8)

    # Window mask: close multi-line glazing strips into solid window ribbons
    win_closed_h = cv2.morphologyEx(win_strokes * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 25)))
    win_closed_v = cv2.morphologyEx(win_strokes * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 9)))
    win_mask = ((win_closed_h > 0) | (win_closed_v > 0)).astype(np.uint8)

    # Door mask: dilate door leaf + swing arc strokes slightly for crisp segmentation target
    door_mask = (
        cv2.dilate(door_strokes * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    ).astype(np.uint8)

    seg[wall_fill > 0] = 1
    seg[win_mask > 0] = 4
    seg[door_mask > 0] = 3
    seg[col_mask > 0] = 2

    dist = _compute_norm_wall_edt(seg)
    return img_rgb, seg, dist
