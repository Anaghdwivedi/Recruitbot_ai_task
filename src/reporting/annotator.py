"""Stage 7 Publication-Grade Visual Annotator for Tasks 1, 2, 3, and 4.

Renders high-DPI colour-coded floor plans with collision-free pill badges, legends,
bridged-opening indicators, grid-total callouts, jamb boundary dimension arrows,
and exports a combined multi-page annotated PDF.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pymupdf as fitz

from src.calibration.scale_calibrator import ScaleCalibrationResult
from src.config import get_thickness_color_bgr
from src.cv.symbol_detectors import DetectedGridLine
from src.tasks.task1_walls import DetectedWall
from src.tasks.task2_grids import Task2GridSummary
from src.tasks.task3_openings import DetectedOpening
from src.tasks.task4_widths import OpeningWidthMeasurement


class LabelCollisionPlacer:
    """2D occupancy & blueprint-ink-repelling placer so callout pill badges never overlap
    each other and automatically steer away from dense room text / dimension / grid lines.
    """

    def __init__(
        self,
        width: int,
        height: int,
        base_rgb: np.ndarray | None = None,
        safe_margin: int = 28,
    ):
        self.w = width
        self.h = height
        self.safe_margin = safe_margin
        self.occupied: List[Tuple[int, int, int, int]] = []
        self.soft_avoid: List[Tuple[int, int, int, int]] = []
        if base_rgb is not None:
            gray = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2GRAY)
            # Capture even faint cyan grids, dashed lines, and dimension ticks (< 245)
            # and dilate 3x3 so 1-px CAD lines register strong repulsion weight
            raw_ink = (gray < 245).astype(np.uint8)
            dil_ink = cv2.dilate(raw_ink, np.ones((3, 3), dtype=np.uint8), iterations=1)
            self.ink_sat: np.ndarray | None = cv2.integral(dil_ink)
        else:
            self.ink_sat = None

    def add_soft_avoid(self, x0: int, y0: int, x1: int, y1: int) -> None:
        self.soft_avoid.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))

    def _ink_fraction(self, x0: int, y0: int, x1: int, y1: int) -> float:
        if self.ink_sat is None:
            return 0.0
        xa, ya = max(0, x0 - 3), max(0, y0 - 3)
        xb, yb = min(self.w, x1 + 3), min(self.h, y1 + 3)
        area = max(1, (xb - xa) * (yb - ya))
        s = (
            int(self.ink_sat[yb, xb])
            - int(self.ink_sat[ya, xb])
            - int(self.ink_sat[yb, xa])
            + int(self.ink_sat[ya, xa])
        )
        return float(s) / float(area)

    def _soft_overlap_fraction(self, x0: int, y0: int, x1: int, y1: int) -> float:
        if not self.soft_avoid:
            return 0.0
        area = float(max(1, (x1 - x0) * (y1 - y0)))
        ov_sum = 0.0
        for sx0, sy0, sx1, sy1 in self.soft_avoid:
            ix = max(0, min(x1, sx1) - max(x0, sx0))
            iy = max(0, min(y1, sy1) - max(y0, sy0))
            if ix > 0 and iy > 0:
                ov_sum += float(ix * iy)
        return min(1.8, ov_sum / area)

    def place(
        self,
        anchor_x: float,
        anchor_y: float,
        box_w: int,
        box_h: int,
        candidates_offsets: List[Tuple[int, int]],
    ) -> Tuple[int, int, bool]:
        """Return lowest-ink collision-free top-left (x0, y0) within safe canvas margins."""
        m = self.safe_margin
        pad = 7
        best_slot: Tuple[int, int] | None = None
        best_cost = 1e9

        for dx, dy in candidates_offsets:
            x0 = int(np.clip(round(anchor_x + dx - box_w * 0.5), m, max(m, self.w - box_w - m)))
            y0 = int(np.clip(round(anchor_y + dy - box_h * 0.5), m, max(m, self.h - box_h - m)))
            x1, y1 = x0 + box_w, y0 + box_h
            clash = any(
                not (x1 + pad < ox0 or x0 - pad > ox1 or y1 + pad < oy0 or y0 - pad > oy1)
                for ox0, oy0, ox1, oy1 in self.occupied
            )
            if clash:
                continue

            ink_f = self._ink_fraction(x0, y0, x1, y1)
            soft_f = self._soft_overlap_fraction(x0, y0, x1, y1)
            dist = float(np.hypot((x0 + box_w * 0.5) - anchor_x, (y0 + box_h * 0.5) - anchor_y))
            cost = 1.85 * ink_f + 1.15 * soft_f + 0.0016 * dist
            if cost < best_cost:
                best_cost = cost
                best_slot = (x0, y0)
                if ink_f <= 0.008 and soft_f == 0.0 and dist <= 38.0:
                    break

        if best_slot is not None:
            x0, y0 = best_slot
            self.occupied.append((x0, y0, x0 + box_w, y0 + box_h))
            return x0, y0, True

        # Fallback: ink-ranked spiral search up to +/- 170 px for ultra-dense toilet clusters
        best_spiral: Tuple[int, int] | None = None
        best_spiral_cost = 1e9
        for rad in (76, 104, 134, 166):
            for ang_deg in range(0, 360, 24):
                rad_a = np.deg2rad(ang_deg)
                dx = int(round(rad * np.cos(rad_a)))
                dy = int(round(rad * np.sin(rad_a)))
                x0 = int(np.clip(round(anchor_x + dx - box_w * 0.5), m, max(m, self.w - box_w - m)))
                y0 = int(np.clip(round(anchor_y + dy - box_h * 0.5), m, max(m, self.h - box_h - m)))
                x1, y1 = x0 + box_w, y0 + box_h
                clash = any(
                    not (x1 + pad < ox0 or x0 - pad > ox1 or y1 + pad < oy0 or y0 - pad > oy1)
                    for ox0, oy0, ox1, oy1 in self.occupied
                )
                if clash:
                    continue
                sc = 1.85 * self._ink_fraction(x0, y0, x1, y1) + 0.9 * self._soft_overlap_fraction(x0, y0, x1, y1) + 0.0016 * rad
                if sc < best_spiral_cost:
                    best_spiral_cost = sc
                    best_spiral = (x0, y0)
            if best_spiral is not None:
                self.occupied.append((best_spiral[0], best_spiral[1], best_spiral[0] + box_w, best_spiral[1] + box_h))
                return best_spiral[0], best_spiral[1], True

        dx, dy = candidates_offsets[0]
        x0 = int(np.clip(round(anchor_x + dx - box_w * 0.5), m, max(m, self.w - box_w - m)))
        y0 = int(np.clip(round(anchor_y + dy - box_h * 0.5), m, max(m, self.h - box_h - m)))
        self.occupied.append((x0, y0, x0 + box_w, y0 + box_h))
        return x0, y0, False


def _prepare_faded_base(image_rgb: np.ndarray, fade_to_white: float = 0.52) -> np.ndarray:
    """Convert RGB plan to slightly faded BGR base so structural colour overlays pop crisply."""
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR).astype(np.float32)
    blended = bgr * (1.0 - fade_to_white) + 255.0 * fade_to_white
    return np.clip(blended, 0, 255).astype(np.uint8)


def _draw_pill_badge(
    canvas_bgr: np.ndarray,
    placer: LabelCollisionPlacer,
    anchor_x: float,
    anchor_y: float,
    text: str,
    border_bgr: Tuple[int, int, int],
    fill_bgr: Tuple[int, int, int] = (255, 255, 255),
    text_bgr: Tuple[int, int, int] = (10, 14, 20),
    font_scale: float = 0.48,
    thickness: int = 1,
    offsets: List[Tuple[int, int]] | None = None,
    draw_leader: bool = True,
) -> None:
    if offsets is None:
        offsets = [
            (0, -30), (0, 30), (-52, -26), (52, 26), (-52, 26), (52, -26),
            (-72, 0), (72, 0), (0, -56), (0, 56), (-78, -42), (78, 42),
            (-78, 42), (78, -42), (-105, 0), (105, 0),
        ]
    h, w = canvas_bgr.shape[:2]
    # Resolution-adaptive scale boost so pills remain crisp at 100% full-page PDF zoom
    eff_scale = font_scale * max(1.0, min(1.18, max(w, h) / 3900.0))
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, eff_scale, thickness)
    accent_w = 6
    pad_x, pad_y = 9, 7
    bw, bh = tw + 2 * pad_x + accent_w, th + 2 * pad_y
    x0, y0, _ = placer.place(anchor_x, anchor_y, bw, bh, offsets)
    cx_box, cy_box = x0 + bw * 0.5, y0 + bh * 0.5

    if draw_leader and (abs(cx_box - anchor_x) > bw * 0.42 or abs(cy_box - anchor_y) > bh * 0.42):
        p_anc = (int(round(anchor_x)), int(round(anchor_y)))
        p_box = (int(round(cx_box)), int(round(cy_box)))
        cv2.line(canvas_bgr, p_anc, p_box, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.line(canvas_bgr, p_anc, p_box, border_bgr, 1, cv2.LINE_AA)
        cv2.circle(canvas_bgr, p_anc, 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas_bgr, p_anc, 3, border_bgr, -1, cv2.LINE_AA)

    # AutoCAD-style pure-white outer background-mask knockout (+4 px cushion around pill)
    # so underlying blueprint lines break cleanly around the box for crisp 100%-zoom legibility
    hx0, hy0 = max(0, x0 - 4), max(0, y0 - 4)
    hx1, hy1 = min(w - 1, x0 + bw + 5), min(h - 1, y0 + bh + 5)
    cv2.rectangle(canvas_bgr, (hx0, hy0), (hx1, hy1), (255, 255, 255), -1)

    sx1, sy1 = min(w - 1, x0 + bw + 3), min(h - 1, y0 + bh + 3)
    cv2.rectangle(canvas_bgr, (x0 + 2, y0 + 2), (sx1, sy1), (190, 195, 204), -1)
    cv2.rectangle(canvas_bgr, (x0, y0), (x0 + bw, y0 + bh), fill_bgr, -1)
    cv2.rectangle(canvas_bgr, (x0, y0), (x0 + accent_w, y0 + bh), border_bgr, -1)
    cv2.rectangle(canvas_bgr, (x0, y0), (x0 + bw, y0 + bh), border_bgr, 2, cv2.LINE_AA)
    cv2.putText(
        canvas_bgr,
        text,
        (x0 + accent_w + pad_x, y0 + pad_y + th),
        font,
        eff_scale,
        text_bgr,
        thickness,
        cv2.LINE_AA,
    )


def _draw_legend_card(
    canvas_bgr: np.ndarray,
    title: str,
    rows: List[Tuple[Tuple[int, int, int], str]],
    corner: str = "top_right",
    base_rgb: np.ndarray | None = None,
) -> Tuple[int, int, int, int]:
    """Draw high-visibility opaque legend card anchored to the upper-right drawing envelope
    so wide-margin portrait/square sheets (like FloorPlan2) never push the legend out into
    detachable far-right blank space while keeping generous canvas margins.
    """
    h, w = canvas_bgr.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    ui_mul = max(1.0, min(1.26, max(w, h) / 3650.0))
    margin_x = 56
    margin_y = 56
    pad_x = int(round(20 * ui_mul))
    pad_y = int(round(16 * ui_mul))
    swatch_w = int(round(26 * ui_mul))
    swatch_gap = int(round(11 * ui_mul))
    right_safety = int(round(22 * ui_mul))

    title_scale = 0.58 * ui_mul
    row_scale = 0.49 * ui_mul
    for _ in range(4):
        title_tw = cv2.getTextSize(title, font, title_scale, 2)[0][0]
        rows_tw = max(
            (swatch_w + swatch_gap + cv2.getTextSize(txt, font, row_scale, 1)[0][0] for _, txt in rows),
            default=0,
        )
        max_tw = max(title_tw, rows_tw)
        card_w = max_tw + 2 * pad_x + right_safety
        if card_w <= (w - 2 * margin_x):
            break
        title_scale *= 0.90
        row_scale *= 0.90

    line_h = int(round(28 * ui_mul))
    header_h = int(round(34 * ui_mul))
    card_h = 2 * pad_y + header_h + len(rows) * line_h

    if corner == "top_right":
        target_x1 = w - margin_x
        ink_sat = None
        if base_rgb is not None:
            gray = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2GRAY)
            ink_bin = (gray < 238).astype(np.uint8)
            ink_sat = cv2.integral(ink_bin)
            _, xs_body = np.where(ink_bin[: int(0.85 * h), :] > 0)
            if xs_body.size > 0:
                body_xmax = int(xs_body.max())
                target_x1 = min(w - margin_x, max(card_w + margin_x, body_xmax + int(0.65 * card_w)))

        x0_base = max(margin_x, target_x1 - card_w)
        y0 = margin_y
        if ink_sat is not None:
            cand_x0s = sorted(
                {
                    int(np.clip(x0_base + dx, margin_x, max(margin_x, w - card_w - margin_x)))
                    for dx in (0, 60, -60, 120, -120, 180)
                    if (x0_base + dx + card_w) <= min(w - margin_x, target_x1 + 190)
                }
            )
            best_x0 = x0_base
            best_score = 1e9
            for cx0 in cand_x0s:
                cx1 = min(w - margin_x, cx0 + card_w)
                cy1 = min(h - margin_y, y0 + card_h)
                s_ink = (
                    int(ink_sat[cy1, cx1])
                    - int(ink_sat[y0, cx1])
                    - int(ink_sat[cy1, cx0])
                    + int(ink_sat[y0, cx0])
                )
                ink_frac = float(s_ink) / float(max(1, (cx1 - cx0) * (cy1 - y0)))
                score = ink_frac + 0.00008 * abs(cx0 - x0_base)
                if score < best_score:
                    best_score = score
                    best_x0 = cx0
            x0 = best_x0
        else:
            x0 = x0_base
    else:
        x0, y0 = margin_x, margin_y

    x1 = min(w - margin_x, x0 + card_w)
    y1 = min(h - margin_y, y0 + card_h)

    cv2.rectangle(
        canvas_bgr,
        (max(0, x0 - 5), max(0, y0 - 5)),
        (min(w - 1, x1 + 7), min(h - 1, y1 + 7)),
        (255, 255, 255),
        -1,
    )
    cv2.rectangle(
        canvas_bgr,
        (min(w - 4, x0 + 4), min(h - 4, y0 + 4)),
        (min(w - 4, x1 + 4), min(h - 4, y1 + 4)),
        (182, 188, 196),
        -1,
    )
    cv2.rectangle(canvas_bgr, (x0, y0), (x1, y1), (255, 255, 255), -1)
    hdr_bottom = y0 + pad_y + int(round(24 * ui_mul))
    cv2.rectangle(canvas_bgr, (x0, y0), (x1, hdr_bottom), (48, 35, 24), -1)
    cv2.rectangle(canvas_bgr, (x0, y0), (x1, y1), (30, 35, 42), 2, cv2.LINE_AA)
    cv2.putText(
        canvas_bgr,
        title,
        (x0 + pad_x, y0 + pad_y + int(round(16 * ui_mul))),
        font,
        title_scale,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    swatch_h = int(round(17 * ui_mul))
    for idx, (col_bgr, txt) in enumerate(rows):
        ry = y0 + pad_y + header_h + int(round(16 * ui_mul)) + idx * line_h
        cv2.rectangle(canvas_bgr, (x0 + pad_x, ry - swatch_h + 3), (x0 + pad_x + swatch_w, ry + 3), col_bgr, -1)
        cv2.rectangle(canvas_bgr, (x0 + pad_x, ry - swatch_h + 3), (x0 + pad_x + swatch_w, ry + 3), (30, 30, 30), 1)
        cv2.putText(
            canvas_bgr,
            txt,
            (x0 + pad_x + swatch_w + swatch_gap, ry),
            font,
            row_scale,
            (16, 20, 26),
            1,
            cv2.LINE_AA,
        )

    return (x0, y0, x1, y1)


def render_task1_walls_image(
    image_rgb: np.ndarray,
    walls: List[DetectedWall],
    scale_cal: ScaleCalibrationResult,
    plan_name: str,
) -> np.ndarray:
    """Render Task 1 colour-coded wall thickness, unique IDs, and opening-inclusive lengths."""
    canvas = _prepare_faded_base(image_rgb, fade_to_white=0.55)
    overlay = canvas.copy()
    h, w = canvas.shape[:2]

    # Group thickness counts for legend
    thick_counts: Dict[int, int] = {}
    for wl in walls:
        thick_counts[wl.thickness_mm] = thick_counts.get(wl.thickness_mm, 0) + 1
        x1, y1, x2, y2 = wl.bbox_px
        cv2.rectangle(overlay, (x1, y1), (x2, y2), wl.color_bgr, -1)

    cv2.addWeighted(overlay, 0.56, canvas, 0.44, 0, canvas)

    # Draw crisp wall outlines & centerline bridge lines across openings
    for wl in walls:
        x1, y1, x2, y2 = wl.bbox_px
        cv2.rectangle(canvas, (x1, y1), (x2, y2), wl.color_bgr, 2, cv2.LINE_AA)
        for g in wl.bridged_gaps:
            if g.kind in ("door", "window", "opening"):
                if wl.orientation == "H":
                    p_a = (int(round(g.start_px)), int(round(wl.axis_px)))
                    p_b = (int(round(g.end_px)), int(round(wl.axis_px)))
                else:
                    p_a = (int(round(wl.axis_px)), int(round(g.start_px)))
                    p_b = (int(round(wl.axis_px)), int(round(g.end_px)))
                cv2.line(canvas, p_a, p_b, wl.color_bgr, 2, cv2.LINE_AA)

    legend_rows = [
        (
            get_thickness_color_bgr(t_mm),
            f"{t_mm} mm Wall ({cnt} segs)",
        )
        for t_mm, cnt in sorted(thick_counts.items())
    ]
    legend_rows.append(((90, 90, 90), f"Total Walls: {len(walls)} | Scale ~1:{scale_cal.effective_scale_ratio:.0f}"))
    leg_box = _draw_legend_card(
        canvas, f"{plan_name} - Task 1: Wall Thickness & Length", legend_rows, "top_right", base_rgb=image_rgb
    )

    placer = LabelCollisionPlacer(w, h, base_rgb=image_rgb)
    placer.occupied.append(leg_box)
    for wl in walls:
        x1, y1, x2, y2 = wl.bbox_px
        placer.add_soft_avoid(x1 - 2, y1 - 2, x2 + 2, y2 + 2)

    # Place ID + Length (mm) badge on walls (longest walls first so major walls get prime slots)
    for wl in sorted(walls, key=lambda x: x.total_length_mm, reverse=True):
        mx = 0.5 * (wl.p1_px[0] + wl.p2_px[0])
        my = 0.5 * (wl.p1_px[1] + wl.p2_px[1])
        lbl = f"{wl.wall_id}: {int(round(wl.total_length_mm))}mm"
        offsets = (
            [
                (0, -22), (0, 22), (-42, -26), (42, 26), (-42, 26), (42, -26),
                (0, -44), (0, 44), (-70, -22), (70, 22),
            ]
            if wl.orientation == "H"
            else [
                (42, 0), (-42, 0), (46, -24), (-46, 24), (46, 24), (-46, -24),
                (68, 0), (-68, 0), (0, -32), (0, 32),
            ]
        )
        _draw_pill_badge(
            canvas,
            placer,
            mx,
            my,
            lbl,
            border_bgr=wl.color_bgr,
            font_scale=0.43,
            offsets=offsets,
        )

    return canvas


def render_task2_grids_image(
    image_rgb: np.ndarray,
    grid_lines: List[DetectedGridLine],
    walls: List[DetectedWall],
    grid_summary: Task2GridSummary,
    plan_name: str,
) -> np.ndarray:
    """Render Task 2 grid axes, mapped wall segments, and per-grid wall length totals."""
    canvas = _prepare_faded_base(image_rgb, fade_to_white=0.58)
    overlay = canvas.copy()
    h, w = canvas.shape[:2]

    # Highlight only walls mapped to grid lines
    mapped_ids = set(grid_summary.wall_to_grid_map.keys())
    for wl in walls:
        x1, y1, x2, y2 = wl.bbox_px
        col = wl.color_bgr if wl.wall_id in mapped_ids else (190, 190, 190)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), col, -1)
    cv2.addWeighted(overlay, 0.48, canvas, 0.52, 0, canvas)

    # Draw crisp grid lines & bubble circles
    num_col = (195, 85, 15)   # Cobalt Blue in BGR
    alp_col = (135, 25, 155)  # Deep Magenta in BGR

    totals_lookup: Dict[Tuple[str, str], float] = {}
    for r in grid_summary.numbered_rows + grid_summary.alphabetical_rows:
        totals_lookup[(r.category, r.grid_id)] = r.total_wall_length_mm

    placer = LabelCollisionPlacer(w, h, base_rgb=image_rgb)
    num_orient = (
        "Horizontal"
        if grid_summary.numbered_rows and grid_summary.numbered_rows[0].orientation == "H"
        else "Vertical"
    )
    alp_orient = (
        "Vertical"
        if grid_summary.alphabetical_rows and grid_summary.alphabetical_rows[0].orientation == "V"
        else "Horizontal"
    )
    legend_rows = [
        (
            num_col,
            f"Numbered Grids ({len(grid_summary.numbered_rows)} {num_orient}): {int(round(grid_summary.numbered_total_mm)):,} mm",
        ),
        (
            alp_col,
            f"Alphabetical Grids ({len(grid_summary.alphabetical_rows)} {alp_orient}): {int(round(grid_summary.alphabetical_total_mm)):,} mm",
        ),
        ((40, 130, 40), f"Combined Grid Wall Sum: {int(round(grid_summary.grand_total_mm)):,} mm"),
    ]
    leg_box = _draw_legend_card(
        canvas, f"{plan_name} - Task 2: Grid-Wise Wall Lengths", legend_rows, "top_right", base_rgb=image_rgb
    )
    placer.occupied.append(leg_box)

    for g in grid_lines:
        g_col = num_col if g.category == "numbered" else alp_col
        c_int = int(round(g.coord_px))
        s0, s1 = int(round(g.span_start_px)), int(round(g.span_end_px))
        if g.orientation == "V":
            cv2.line(canvas, (c_int, max(10, s0 - 45)), (c_int, min(h - 10, s1 + 45)), g_col, 2, cv2.LINE_AA)
            anchor = (float(c_int), float(max(44, s0 - 28)))
        else:
            cv2.line(canvas, (max(10, s0 - 45), c_int), (min(w - 10, s1 + 45), c_int), g_col, 2, cv2.LINE_AA)
            anchor = (float(max(75, s0 - 32)), float(c_int))

        for b in g.bubbles:
            cv2.circle(canvas, (int(round(b.cx)), int(round(b.cy))), int(round(b.radius)), g_col, 2, cv2.LINE_AA)
            placer.add_soft_avoid(
                int(b.cx - b.radius - 4),
                int(b.cy - b.radius - 4),
                int(b.cx + b.radius + 4),
                int(b.cy + b.radius + 4),
            )

        tot_mm = totals_lookup.get((g.category, g.label), 0.0)
        badge_txt = f"Grid {g.label}: {int(round(tot_mm)):,} mm"
        _draw_pill_badge(
            canvas,
            placer,
            anchor[0],
            anchor[1],
            badge_txt,
            border_bgr=g_col,
            fill_bgr=(255, 255, 255),
            font_scale=0.46,
            offsets=[(0, -30), (0, 30), (54, -22), (-54, 22), (0, -56), (0, 56), (70, 0), (-70, 0)],
        )

    return canvas


def render_task3_openings_image(
    image_rgb: np.ndarray,
    walls: List[DetectedWall],
    openings: List[DetectedOpening],
    plan_name: str,
) -> np.ndarray:
    """Render Task 3 detected Doors & Windows with unique IDs and associated wall thickness."""
    canvas = _prepare_faded_base(image_rgb, fade_to_white=0.55)
    overlay = canvas.copy()
    h, w = canvas.shape[:2]

    for wl in walls:
        x1, y1, x2, y2 = wl.bbox_px
        cv2.rectangle(overlay, (x1, y1), (x2, y2), wl.color_bgr, -1)
    cv2.addWeighted(overlay, 0.36, canvas, 0.64, 0, canvas)

    door_bgr = (0, 115, 240)   # Crisp Amber-Orange in BGR
    win_bgr = (210, 70, 15)    # Royal Blue in BGR

    n_doors = sum(1 for o in openings if o.opening_type == "Door")
    n_wins = sum(1 for o in openings if o.opening_type == "Window")
    host_thicknesses = sorted({op.wall_thickness_mm for op in openings} | {125, 250})
    legend_rows = [
        (door_bgr, f"Detected Doors (D1..D{n_doors}): {n_doors}"),
        (win_bgr, f"Detected Windows/Vents (W1..W{n_wins}): {n_wins}"),
    ] + [
        (get_thickness_color_bgr(t_mm), f"{t_mm} mm Host Wall")
        for t_mm in host_thicknesses
    ]
    placer = LabelCollisionPlacer(w, h, base_rgb=image_rgb)
    leg_box = _draw_legend_card(
        canvas, f"{plan_name} - Task 3: Door & Window Wall Mapping", legend_rows, "top_right", base_rgb=image_rgb
    )
    placer.occupied.append(leg_box)

    # First draw all opening highlight boxes & register them as soft-avoid regions
    for op in openings:
        col = door_bgr if op.opening_type == "Door" else win_bgr
        x1, y1, x2, y2 = op.bbox_px
        cv2.rectangle(canvas, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), col, 3, cv2.LINE_AA)
        placer.add_soft_avoid(x1 - 5, y1 - 5, x2 + 5, y2 + 5)

    for op in openings:
        col = door_bgr if op.opening_type == "Door" else win_bgr
        cx, cy = op.center_px
        tag_note = f"({op.subtype_tag}) " if op.subtype_tag and op.subtype_tag != op.opening_id else ""
        lbl = f"{op.opening_id} {tag_note}-> {op.wall_thickness_mm}mm"
        offsets = (
            [
                (0, -28), (0, 28), (-48, -26), (48, 26), (-48, 26), (48, -26),
                (0, -52), (0, 52), (-74, -22), (74, 22), (-74, 22), (74, -22),
            ]
            if op.orientation == "H"
            else [
                (-74, 0), (74, 0), (-74, -24), (74, -24), (-74, 24), (74, 24),
                (0, -32), (0, 32), (-102, 0), (102, 0), (0, -56), (0, 56),
            ]
        )
        _draw_pill_badge(
            canvas,
            placer,
            cx,
            cy,
            lbl,
            border_bgr=col,
            font_scale=0.45,
            offsets=offsets,
        )

    return canvas


def render_task4_widths_image(
    image_rgb: np.ndarray,
    walls: List[DetectedWall],
    widths: List[OpeningWidthMeasurement],
    plan_name: str,
) -> np.ndarray:
    """Render Task 4 exact jamb boundary ticks, dimension arrows, and opening widths in mm."""
    canvas = _prepare_faded_base(image_rgb, fade_to_white=0.56)
    overlay = canvas.copy()
    h, w = canvas.shape[:2]

    for wl in walls:
        x1, y1, x2, y2 = wl.bbox_px
        cv2.rectangle(overlay, (x1, y1), (x2, y2), wl.color_bgr, -1)
    cv2.addWeighted(overlay, 0.32, canvas, 0.68, 0, canvas)

    door_bgr = (0, 110, 235)
    win_bgr = (210, 65, 10)

    placer = LabelCollisionPlacer(w, h, base_rgb=image_rgb)
    legend_rows = [
        (door_bgr, "Door Jamb Span & Opening Width (mm)"),
        (win_bgr, "Window/Vent Jamb Span & Width (mm)"),
    ]
    leg_box = _draw_legend_card(
        canvas, f"{plan_name} - Task 4: Opening Widths (mm)", legend_rows, "top_right", base_rgb=image_rgb
    )
    placer.occupied.append(leg_box)

    # First draw all jamb boundary ticks & arrows and register arrow corridors as soft-avoid
    for wm in widths:
        col = door_bgr if wm.opening_type == "Door" else win_bgr
        p1 = (int(round(wm.jamb_p1_px[0])), int(round(wm.jamb_p1_px[1])))
        p2 = (int(round(wm.jamb_p2_px[0])), int(round(wm.jamb_p2_px[1])))

        tick = 11
        if wm.orientation == "H":
            cv2.line(canvas, (p1[0], p1[1] - tick), (p1[0], p1[1] + tick), (15, 15, 15), 2, cv2.LINE_AA)
            cv2.line(canvas, (p2[0], p2[1] - tick), (p2[0], p2[1] + tick), (15, 15, 15), 2, cv2.LINE_AA)
        else:
            cv2.line(canvas, (p1[0] - tick, p1[1]), (p1[0] + tick, p1[1]), (15, 15, 15), 2, cv2.LINE_AA)
            cv2.line(canvas, (p2[0] - tick, p2[1]), (p2[0] + tick, p2[1]), (15, 15, 15), 2, cv2.LINE_AA)

        cv2.arrowedLine(canvas, p1, p2, col, 2, cv2.LINE_AA, tipLength=0.14)
        cv2.arrowedLine(canvas, p2, p1, col, 2, cv2.LINE_AA, tipLength=0.14)
        placer.add_soft_avoid(
            min(p1[0], p2[0]) - 10,
            min(p1[1], p2[1]) - 10,
            max(p1[0], p2[0]) + 10,
            max(p1[1], p2[1]) + 10,
        )

    for wm in widths:
        col = door_bgr if wm.opening_type == "Door" else win_bgr
        mx = 0.5 * (wm.jamb_p1_px[0] + wm.jamb_p2_px[0])
        my = 0.5 * (wm.jamb_p1_px[1] + wm.jamb_p2_px[1])
        lbl = f"{wm.opening_id}: {wm.opening_width_mm} mm"
        offsets = (
            [
                (0, -26), (0, 26), (-46, -26), (46, 26), (-46, 26), (46, -26),
                (0, -48), (0, 48), (-72, -22), (72, 22), (-72, 22), (72, -22),
            ]
            if wm.orientation == "H"
            else [
                (-66, 0), (66, 0), (-66, -24), (66, -24), (-66, 24), (66, 24),
                (0, -32), (0, 32), (-94, 0), (94, 0), (0, -54), (0, 54),
            ]
        )
        _draw_pill_badge(
            canvas,
            placer,
            mx,
            my,
            lbl,
            border_bgr=col,
            font_scale=0.45,
            offsets=offsets,
        )

    return canvas


def save_annotated_outputs(
    out_dir: Path,
    plan_name: str,
    t1_bgr: np.ndarray,
    t2_bgr: np.ndarray,
    t3_bgr: np.ndarray,
    t4_bgr: np.ndarray,
) -> Dict[str, Path]:
    """Write individual high-res PNGs and a 4-page sheet-margined combined annotated PDF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "task1_png": out_dir / "Task1_Walls_Annotated.png",
        "task2_png": out_dir / "Task2_Grids_Annotated.png",
        "task3_png": out_dir / "Task3_Openings_Annotated.png",
        "task4_png": out_dir / "Task4_Opening_Widths_Annotated.png",
        "combined_pdf": out_dir / f"{plan_name}_All_Tasks_Annotated.pdf",
    }

    for key, img in (
        ("task1_png", t1_bgr),
        ("task2_png", t2_bgr),
        ("task3_png", t3_bgr),
        ("task4_png", t4_bgr),
    ):
        ok, buf = cv2.imencode(".png", img)
        if ok:
            paths[key].write_bytes(buf.tobytes())

    # Assemble 4-page annotated PDF via PyMuPDF with clean 18pt white sheet margin
    # so no PDF viewer, browser frame, or printer bleed ever clips top/right legend edges
    sheet_margin_pt = 18.0
    pdf_doc = fitz.open()
    for key in ("task1_png", "task2_png", "task3_png", "task4_png"):
        png_bytes = paths[key].read_bytes()
        img_doc = fitz.open(stream=png_bytes, filetype="png")
        rect = img_doc[0].rect
        pw, ph = rect.width / 5.0, rect.height / 5.0
        page = pdf_doc.new_page(width=pw + 2.0 * sheet_margin_pt, height=ph + 2.0 * sheet_margin_pt)
        page.insert_image(
            fitz.Rect(sheet_margin_pt, sheet_margin_pt, pw + sheet_margin_pt, ph + sheet_margin_pt),
            stream=png_bytes,
        )
        img_doc.close()

    pdf_doc.save(str(paths["combined_pdf"]), deflate=True)
    pdf_doc.close()
    return paths
