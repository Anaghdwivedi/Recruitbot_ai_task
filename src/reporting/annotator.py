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
    """2D occupancy tracker ensuring callout pill badges never overlap each other."""

    def __init__(self, width: int, height: int):
        self.w = width
        self.h = height
        self.occupied: List[Tuple[int, int, int, int]] = []

    def place(
        self,
        anchor_x: float,
        anchor_y: float,
        box_w: int,
        box_h: int,
        candidates_offsets: List[Tuple[int, int]],
    ) -> Tuple[int, int, bool]:
        """Return top-left (x0, y0) and whether a collision-free slot was found."""
        for dx, dy in candidates_offsets:
            x0 = int(np.clip(round(anchor_x + dx - box_w * 0.5), 6, max(6, self.w - box_w - 6)))
            y0 = int(np.clip(round(anchor_y + dy - box_h * 0.5), 6, max(6, self.h - box_h - 6)))
            x1, y1 = x0 + box_w, y0 + box_h
            pad = 3
            clash = any(
                not (x1 + pad < ox0 or x0 - pad > ox1 or y1 + pad < oy0 or y0 - pad > oy1)
                for ox0, oy0, ox1, oy1 in self.occupied
            )
            if not clash:
                self.occupied.append((x0, y0, x1, y1))
                return x0, y0, True

        # Fallback: place at first offset
        dx, dy = candidates_offsets[0]
        x0 = int(np.clip(round(anchor_x + dx - box_w * 0.5), 6, max(6, self.w - box_w - 6)))
        y0 = int(np.clip(round(anchor_y + dy - box_h * 0.5), 6, max(6, self.h - box_h - 6)))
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
    text_bgr: Tuple[int, int, int] = (20, 20, 20),
    font_scale: float = 0.44,
    thickness: int = 1,
    offsets: List[Tuple[int, int]] | None = None,
    draw_leader: bool = True,
) -> None:
    if offsets is None:
        offsets = [(0, 0), (0, -24), (0, 24), (-36, -18), (36, 18), (-42, 22), (42, -22), (0, -44), (0, 44)]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 6, 5
    bw, bh = tw + 2 * pad_x, th + 2 * pad_y
    x0, y0, _ = placer.place(anchor_x, anchor_y, bw, bh, offsets)
    cx_box, cy_box = x0 + bw * 0.5, y0 + bh * 0.5

    if draw_leader and (abs(cx_box - anchor_x) > bw * 0.45 or abs(cy_box - anchor_y) > bh * 0.45):
        cv2.line(
            canvas_bgr,
            (int(round(anchor_x)), int(round(anchor_y))),
            (int(round(cx_box)), int(round(cy_box))),
            border_bgr,
            1,
            cv2.LINE_AA,
        )
        cv2.circle(canvas_bgr, (int(round(anchor_x)), int(round(anchor_y))), 3, border_bgr, -1, cv2.LINE_AA)

    cv2.rectangle(canvas_bgr, (x0, y0), (x0 + bw, y0 + bh), fill_bgr, -1)
    cv2.rectangle(canvas_bgr, (x0, y0), (x0 + bw, y0 + bh), border_bgr, 1, cv2.LINE_AA)
    cv2.putText(
        canvas_bgr,
        text,
        (x0 + pad_x, y0 + pad_y + th),
        font,
        font_scale,
        text_bgr,
        thickness,
        cv2.LINE_AA,
    )


def _draw_legend_card(
    canvas_bgr: np.ndarray,
    title: str,
    rows: List[Tuple[Tuple[int, int, int], str]],
    corner: str = "top_right",
) -> Tuple[int, int, int, int]:
    """Draw clean semi-opaque legend card and return its bounding box."""
    h, w = canvas_bgr.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    title_scale = 0.58
    row_scale = 0.48
    pad = 14
    line_h = 26

    max_tw = cv2.getTextSize(title, font, title_scale, 2)[0][0]
    for _, txt in rows:
        tw = cv2.getTextSize(txt, font, row_scale, 1)[0][0] + 32
        max_tw = max(max_tw, tw)

    card_w = max_tw + 2 * pad + 10
    card_h = pad * 2 + 30 + len(rows) * line_h
    if corner == "top_right":
        x0, y0 = max(10, w - card_w - 18), 18
    else:
        x0, y0 = 18, 18
    x1, y1 = min(w - 10, x0 + card_w), min(h - 10, y0 + card_h)

    sub = canvas_bgr[y0:y1, x0:x1].astype(np.float32)
    canvas_bgr[y0:y1, x0:x1] = np.clip(sub * 0.12 + 252.0 * 0.88, 0, 255).astype(np.uint8)
    cv2.rectangle(canvas_bgr, (x0, y0), (x1, y1), (45, 45, 45), 2, cv2.LINE_AA)
    cv2.putText(canvas_bgr, title, (x0 + pad, y0 + pad + 16), font, title_scale, (15, 15, 15), 2, cv2.LINE_AA)
    cv2.line(canvas_bgr, (x0 + pad, y0 + pad + 24), (x1 - pad, y0 + pad + 24), (180, 180, 180), 1)

    for idx, (col_bgr, txt) in enumerate(rows):
        ry = y0 + pad + 44 + idx * line_h
        cv2.rectangle(canvas_bgr, (x0 + pad, ry - 13), (x0 + pad + 22, ry + 3), col_bgr, -1)
        cv2.rectangle(canvas_bgr, (x0 + pad, ry - 13), (x0 + pad + 22, ry + 3), (30, 30, 30), 1)
        cv2.putText(canvas_bgr, txt, (x0 + pad + 30, ry), font, row_scale, (25, 25, 25), 1, cv2.LINE_AA)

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
    leg_box = _draw_legend_card(canvas, f"{plan_name} - Task 1: Wall Thickness & Length", legend_rows, "top_right")

    placer = LabelCollisionPlacer(w, h)
    placer.occupied.append(leg_box)

    # Place ID + Length (mm) badge on walls (longest walls first so major walls get prime slots)
    for wl in sorted(walls, key=lambda x: x.total_length_mm, reverse=True):
        mx = 0.5 * (wl.p1_px[0] + wl.p2_px[0])
        my = 0.5 * (wl.p1_px[1] + wl.p2_px[1])
        lbl = f"{wl.wall_id}: {int(round(wl.total_length_mm))}mm"
        offsets = (
            [(0, -16), (0, 16), (-35, -26), (35, 26), (0, -34), (0, 34)]
            if wl.orientation == "H"
            else [(26, 0), (-26, 0), (38, -20), (-38, 20), (48, 0), (-48, 0)]
        )
        _draw_pill_badge(
            canvas,
            placer,
            mx,
            my,
            lbl,
            border_bgr=wl.color_bgr,
            font_scale=0.40,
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

    placer = LabelCollisionPlacer(w, h)
    legend_rows = [
        (num_col, f"Numbered Grids ({len(grid_summary.numbered_rows)}): {int(round(grid_summary.numbered_total_mm)):,} mm"),
        (alp_col, f"Alphabetical Grids ({len(grid_summary.alphabetical_rows)}): {int(round(grid_summary.alphabetical_total_mm)):,} mm"),
        ((40, 130, 40), f"Combined Grid Wall Sum: {int(round(grid_summary.grand_total_mm)):,} mm"),
    ]
    leg_box = _draw_legend_card(canvas, f"{plan_name} - Task 2: Grid-Wise Wall Lengths", legend_rows, "top_right")
    placer.occupied.append(leg_box)

    for g in grid_lines:
        g_col = num_col if g.category == "numbered" else alp_col
        c_int = int(round(g.coord_px))
        s0, s1 = int(round(g.span_start_px)), int(round(g.span_end_px))
        if g.orientation == "V":
            cv2.line(canvas, (c_int, max(10, s0 - 45)), (c_int, min(h - 10, s1 + 45)), g_col, 2, cv2.LINE_AA)
            anchor = (float(c_int), float(max(32, s0 - 28)))
        else:
            cv2.line(canvas, (max(10, s0 - 45), c_int), (min(w - 10, s1 + 45), c_int), g_col, 2, cv2.LINE_AA)
            anchor = (float(max(65, s0 - 32)), float(c_int))

        for b in g.bubbles:
            cv2.circle(canvas, (int(round(b.cx)), int(round(b.cy))), int(round(b.radius)), g_col, 2, cv2.LINE_AA)

        tot_mm = totals_lookup.get((g.category, g.label), 0.0)
        badge_txt = f"Grid {g.label}: {int(round(tot_mm)):,} mm"
        _draw_pill_badge(
            canvas,
            placer,
            anchor[0],
            anchor[1],
            badge_txt,
            border_bgr=g_col,
            fill_bgr=(248, 250, 255),
            font_scale=0.43,
            offsets=[(0, 0), (0, -26), (0, 26), (48, -18), (-48, 18), (0, -50), (0, 50)],
        )

    return canvas


def render_task3_openings_image(
    image_rgb: np.ndarray,
    walls: List[DetectedWall],
    openings: List[DetectedOpening],
    plan_name: str,
) -> np.ndarray:
    """Render Task 3 detected Doors & Windows with unique IDs and associated wall thickness."""
    canvas = _prepare_faded_base(image_rgb, fade_to_white=0.52)
    overlay = canvas.copy()
    h, w = canvas.shape[:2]

    for wl in walls:
        x1, y1, x2, y2 = wl.bbox_px
        cv2.rectangle(overlay, (x1, y1), (x2, y2), wl.color_bgr, -1)
    cv2.addWeighted(overlay, 0.36, canvas, 0.64, 0, canvas)

    door_bgr = (0, 120, 245)   # Crisp Amber-Orange in BGR
    win_bgr = (215, 75, 15)    # Royal Blue in BGR

    n_doors = sum(1 for o in openings if o.opening_type == "Door")
    n_wins = sum(1 for o in openings if o.opening_type == "Window")
    legend_rows = [
        (door_bgr, f"Detected Doors (D1..D{n_doors}): {n_doors}"),
        (win_bgr, f"Detected Windows/Vents (W1..W{n_wins}): {n_wins}"),
        ((53, 57, 229), "125 mm Host Wall"),
        ((61, 138, 27), "230 / 250 mm Host Wall"),
    ]
    placer = LabelCollisionPlacer(w, h)
    leg_box = _draw_legend_card(canvas, f"{plan_name} - Task 3: Door & Window Wall Mapping", legend_rows, "top_right")
    placer.occupied.append(leg_box)

    for op in openings:
        col = door_bgr if op.opening_type == "Door" else win_bgr
        x1, y1, x2, y2 = op.bbox_px
        cv2.rectangle(canvas, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), col, 3, cv2.LINE_AA)
        cx, cy = op.center_px
        tag_note = f"({op.subtype_tag}) " if op.subtype_tag and op.subtype_tag != op.opening_id else ""
        lbl = f"{op.opening_id} {tag_note}-> {op.wall_thickness_mm}mm"
        _draw_pill_badge(
            canvas,
            placer,
            cx,
            cy,
            lbl,
            border_bgr=col,
            font_scale=0.41,
            offsets=[(0, -24), (0, 24), (-44, -20), (44, 20), (-44, 22), (44, -22), (0, -46), (0, 46)],
        )

    return canvas


def render_task4_widths_image(
    image_rgb: np.ndarray,
    walls: List[DetectedWall],
    widths: List[OpeningWidthMeasurement],
    plan_name: str,
) -> np.ndarray:
    """Render Task 4 exact jamb boundary ticks, dimension arrows, and opening widths in mm."""
    canvas = _prepare_faded_base(image_rgb, fade_to_white=0.52)
    overlay = canvas.copy()
    h, w = canvas.shape[:2]

    for wl in walls:
        x1, y1, x2, y2 = wl.bbox_px
        cv2.rectangle(overlay, (x1, y1), (x2, y2), wl.color_bgr, -1)
    cv2.addWeighted(overlay, 0.32, canvas, 0.68, 0, canvas)

    door_bgr = (0, 110, 235)
    win_bgr = (210, 65, 10)

    placer = LabelCollisionPlacer(w, h)
    legend_rows = [
        (door_bgr, "Door Jamb Span & Opening Width (mm)"),
        (win_bgr, "Window/Vent Jamb Span & Width (mm)"),
    ]
    leg_box = _draw_legend_card(canvas, f"{plan_name} - Task 4: Opening Widths (mm)", legend_rows, "top_right")
    placer.occupied.append(leg_box)

    for wm in widths:
        col = door_bgr if wm.opening_type == "Door" else win_bgr
        p1 = (int(round(wm.jamb_p1_px[0])), int(round(wm.jamb_p1_px[1])))
        p2 = (int(round(wm.jamb_p2_px[0])), int(round(wm.jamb_p2_px[1])))

        # Draw perpendicular jamb ticks + double-headed opening span arrow
        tick = 11
        if wm.orientation == "H":
            cv2.line(canvas, (p1[0], p1[1] - tick), (p1[0], p1[1] + tick), (15, 15, 15), 2, cv2.LINE_AA)
            cv2.line(canvas, (p2[0], p2[1] - tick), (p2[0], p2[1] + tick), (15, 15, 15), 2, cv2.LINE_AA)
        else:
            cv2.line(canvas, (p1[0] - tick, p1[1]), (p1[0] + tick, p1[1]), (15, 15, 15), 2, cv2.LINE_AA)
            cv2.line(canvas, (p2[0] - tick, p2[1]), (p2[0] + tick, p2[1]), (15, 15, 15), 2, cv2.LINE_AA)

        cv2.arrowedLine(canvas, p1, p2, col, 2, cv2.LINE_AA, tipLength=0.14)
        cv2.arrowedLine(canvas, p2, p1, col, 2, cv2.LINE_AA, tipLength=0.14)

        mx = 0.5 * (wm.jamb_p1_px[0] + wm.jamb_p2_px[0])
        my = 0.5 * (wm.jamb_p1_px[1] + wm.jamb_p2_px[1])
        lbl = f"{wm.opening_id}: {wm.opening_width_mm} mm"
        _draw_pill_badge(
            canvas,
            placer,
            mx,
            my,
            lbl,
            border_bgr=col,
            font_scale=0.41,
            offsets=[(0, -24), (0, 24), (42, -18), (-42, 18), (42, 20), (-42, -20), (0, -46), (0, 46)],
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
    """Write individual high-res PNGs and a 4-page combined annotated PDF."""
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

    # Assemble 4-page annotated PDF via PyMuPDF
    pdf_doc = fitz.open()
    for key in ("task1_png", "task2_png", "task3_png", "task4_png"):
        png_bytes = paths[key].read_bytes()
        img_doc = fitz.open(stream=png_bytes, filetype="png")
        rect = img_doc[0].rect
        # Scale PDF page points back to clean architectural sheet size (e.g. / 5.0 for 360 DPI)
        pw, ph = rect.width / 5.0, rect.height / 5.0
        page = pdf_doc.new_page(width=pw, height=ph)
        page.insert_image(fitz.Rect(0, 0, pw, ph), stream=png_bytes)
        img_doc.close()

    pdf_doc.save(str(paths["combined_pdf"]), deflate=True)
    pdf_doc.close()
    return paths
