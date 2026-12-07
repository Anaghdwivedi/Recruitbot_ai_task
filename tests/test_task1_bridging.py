"""Synthetic geometric invariant test verifying Task 1 mandatory opening-bridging rule:
'If a wall is 5,000 mm long and contains a 900 mm door opening, the reported wall length
should remain 5,000 mm, not 4,100 mm.'
"""

import cv2
import numpy as np

from src.cv.classical_features import extract_structural_pixel_maps
from src.ocr.rapid_ocr_engine import OCRTextItem
from src.tasks.task1_walls import detect_walls_task1
from src.tasks.task3_openings import detect_doors_and_windows_task3
from src.tasks.task4_widths import measure_opening_widths_task4


def test_5000mm_wall_with_900mm_door_reports_5000mm() -> None:
    """Draw a synthetic 5,000 mm wall (250 mm thick) with a 900 mm door at 10 mm/px."""
    mm_per_px = 10.0  # 1 px = 10 mm -> 5,000 mm = 500 px, 900 mm = 90 px, 250 mm = 25 px
    img = np.full((420, 760, 3), 255, dtype=np.uint8)

    x_start, x_end = 130, 630   # 500 px = 5,000 mm
    y_top, y_bot = 190, 215     # 25 px = 250 mm
    door_x0, door_x1 = 330, 420 # 90 px = 900 mm

    wall_col = (235, 10, 10)  # RGB red wall stroke
    door_col = (184, 138, 0)  # RGB ochre door leaf + swing arc

    # Left wall sub-segment [130..330] (2,000 mm)
    cv2.line(img, (x_start, y_top), (door_x0, y_top), wall_col, 2)
    cv2.line(img, (x_start, y_bot), (door_x0, y_bot), wall_col, 2)
    cv2.line(img, (x_start, y_top), (x_start, y_bot), wall_col, 2)
    cv2.line(img, (door_x0, y_top), (door_x0, y_bot), wall_col, 2)

    # Right wall sub-segment [420..630] (2,100 mm)
    cv2.line(img, (door_x1, y_top), (x_end, y_top), wall_col, 2)
    cv2.line(img, (door_x1, y_bot), (x_end, y_bot), wall_col, 2)
    cv2.line(img, (door_x1, y_top), (door_x1, y_bot), wall_col, 2)
    cv2.line(img, (x_end, y_top), (x_end, y_bot), wall_col, 2)

    # 900 mm Door leaf + 90-degree swing arc at [330..420]
    w_op = door_x1 - door_x0
    cv2.line(img, (door_x0, y_bot), (door_x0, y_bot + w_op), door_col, 2)
    cv2.ellipse(img, (door_x0, y_bot), (w_op, w_op), 0, 0, 90, door_col, 2)

    ocr_items = [
        OCRTextItem(
            text="D1",
            confidence=0.98,
            bbox=(365.0, 220.0, 390.0, 240.0),
            quad=[(365.0, 220.0), (390.0, 220.0), (390.0, 240.0), (365.0, 240.0)],
        )
    ]

    struct = extract_structural_pixel_maps(img, mm_per_px=mm_per_px, dl_pred=None)
    # Force colour-CAD mode even on small single-wall canvas
    walls = detect_walls_task1(struct, ocr_items=ocr_items, mm_per_px=mm_per_px)

    assert len(walls) == 1, f"Expected 1 continuous bridged wall, got {len(walls)}"
    wl = walls[0]
    assert wl.thickness_mm == 250
    # Total length MUST be ~5,000 mm (within +/- 35 mm pixel stroke cap tolerance), NOT 4,100 mm!
    assert abs(wl.total_length_mm - 5000.0) <= 40.0, f"Expected ~5000 mm, got {wl.total_length_mm}"

    openings = detect_doors_and_windows_task3(img, struct, walls, ocr_items, mm_per_px=mm_per_px)
    widths = measure_opening_widths_task4(img, struct, openings, mm_per_px=mm_per_px)
    assert len(widths) == 1
    assert widths[0].opening_type == "Door"
    assert widths[0].wall_thickness_mm == 250
    assert abs(widths[0].opening_width_mm - 900) <= 25


def test_no_walls_cross_open_2400mm_corridor_in_floorplan1() -> None:
    """Ensure vertical bedroom partitions (Grids B..G) terminate cleanly at the corridor walls
    and NEVER bridge across the open '2400 MM WIDE CORRIDOR' interior, while preserving the
    genuine corridor partition + double-leaf door D1 (1500 mm) on Grid H.
    """
    import json
    from src.config import OUTPUTS_DIR

    jpath = OUTPUTS_DIR / "FloorPlan1" / "analysis_result.json"
    if not jpath.exists():
        return
    data = json.loads(jpath.read_text(encoding="utf-8"))

    # At 360 DPI, Grid 2 corridor top wall is near y ~ 1250 px and Grid 3 bottom wall is near y ~ 1530 px;
    # Grids B through G span x in [950 .. 3050] px (open hallway), whereas Grid H at x ~ 3262 px
    # has the real D1 (1500 mm) corridor double-door partition.
    corridor_mid_y = 1390.0
    offending = []
    grid_h_partition_preserved = False
    for w in data["walls"]:
        if w["orientation"] != "V":
            continue
        x1, y1, x2, y2 = w["bbox_px"]
        xc = 0.5 * (x1 + x2)
        if y1 < (corridor_mid_y - 35.0) and y2 > (corridor_mid_y + 35.0):
            if 950.0 <= xc <= 3050.0:
                offending.append(w["wall_id"])
            elif 3180.0 <= xc <= 3340.0:
                grid_h_partition_preserved = True

    assert not offending, f"Found vertical wall(s) falsely crossing open 2400mm corridor: {offending}"
    assert grid_h_partition_preserved, "Expected real corridor double-door partition on Grid H (~x=3262) to remain intact"

