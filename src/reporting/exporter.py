"""Stage 7 Structured CSV, Styled Multi-Sheet Excel (.xlsx), and JSON Report Exporter."""

import json
from pathlib import Path
from typing import Dict, List

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd

from src.calibration.scale_calibrator import ScaleCalibrationResult
from src.cv.symbol_detectors import DetectedGridLine
from src.tasks.task1_walls import DetectedWall
from src.tasks.task2_grids import Task2GridSummary
from src.tasks.task3_openings import DetectedOpening
from src.tasks.task4_widths import OpeningWidthMeasurement

_THICK_NAME_MAP = {
    75: "Orange",
    100: "Deep Orange",
    115: "Red",
    125: "Red",
    150: "Blue",
    200: "Purple",
    230: "Green",
    250: "Green",
    300: "Teal",
}


def _style_worksheet(ws, header_hex: str = "1F4E78") -> None:
    header_fill = PatternFill(start_color=header_hex, end_color=header_hex, fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)
    thin = Side(border_style="thin", color="D0D7DE")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    zebra_fill = PatternFill(start_color="F6F8FA", end_color="F6F8FA", fill_type="solid")
    total_fill = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")

    for row_idx, row in enumerate(ws.iter_rows(), start=1):
        first_val = str(row[0].value or "")
        is_total_row = first_val.startswith("TOTAL") or first_val.startswith("SUBTOTAL")
        for cell in row:
            cell.border = border
            if row_idx == 1:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            else:
                if is_total_row:
                    cell.fill = total_fill
                    cell.font = Font(bold=True, size=10.5)
                elif row_idx % 2 == 1:
                    cell.fill = zebra_fill
                cell.alignment = Alignment(
                    horizontal="right" if isinstance(cell.value, (int, float)) else "left",
                    vertical="center",
                )

    ws.freeze_panes = "A2"
    for col_idx, col_cells in enumerate(ws.columns, start=1):
        max_len = max((len(str(c.value or "")) for c in col_cells), default=10)
        ws.column_dimensions[get_column_letter(col_idx)].width = min(48, max(13, max_len + 4))


def export_tabular_and_json_reports(
    out_dir: Path,
    plan_name: str,
    width_px: int,
    height_px: int,
    dpi: int,
    scale_cal: ScaleCalibrationResult,
    walls: List[DetectedWall],
    grid_lines: List[DetectedGridLine],
    grid_summary: Task2GridSummary,
    openings: List[DetectedOpening],
    widths: List[OpeningWidthMeasurement],
) -> Dict[str, Path]:
    """Export Task 1-4 CSVs, styled Excel workbook (.xlsx), and interactive Studio JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # 1. Build DataFrames for Tasks 1, 2, 3, and 4
    # -------------------------------------------------------------------------
    t1_records = []
    for wl in walls:
        t1_records.append(
            {
                "Wall ID": wl.wall_id,
                "Orientation": "Horizontal" if wl.orientation == "H" else "Vertical",
                "Wall Thickness (mm)": wl.thickness_mm,
                "Measured Thickness (mm)": wl.measured_thickness_mm,
                "Colour": f"{_THICK_NAME_MAP.get(wl.thickness_mm, 'Custom')} ({wl.color_hex})",
                "Total Wall Length Including Openings (mm)": round(wl.total_length_mm, 1),
                "Solid Wall Length (mm)": round(wl.solid_length_mm, 1),
                "Hosted Openings Span (mm)": round(wl.openings_length_mm, 1),
                "Hosted Opening IDs": ", ".join(wl.hosted_opening_ids) if wl.hosted_opening_ids else "-",
                "Grid Line": grid_summary.wall_to_grid_map.get(wl.wall_id, "-"),
            }
        )
    df_t1 = pd.DataFrame(t1_records)

    # Task 2: Separate Numbered & Alphabetical sections + clean subtotals
    t2_num_records = []
    for r in grid_summary.numbered_rows:
        t2_num_records.append(
            {
                "Grid Line": r.grid_id,
                "Grid Category": "Numbered",
                "Orientation": "Horizontal" if r.orientation == "H" else "Vertical",
                "Wall Segment Count": r.wall_segment_count,
                "Wall IDs": ", ".join(r.wall_ids) if r.wall_ids else "-",
                "Individual Segment Lengths (mm)": " + ".join(f"{v:.0f}" for v in r.individual_lengths_mm) if r.individual_lengths_mm else "0",
                "Total Wall Length (mm)": round(r.total_wall_length_mm, 1),
            }
        )
    t2_num_records.append(
        {
            "Grid Line": "SUBTOTAL (Numbered Grid Lines)",
            "Grid Category": "Numbered",
            "Orientation": "-",
            "Wall Segment Count": sum(r.wall_segment_count for r in grid_summary.numbered_rows),
            "Wall IDs": "-",
            "Individual Segment Lengths (mm)": "-",
            "Total Wall Length (mm)": round(grid_summary.numbered_total_mm, 1),
        }
    )

    t2_alp_records = []
    for r in grid_summary.alphabetical_rows:
        t2_alp_records.append(
            {
                "Grid Line": r.grid_id,
                "Grid Category": "Alphabetical",
                "Orientation": "Horizontal" if r.orientation == "H" else "Vertical",
                "Wall Segment Count": r.wall_segment_count,
                "Wall IDs": ", ".join(r.wall_ids) if r.wall_ids else "-",
                "Individual Segment Lengths (mm)": " + ".join(f"{v:.0f}" for v in r.individual_lengths_mm) if r.individual_lengths_mm else "0",
                "Total Wall Length (mm)": round(r.total_wall_length_mm, 1),
            }
        )
    t2_alp_records.append(
        {
            "Grid Line": "SUBTOTAL (Alphabetical Grid Lines)",
            "Grid Category": "Alphabetical",
            "Orientation": "-",
            "Wall Segment Count": sum(r.wall_segment_count for r in grid_summary.alphabetical_rows),
            "Wall IDs": "-",
            "Individual Segment Lengths (mm)": "-",
            "Total Wall Length (mm)": round(grid_summary.alphabetical_total_mm, 1),
        }
    )

    t2_separator = [
        {
            "Grid Line": "---",
            "Grid Category": "---",
            "Orientation": "---",
            "Wall Segment Count": "",
            "Wall IDs": "---",
            "Individual Segment Lengths (mm)": "---",
            "Total Wall Length (mm)": "",
        }
    ]
    t2_combined = (
        t2_num_records
        + t2_separator
        + t2_alp_records
        + t2_separator
        + [
            {
                "Grid Line": "TOTAL (All Grid Lines Combined)",
                "Grid Category": "All",
                "Orientation": "-",
                "Wall Segment Count": sum(
                    r.wall_segment_count for r in (grid_summary.numbered_rows + grid_summary.alphabetical_rows)
                ),
                "Wall IDs": "-",
                "Individual Segment Lengths (mm)": "-",
                "Total Wall Length (mm)": round(grid_summary.grand_total_mm, 1),
            }
        ]
    )
    df_t2 = pd.DataFrame(t2_combined)
    df_t2_num = pd.DataFrame(t2_num_records)
    df_t2_alp = pd.DataFrame(t2_alp_records)

    # Task 1 Thickness Class Summary (explicitly tabulating 125 / 150 / 200 / 250 mm etc.)
    t1_class_rows = []
    for t_mm in sorted({w.thickness_mm for w in walls}):
        w_grp = [w for w in walls if w.thickness_mm == t_mm]
        c_hex = w_grp[0].color_hex
        t1_class_rows.append(
            {
                "Wall Thickness Class (mm)": t_mm,
                "Colour": f"{_THICK_NAME_MAP.get(t_mm, 'Custom')} ({c_hex})",
                "Segment Count": len(w_grp),
                "Solid Wall Length (mm)": round(sum(w.solid_length_mm for w in w_grp), 1),
                "Hosted Openings Span (mm)": round(sum(w.openings_length_mm for w in w_grp), 1),
                "Total Wall Length Including Openings (mm)": round(sum(w.total_length_mm for w in w_grp), 1),
            }
        )
    df_t1_classes = pd.DataFrame(t1_class_rows)

    # Task 3: Door & Window Association with Wall Thickness
    t3_records = []
    for op in openings:
        t3_records.append(
            {
                "Opening ID": op.opening_id,
                "Type": op.opening_type,
                "Wall Thickness": f"{op.wall_thickness_mm} mm",
                "Wall Thickness (mm)": op.wall_thickness_mm,
                "Associated Wall ID": op.host_wall_id,
                "Drawing Schedule Tag": op.subtype_tag if op.subtype_tag else "-",
                "Confidence": round(op.confidence, 3),
            }
        )
    df_t3 = pd.DataFrame(t3_records)

    # Task 4: Door & Window Opening Width Detection
    t4_records = []
    for wm in widths:
        t4_records.append(
            {
                "Opening ID": wm.opening_id,
                "Type": wm.opening_type,
                "Opening Width (mm)": wm.opening_width_mm,
                "Opening Width Formatted": f"{wm.opening_width_mm:,} mm",
                "Raw Sub-Pixel Width (mm)": wm.raw_width_mm,
                "Drawing Schedule Tag": wm.subtype_tag if wm.subtype_tag else "-",
                "Associated Wall ID": wm.host_wall_id,
                "Wall Thickness (mm)": wm.wall_thickness_mm,
            }
        )
    df_t4 = pd.DataFrame(t4_records)

    # -------------------------------------------------------------------------
    # 2. Save Individual CSV Deliverables
    # -------------------------------------------------------------------------
    paths = {
        "task1_csv": out_dir / "Task1_Wall_Measurements.csv",
        "task1_classes_csv": out_dir / "Task1_Thickness_Class_Summary.csv",
        "task2_csv": out_dir / "Task2_Grid_Wall_Lengths.csv",
        "task2_num_csv": out_dir / "Task2_Numbered_Grids.csv",
        "task2_alp_csv": out_dir / "Task2_Alphabetical_Grids.csv",
        "task3_csv": out_dir / "Task3_Door_Window_Wall_Association.csv",
        "task4_csv": out_dir / "Task4_Door_Window_Opening_Widths.csv",
        "excel_report": out_dir / f"{plan_name}_Complete_Report.xlsx",
        "studio_json": out_dir / "analysis_result.json",
    }
    df_t1.to_csv(paths["task1_csv"], index=False, encoding="utf-8-sig")
    df_t1_classes.to_csv(paths["task1_classes_csv"], index=False, encoding="utf-8-sig")
    df_t2.to_csv(paths["task2_csv"], index=False, encoding="utf-8-sig")
    df_t2_num.to_csv(paths["task2_num_csv"], index=False, encoding="utf-8-sig")
    df_t2_alp.to_csv(paths["task2_alp_csv"], index=False, encoding="utf-8-sig")
    df_t3.to_csv(paths["task3_csv"], index=False, encoding="utf-8-sig")
    df_t4.to_csv(paths["task4_csv"], index=False, encoding="utf-8-sig")

    # -------------------------------------------------------------------------
    # 3. Build Multi-Sheet Styled Excel Workbook (.xlsx)
    # -------------------------------------------------------------------------
    wb = Workbook()
    ws_ov = wb.active
    ws_ov.title = "Executive_Overview"
    overview_rows = [
        ["Metric", "Value"],
        ["Floor Plan Name", plan_name],
        ["Raster Resolution (px)", f"{width_px} x {height_px} @ {dpi} DPI"],
        ["Calibrated Scale (mm/px)", round(scale_cal.mm_per_px, 5)],
        ["Effective Plotted Scale", f"1 : {scale_cal.effective_scale_ratio:.1f}"],
        ["Calibration RANSAC Inliers", f"{scale_cal.inlier_count} / {scale_cal.total_candidates} (std {scale_cal.inlier_std_pct:.2f}%)"],
        ["Detected Continuous Walls (Task 1)", len(walls)],
        ["Total Cumulative Wall Length (mm)", round(sum(w.total_length_mm for w in walls), 1)],
        ["Numbered Grid Lines Total Wall Length (mm)", round(grid_summary.numbered_total_mm, 1)],
        ["Alphabetical Grid Lines Total Wall Length (mm)", round(grid_summary.alphabetical_total_mm, 1)],
        ["Combined Grid Lines Wall Sum (mm)", round(grid_summary.grand_total_mm, 1)],
        ["Detected Doors (Task 3 & 4)", sum(1 for o in openings if o.opening_type == "Door")],
        ["Detected Windows & Ventilators (Task 3 & 4)", sum(1 for o in openings if o.opening_type == "Window")],
    ]
    for r in overview_rows:
        ws_ov.append(r)
    _style_worksheet(ws_ov, header_hex="1B365D")

    def _add_df_sheet(title: str, df: pd.DataFrame, header_color: str) -> None:
        ws = wb.create_sheet(title=title)
        if df.empty:
            ws.append(["No records detected"])
            return
        ws.append(list(df.columns))
        for row_vals in df.itertuples(index=False, name=None):
            ws.append(list(row_vals))
        _style_worksheet(ws, header_hex=header_color)

    _add_df_sheet("Task1_Walls", df_t1, "B71C1C")
    _add_df_sheet("Task1_Thickness_Classes", df_t1_classes, "6A1B9A")
    _add_df_sheet("Task2_Numbered_Grids", df_t2_num, "0D47A1")
    _add_df_sheet("Task2_Alphabetical_Grids", df_t2_alp, "4A148C")
    _add_df_sheet("Task2_All_Grids", df_t2, "1F4E78")
    _add_df_sheet("Task3_Door_Window_Wall", df_t3, "E65100")
    _add_df_sheet("Task4_Opening_Widths", df_t4, "1B5E20")

    wb.save(str(paths["excel_report"]))

    # -------------------------------------------------------------------------
    # 4. Export Interactive Studio JSON Geometry Payload
    # -------------------------------------------------------------------------
    payload = {
        "plan_name": plan_name,
        "image_width_px": width_px,
        "image_height_px": height_px,
        "dpi": dpi,
        "calibration": {
            "mm_per_px": round(scale_cal.mm_per_px, 6),
            "effective_scale_ratio": round(scale_cal.effective_scale_ratio, 2),
            "confidence": round(scale_cal.confidence, 4),
            "inlier_count": scale_cal.inlier_count,
            "inlier_std_pct": round(scale_cal.inlier_std_pct, 3),
        },
        "summary": {
            "wall_count": len(walls),
            "total_wall_length_mm": round(sum(w.total_length_mm for w in walls), 1),
            "thickness_breakdown": {
                f"{t} mm": sum(1 for w in walls if w.thickness_mm == t)
                for t in sorted({w.thickness_mm for w in walls})
            },
            "numbered_grids_count": len(grid_summary.numbered_rows),
            "numbered_grids_total_mm": round(grid_summary.numbered_total_mm, 1),
            "alphabetical_grids_count": len(grid_summary.alphabetical_rows),
            "alphabetical_grids_total_mm": round(grid_summary.alphabetical_total_mm, 1),
            "doors_count": sum(1 for o in openings if o.opening_type == "Door"),
            "windows_count": sum(1 for o in openings if o.opening_type == "Window"),
        },
        "walls": [
            {
                "wall_id": w.wall_id,
                "orientation": w.orientation,
                "thickness_mm": w.thickness_mm,
                "measured_thickness_mm": w.measured_thickness_mm,
                "total_length_mm": w.total_length_mm,
                "solid_length_mm": w.solid_length_mm,
                "openings_length_mm": w.openings_length_mm,
                "color_hex": w.color_hex,
                "bbox_px": list(w.bbox_px),
                "grid_line": grid_summary.wall_to_grid_map.get(w.wall_id, ""),
                "hosted_openings": w.hosted_opening_ids,
            }
            for w in walls
        ],
        "grids": [
            {
                "grid_id": r.grid_id,
                "category": r.category,
                "orientation": r.orientation,
                "coord_px": round(r.coord_px, 2),
                "wall_segment_count": r.wall_segment_count,
                "wall_ids": r.wall_ids,
                "total_wall_length_mm": r.total_wall_length_mm,
            }
            for r in (grid_summary.numbered_rows + grid_summary.alphabetical_rows)
        ],
        "openings": [
            {
                "opening_id": wm.opening_id,
                "type": wm.opening_type,
                "subtype_tag": wm.subtype_tag,
                "host_wall_id": wm.host_wall_id,
                "wall_thickness_mm": wm.wall_thickness_mm,
                "opening_width_mm": wm.opening_width_mm,
                "raw_width_mm": wm.raw_width_mm,
                "orientation": wm.orientation,
                "jamb_p1_px": [round(wm.jamb_p1_px[0], 1), round(wm.jamb_p1_px[1], 1)],
                "jamb_p2_px": [round(wm.jamb_p2_px[0], 1), round(wm.jamb_p2_px[1], 1)],
                "bbox_px": list(op.bbox_px),
            }
            for op, wm in zip(openings, widths)
        ],
    }
    paths["studio_json"].write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return paths


def export_executive_comparison_workbook(
    out_path: Path,
    plan_summaries: List[Dict[str, object]],
) -> Path:
    """Create cross-plan Executive Summary workbook comparing all analyzed floor plans."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Cross_Plan_Summary"
    headers = [
        "Floor Plan",
        "Effective Scale",
        "Calibrated mm/px",
        "Total Walls",
        "Total Wall Length (mm)",
        "Numbered Grids Sum (mm)",
        "Alphabetical Grids Sum (mm)",
        "Doors Detected",
        "Windows Detected",
    ]
    ws.append(headers)
    for ps in plan_summaries:
        cal = ps["calibration"]
        s = ps["summary"]
        ws.append(
            [
                ps["plan_name"],
                f"1:{cal['effective_scale_ratio']:.1f}",
                cal["mm_per_px"],
                s["wall_count"],
                s["total_wall_length_mm"],
                s["numbered_grids_total_mm"],
                s["alphabetical_grids_total_mm"],
                s["doors_count"],
                s["windows_count"],
            ]
        )
    _style_worksheet(ws, header_hex="1B365D")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(out_path))
    return out_path
