"""Task 2 Engine: Grid-Wise Wall Length Calculation (Numbered & Alphabetical Grids).

Associates continuous logical walls (whose lengths already include hosted doors & windows)
with parallel grid lines using structural centerline alignment and twin-grid disambiguation,
and computes separate totals for Numbered (1, 2, 3...) and Alphabetical (A, B, C...) grids.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from src.cv.symbol_detectors import DetectedGridLine
from src.tasks.task1_walls import DetectedWall


@dataclass
class GridWallReportRow:
    """Computed wall measurement summary along a single architectural grid line."""

    grid_id: str
    category: str                      # 'numbered' or 'alphabetical'
    orientation: str                   # 'V' or 'H'
    coord_px: float
    wall_segment_count: int
    wall_ids: List[str]
    individual_lengths_mm: List[float]
    total_wall_length_mm: float        # Union-safe total wall length (including openings) in mm


@dataclass
class Task2GridSummary:
    """Complete Task 2 output with separated Numbered & Alphabetical grid reports."""

    numbered_rows: List[GridWallReportRow] = field(default_factory=list)
    alphabetical_rows: List[GridWallReportRow] = field(default_factory=list)
    numbered_total_mm: float = 0.0
    alphabetical_total_mm: float = 0.0
    grand_total_mm: float = 0.0
    wall_to_grid_map: Dict[str, str] = field(default_factory=dict)


def _merge_interval_length_px(intervals: List[Tuple[float, float]]) -> float:
    """Compute non-overlapping 1D union length of intervals [(start, end), ...]."""
    if not intervals:
        return 0.0
    ordered = sorted((min(a, b), max(a, b)) for a, b in intervals if b > a)
    if not ordered:
        return 0.0
    merged: List[List[float]] = [[ordered[0][0], ordered[0][1]]]
    for s, e in ordered[1:]:
        if s <= merged[-1][1] + 1.0:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return float(sum(e - s for s, e in merged))


def compute_grid_wise_wall_lengths_task2(
    grid_lines: List[DetectedGridLine],
    walls: List[DetectedWall],
    mm_per_px: float,
    extra_tol_mm: float = 55.0,
) -> Task2GridSummary:
    """Map parallel walls to their structural grid centerlines and sum lengths per grid."""
    extra_tol_px = extra_tol_mm / mm_per_px

    by_orient: Dict[str, List[DetectedGridLine]] = {"H": [], "V": []}
    for g in grid_lines:
        by_orient[g.orientation].append(g)

    assigned_walls: Dict[str, List[DetectedWall]] = {
        f"{g.orientation}:{g.label}": [] for g in grid_lines
    }
    wall_to_grid: Dict[str, str] = {}

    for wl in walls:
        cands = by_orient.get(wl.orientation, [])
        if not cands:
            continue
        max_offset_px = 0.5 * wl.thickness_px + extra_tol_px
        matching = [g for g in cands if abs(wl.axis_px - g.coord_px) <= max_offset_px]
        if not matching:
            continue
        # Centerline disambiguation resolves 75mm twin grids (e.g., A & B) with zero double-counting
        best_g = min(matching, key=lambda g: abs(wl.axis_px - g.coord_px))
        key = f"{best_g.orientation}:{best_g.label}"
        assigned_walls[key].append(wl)
        wall_to_grid[wl.wall_id] = best_g.label

    numbered_rows: List[GridWallReportRow] = []
    alpha_rows: List[GridWallReportRow] = []

    for g in grid_lines:
        key = f"{g.orientation}:{g.label}"
        w_list = sorted(assigned_walls.get(key, []), key=lambda w: w.start_px)
        w_ids = [w.wall_id for w in w_list]
        indiv_mm = [round(w.total_length_mm, 1) for w in w_list]
        # Union-safe total along the grid line (prevents any sub-pixel junction overlap inflation)
        union_px = _merge_interval_length_px([(w.start_px, w.end_px) for w in w_list])
        total_mm = round(union_px * mm_per_px, 1)

        row = GridWallReportRow(
            grid_id=g.label,
            category=g.category,
            orientation=g.orientation,
            coord_px=g.coord_px,
            wall_segment_count=len(w_list),
            wall_ids=w_ids,
            individual_lengths_mm=indiv_mm,
            total_wall_length_mm=total_mm,
        )
        if g.category == "numbered":
            numbered_rows.append(row)
        else:
            alpha_rows.append(row)

    numbered_rows.sort(key=lambda r: int(r.grid_id) if r.grid_id.isdigit() else 999)
    alpha_rows.sort(key=lambda r: r.grid_id)

    num_sum = round(sum(r.total_wall_length_mm for r in numbered_rows), 1)
    alp_sum = round(sum(r.total_wall_length_mm for r in alphabetical_rows_fix(alpha_rows)), 1)

    return Task2GridSummary(
        numbered_rows=numbered_rows,
        alphabetical_rows=alpha_rows,
        numbered_total_mm=num_sum,
        alphabetical_total_mm=alp_sum,
        grand_total_mm=round(num_sum + alp_sum, 1),
        wall_to_grid_map=wall_to_grid,
    )


def alphabetical_rows_fix(rows: List[GridWallReportRow]) -> List[GridWallReportRow]:
    return rows
