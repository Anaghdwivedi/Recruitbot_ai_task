"""CLI Runner for Architectural Wall Detection, Grid Measurement & Opening Analysis.

Runs the exact same unified pure-CV pipeline across FloorPlan1.pdf, FloorPlan2.pdf,
or any list of PDF / PNG / JPG floor plan files.
"""

import argparse
from pathlib import Path

from src.config import OUTPUTS_DIR, PROJECT_ROOT, PipelineConfig
from src.pipeline import ArchitecturalVisionPipeline
from src.reporting.exporter import export_executive_comparison_workbook


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Tasks 1, 2, 3 & 4 pure-CV architectural floor plan analysis."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=[
            str(PROJECT_ROOT / "FloorPlan1.pdf"),
            str(PROJECT_ROOT / "FloorPlan2.pdf"),
        ],
        help="Input PDF or raster image path(s).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUTPUTS_DIR),
        help="Output root directory for annotated images, PDFs, CSVs, and Excel reports.",
    )
    parser.add_argument("--dpi", type=int, default=360, help="Rasterization DPI for PDF inputs.")
    parser.add_argument("--tta", action="store_true", help="Enable 3x dihedral TTA on FloorPlanNet.")
    args = parser.parse_args()

    cfg = PipelineConfig(render_dpi=args.dpi, use_tta=args.tta)
    pipeline = ArchitecturalVisionPipeline(config=cfg)
    out_root = Path(args.output_dir).resolve()

    summaries = []
    for inp in args.inputs:
        p = Path(inp).resolve()
        print(f"\n[Pipeline] Analyzing {p.name} ...")
        bundle = pipeline.analyze(p, out_root)
        summaries.append(bundle.json_payload)
        s = bundle.json_payload["summary"]
        cal = bundle.json_payload["calibration"]
        print(
            f"  [Done in {bundle.elapsed_seconds}s] Scale=1:{cal['effective_scale_ratio']} "
            f"({cal['mm_per_px']:.4f} mm/px) | Walls={s['wall_count']} "
            f"({s['total_wall_length_mm']:,.0f} mm) | "
            f"NumGrids={s['numbered_grids_count']} ({s['numbered_grids_total_mm']:,.0f} mm) | "
            f"AlphaGrids={s['alphabetical_grids_count']} ({s['alphabetical_grids_total_mm']:,.0f} mm) | "
            f"Doors={s['doors_count']} | Windows={s['windows_count']}"
        )
        print(f"  -> Deliverables saved to: {bundle.output_dir}")

    if summaries:
        exec_xlsx = export_executive_comparison_workbook(
            out_root / "Executive_Summary_Both_Plans.xlsx", summaries
        )
        print(f"\n[Pipeline] Executive comparison workbook saved to: {exec_xlsx}")


if __name__ == "__main__":
    main()
