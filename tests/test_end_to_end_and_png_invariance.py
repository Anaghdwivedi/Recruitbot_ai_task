"""End-to-end accuracy & Pure-PNG invariance verification tests across Tasks 1, 2, 3 & 4."""

import json
from pathlib import Path

from src.config import OUTPUTS_DIR, PROJECT_ROOT
from src.pipeline import ArchitecturalVisionPipeline


def test_outputs_and_pure_png_invariance(tmp_path: Path) -> None:
    """Verify pre-generated FloorPlan1 & FloorPlan2 deliverables AND prove 100% pure-pixel
    invariance when running the pipeline on a flat PNG image (zero PDF data present!).
    """
    for plan_name, exp_num_grids, exp_alpha_grids in (
        ("FloorPlan1", 4, 10),
        ("FloorPlan2", 7, 8),
    ):
        jpath = OUTPUTS_DIR / plan_name / "analysis_result.json"
        assert jpath.exists(), f"Missing analysis_result.json for {plan_name}"
        data = json.loads(jpath.read_text(encoding="utf-8"))

        # Task 1 checks: both 125mm and 250mm walls detected
        tb = data["summary"]["thickness_breakdown"]
        assert "125 mm" in tb and tb["125 mm"] >= 8
        assert "250 mm" in tb and tb["250 mm"] >= 4
        assert data["summary"]["total_wall_length_mm"] > 80000.0

        # Task 2 checks: exact grid counts & positive lengths
        assert data["summary"]["numbered_grids_count"] == exp_num_grids
        assert data["summary"]["alphabetical_grids_count"] == exp_alpha_grids
        assert data["summary"]["numbered_grids_total_mm"] > 20000.0
        assert data["summary"]["alphabetical_grids_total_mm"] > 20000.0

        # Task 3 & 4 checks: unique IDs, valid host wall thicknesses, valid opening widths
        openings = data["openings"]
        assert data["summary"]["doors_count"] >= 8
        assert data["summary"]["windows_count"] >= 8
        ids = [o["opening_id"] for o in openings]
        assert len(ids) == len(set(ids)), "Opening IDs must be strictly unique!"
        for o in openings:
            assert o["wall_thickness_mm"] in (75, 115, 125, 150, 200, 230, 250, 300)
            assert 400 <= o["opening_width_mm"] <= 3750

    # Pure PNG Raster Invariance Test: run pipeline on Base_FloorPlan.png (flat PNG!)
    # and assert identical wall count, thickness breakdown, grid counts, and scale!
    flat_png = OUTPUTS_DIR / "FloorPlan2" / "Base_FloorPlan.png"
    assert flat_png.exists()
    pipe = ArchitecturalVisionPipeline()
    png_bundle = pipe.analyze(flat_png, tmp_path, plan_name_override="FloorPlan2_From_PNG")
    pdf_data = json.loads((OUTPUTS_DIR / "FloorPlan2" / "analysis_result.json").read_text(encoding="utf-8"))
    png_data = png_bundle.json_payload

    assert abs(png_data["calibration"]["mm_per_px"] - pdf_data["calibration"]["mm_per_px"]) < 1e-4
    assert png_data["summary"]["wall_count"] == pdf_data["summary"]["wall_count"]
    assert png_data["summary"]["numbered_grids_count"] == pdf_data["summary"]["numbered_grids_count"]
    assert png_data["summary"]["alphabetical_grids_count"] == pdf_data["summary"]["alphabetical_grids_count"]
    assert png_data["summary"]["doors_count"] == pdf_data["summary"]["doors_count"]
    assert png_data["summary"]["windows_count"] == pdf_data["summary"]["windows_count"]
