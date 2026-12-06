"""Unit & integration tests for pure-pixel 1D RANSAC visual scale calibration."""

from pathlib import Path

from src.calibration.scale_calibrator import calibrate_visual_scale
from src.config import PROJECT_ROOT
from src.ingestion.rasterizer import load_floorplan_raster
from src.ocr.rapid_ocr_engine import RapidOCREngine


def test_visual_scale_calibration_accuracy_both_plans() -> None:
    """Verify visual RANSAC recovers exact plotted scale (<0.6% error) on both PDFs."""
    ocr = RapidOCREngine()

    p1 = load_floorplan_raster(PROJECT_ROOT / "FloorPlan1.pdf", dpi=360)
    cal1 = calibrate_visual_scale(p1.image_rgb, ocr.scan_full_plan(p1.image_rgb), dpi=360)
    # True 1:150 @ 360 DPI -> 25.4 / 360 * 150 = 10.58333 mm/px
    expected_1 = 25.4 / 360.0 * 150.0
    rel_err_1 = abs(cal1.mm_per_px - expected_1) / expected_1
    assert rel_err_1 < 0.006, f"FloorPlan1 scale error too high: {rel_err_1:.4%}"
    assert cal1.inlier_count >= 15

    p2 = load_floorplan_raster(PROJECT_ROOT / "FloorPlan2.pdf", dpi=360)
    cal2 = calibrate_visual_scale(p2.image_rgb, ocr.scan_full_plan(p2.image_rgb), dpi=360)
    # Plotted AutoCAD scale ~1:90 @ 360 DPI -> 25.4 / 360 * 90 = 6.35000 mm/px
    expected_2 = 25.4 / 360.0 * 90.0
    rel_err_2 = abs(cal2.mm_per_px - expected_2) / expected_2
    assert rel_err_2 < 0.006, f"FloorPlan2 scale error too high: {rel_err_2:.4%}"
    assert cal2.inlier_count >= 15
