"""Unified End-to-End Pure-CV Pipeline Orchestrator (Tasks 1, 2, 3 & 4).

Executes the exact same 100% pixel-based Computer Vision + Deep Learning + RapidOCR
+ Computational Geometry pipeline on any PDF or raster floor plan image.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Dict, Optional, Union

import cv2

from src.calibration.scale_calibrator import ScaleCalibrationResult, calibrate_visual_scale
from src.config import PipelineConfig
from src.cv.classical_features import StructuralPixelMaps, extract_structural_pixel_maps
from src.cv.symbol_detectors import DetectedGridLine, detect_grid_system
from src.ingestion.rasterizer import RasterizedPlan, load_floorplan_raster
from src.models.inference import FloorPlanNetPrediction, FloorPlanPredictor
from src.ocr.rapid_ocr_engine import RapidOCREngine
from src.reporting.annotator import (
    render_task1_walls_image,
    render_task2_grids_image,
    render_task3_openings_image,
    render_task4_widths_image,
    save_annotated_outputs,
)
from src.reporting.exporter import export_tabular_and_json_reports
from src.tasks.task1_walls import DetectedWall, detect_walls_task1
from src.tasks.task2_grids import Task2GridSummary, compute_grid_wise_wall_lengths_task2
from src.tasks.task3_openings import DetectedOpening, detect_doors_and_windows_task3
from src.tasks.task4_widths import OpeningWidthMeasurement, measure_opening_widths_task4


@dataclass
class FloorPlanAnalysisBundle:
    """In-memory & on-disk output bundle from analyzing a floor plan."""

    plan: RasterizedPlan
    scale_cal: ScaleCalibrationResult
    struct_maps: StructuralPixelMaps
    dl_pred: Optional[FloorPlanNetPrediction]
    walls: list[DetectedWall]
    grid_lines: list[DetectedGridLine]
    grid_summary: Task2GridSummary
    openings: list[DetectedOpening]
    widths: list[OpeningWidthMeasurement]
    output_dir: Path
    artifact_paths: Dict[str, Path]
    elapsed_seconds: float
    json_payload: Dict[str, object]


class ArchitecturalVisionPipeline:
    """Reusable pipeline instance caching RapidOCR & FloorPlanNet ONNX/PyTorch sessions."""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.ocr_engine = RapidOCREngine(
            tile_size=1600,
            tile_overlap=200,
        )
        self.dl_predictor: Optional[FloorPlanPredictor] = None
        if self.config.model_onnx_path.exists() or self.config.model_pt_path.exists():
            self.dl_predictor = FloorPlanPredictor(
                onnx_path=self.config.model_onnx_path,
                pt_path=self.config.model_pt_path,
                tile_size=self.config.dl_tile_size,
                tile_overlap=self.config.dl_tile_overlap,
                use_tta=self.config.use_tta,
            )

    def analyze(
        self,
        input_path: Union[str, Path],
        output_root: Union[str, Path],
        plan_name_override: Optional[str] = None,
    ) -> FloorPlanAnalysisBundle:
        """Run Stages 1 through 7 on a single PDF or raster floor plan."""
        t0 = time.time()
        plan = load_floorplan_raster(input_path, dpi=self.config.render_dpi)
        if plan_name_override:
            plan.name = plan_name_override

        out_dir = Path(output_root).resolve() / plan.name
        out_dir.mkdir(parents=True, exist_ok=True)

        # Save clean base raster PNG for Web Studio interactive canvas
        base_png_path = out_dir / "Base_FloorPlan.png"
        ok, buf = cv2.imencode(".png", plan.image_bgr)
        if ok:
            base_png_path.write_bytes(buf.tobytes())

        # Stage 2: 3-Pass RapidOCR Visual Text Scan + Circle-Masked Callout Tag Recovery
        ocr_items = self.ocr_engine.scan_full_plan(plan.image_rgb, include_vertical_pass=True)
        extra_tags = self.ocr_engine.scan_opening_callout_circles(
            plan.image_rgb, existing_items=ocr_items, dpi=plan.dpi
        )
        if extra_tags:
            ocr_items.extend(extra_tags)

        # Stage 3: 1D RANSAC Visual Scale Self-Calibration (mm/px)
        scale_cal = calibrate_visual_scale(plan.image_rgb, ocr_items, dpi=plan.dpi)

        # Stage 4A: Trained FloorPlanNet Multi-Task Deep Learning Inference
        dl_pred: Optional[FloorPlanNetPrediction] = None
        if self.dl_predictor is not None:
            dl_pred = self.dl_predictor.predict(plan.image_rgb, batch_size=8)

        # Stage 4B & 5: Classical CV + DL Structural Feature Fusion
        struct_maps = extract_structural_pixel_maps(
            image_rgb=plan.image_rgb,
            mm_per_px=scale_cal.mm_per_px,
            dl_pred=dl_pred,
            min_wall_mm=self.config.min_wall_thickness_mm,
            max_wall_mm=self.config.max_wall_thickness_mm,
        )

        # Stage 6A -> Task 1: Wall Detection, Thickness Classification & Opening Bridging
        walls = detect_walls_task1(
            struct_maps=struct_maps,
            ocr_items=ocr_items,
            mm_per_px=scale_cal.mm_per_px,
            min_wall_length_mm=self.config.min_wall_length_mm,
        )

        # Stage 6B -> Task 2: Grid Bubble/Elbow Detection & Grid-Wise Wall Length Sum
        grid_lines = detect_grid_system(
            image_rgb=plan.image_rgb,
            struct_maps=struct_maps,
            ocr_engine=self.ocr_engine,
            ocr_items=ocr_items,
            dpi=plan.dpi,
        )
        grid_summary = compute_grid_wise_wall_lengths_task2(
            grid_lines=grid_lines,
            walls=walls,
            mm_per_px=scale_cal.mm_per_px,
            extra_tol_mm=self.config.grid_alignment_extra_tol_mm,
        )

        # Stage 6C -> Task 3: Door & Window Detection + Host Wall Thickness Association
        openings = detect_doors_and_windows_task3(
            image_rgb=plan.image_rgb,
            struct_maps=struct_maps,
            walls=walls,
            ocr_items=ocr_items,
            mm_per_px=scale_cal.mm_per_px,
            dl_pred=dl_pred,
        )

        # Stage 6D -> Task 4: Sub-Pixel Jamb Boundary & Opening Width Measurement (mm)
        widths = measure_opening_widths_task4(
            image_rgb=plan.image_rgb,
            struct_maps=struct_maps,
            openings=openings,
            mm_per_px=scale_cal.mm_per_px,
        )

        # Stage 7: Render Annotated Floor Plans & Export CSV / Excel / JSON Reports
        t1_img = render_task1_walls_image(plan.image_rgb, walls, scale_cal, plan.name)
        t2_img = render_task2_grids_image(plan.image_rgb, grid_lines, walls, grid_summary, plan.name)
        t3_img = render_task3_openings_image(plan.image_rgb, walls, openings, plan.name)
        t4_img = render_task4_widths_image(plan.image_rgb, walls, widths, plan.name)

        vis_paths = save_annotated_outputs(out_dir, plan.name, t1_img, t2_img, t3_img, t4_img)
        rep_paths = export_tabular_and_json_reports(
            out_dir=out_dir,
            plan_name=plan.name,
            width_px=plan.width_px,
            height_px=plan.height_px,
            dpi=plan.dpi,
            scale_cal=scale_cal,
            walls=walls,
            grid_lines=grid_lines,
            grid_summary=grid_summary,
            openings=openings,
            widths=widths,
        )

        all_paths = {"base_png": base_png_path, **vis_paths, **rep_paths}
        payload = json.loads(rep_paths["studio_json"].read_text(encoding="utf-8"))
        elapsed = round(time.time() - t0, 2)

        return FloorPlanAnalysisBundle(
            plan=plan,
            scale_cal=scale_cal,
            struct_maps=struct_maps,
            dl_pred=dl_pred,
            walls=walls,
            grid_lines=grid_lines,
            grid_summary=grid_summary,
            openings=openings,
            widths=widths,
            output_dir=out_dir,
            artifact_paths=all_paths,
            elapsed_seconds=elapsed,
            json_payload=payload,
        )
