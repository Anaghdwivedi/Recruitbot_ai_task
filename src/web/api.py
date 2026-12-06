"""FastAPI REST Backend & Static Studio Router for Architectural Vision Platform."""

import json
from pathlib import Path
import shutil
from typing import Dict, List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from src.config import MODELS_DIR, OUTPUTS_DIR, PROJECT_ROOT, PipelineConfig
from src.pipeline import ArchitecturalVisionPipeline

STATIC_DIR = Path(__file__).resolve().parent / "static"
UPLOADS_DIR = OUTPUTS_DIR / "_uploads"


def create_app() -> FastAPI:
    app = FastAPI(
        title="Architectural Wall Detection & Measurement Studio",
        version="1.0.0",
        description="100% Pixel-Based CV + FloorPlanNet + RapidOCR Platform (Tasks 1-4)",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    pipeline_holder: Dict[str, ArchitecturalVisionPipeline] = {}

    def _get_pipeline() -> ArchitecturalVisionPipeline:
        if "instance" not in pipeline_holder:
            pipeline_holder["instance"] = ArchitecturalVisionPipeline(config=PipelineConfig())
        return pipeline_holder["instance"]

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health() -> Dict[str, object]:
        metrics_path = MODELS_DIR / "training_metrics.json"
        model_info = (
            json.loads(metrics_path.read_text(encoding="utf-8"))
            if metrics_path.exists()
            else {"status": "not_loaded"}
        )
        return {
            "status": "ok",
            "onnx_ready": (MODELS_DIR / "floorplan_net.onnx").exists(),
            "pytorch_ready": (MODELS_DIR / "floorplan_net_best.pt").exists(),
            "model_metrics": model_info.get("best_validation_metrics", {}),
            "loocv": model_info.get("leave_one_plan_out_cv", {}),
        }

    @app.get("/api/projects")
    async def list_projects() -> List[Dict[str, object]]:
        projects = []
        if OUTPUTS_DIR.exists():
            for sub in sorted(OUTPUTS_DIR.iterdir()):
                if sub.is_dir() and not sub.name.startswith("_"):
                    jpath = sub / "analysis_result.json"
                    if jpath.exists():
                        data = json.loads(jpath.read_text(encoding="utf-8"))
                        projects.append(
                            {
                                "name": sub.name,
                                "summary": data.get("summary", {}),
                                "calibration": data.get("calibration", {}),
                            }
                        )
        return projects

    @app.get("/api/projects/{project_name}")
    async def get_project_detail(project_name: str) -> Dict[str, object]:
        jpath = (OUTPUTS_DIR / project_name / "analysis_result.json").resolve()
        if not jpath.exists():
            raise HTTPException(status_code=404, detail=f"Project '{project_name}' not found.")
        return json.loads(jpath.read_text(encoding="utf-8"))

    @app.get("/api/projects/{project_name}/files/{filename}")
    async def get_project_file(project_name: str, filename: str) -> FileResponse:
        fpath = (OUTPUTS_DIR / project_name / filename).resolve()
        if OUTPUTS_DIR.resolve() not in fpath.parents or not fpath.exists():
            raise HTTPException(status_code=404, detail=f"File '{filename}' not found.")
        return FileResponse(str(fpath), filename=fpath.name)

    @app.get("/api/model-curves")
    async def get_model_curves() -> FileResponse:
        cpath = MODELS_DIR / "training_curves.png"
        if not cpath.exists():
            raise HTTPException(status_code=404, detail="Training curves image not found.")
        return FileResponse(str(cpath))

    @app.post("/api/analyze-upload")
    async def analyze_upload(file: UploadFile = File(...)) -> Dict[str, object]:
        safe_name = Path(file.filename or "UploadedPlan.pdf").name
        dest = UPLOADS_DIR / safe_name
        with dest.open("wb") as out_f:
            shutil.copyfileobj(file.file, out_f)

        pipe = _get_pipeline()
        bundle = pipe.analyze(dest, OUTPUTS_DIR)
        return bundle.json_payload

    @app.post("/api/run-builtin/{plan_stem}")
    async def run_builtin(plan_stem: str) -> Dict[str, object]:
        pdf_path = PROJECT_ROOT / f"{plan_stem}.pdf"
        if not pdf_path.exists():
            raise HTTPException(status_code=404, detail=f"{pdf_path.name} not found in workspace.")
        pipe = _get_pipeline()
        bundle = pipe.analyze(pdf_path, OUTPUTS_DIR)
        return bundle.json_payload

    return app
