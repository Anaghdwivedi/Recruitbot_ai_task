# Architectural Wall Detection, Grid Measurement & Opening Analysis Platform

[![Computer Vision CI](https://github.com/Anaghdwivedi/Recruitbot_ai_task/actions/workflows/ci.yml/badge.svg)](https://github.com/Anaghdwivedi/Recruitbot_ai_task/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch + ONNXRuntime](https://img.shields.io/badge/Deep_Learning-PyTorch_%2B_ONNXRuntime-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV + SciPy + Shapely](https://img.shields.io/badge/Computer_Vision-OpenCV_%7C_SciPy_%7C_Shapely-5C3EE8?logo=opencv&logoColor=white)
![RapidOCR PP-OCRv4](https://img.shields.io/badge/OCR-RapidOCR_(PP--OCRv4)-00897B)
![100% Pixel-Only Inference](https://img.shields.io/badge/Inference-100%25_Pixel--Based_(Zero_CAD_Shortcuts)-2E7D32)
![Pytest 5/5 Passing](https://img.shields.io/badge/Tests-5%2F5_Passing-brightgreen)

An end-to-end **100% pixel-based Computer Vision, Multi-Task Deep Learning (`FloorPlanNet`), 3-Stage Visual OCR (`RapidOCR` / `PP-OCRv4` on `ONNXRuntime`), and Computational Geometry** platform solving **Tasks 1, 2, 3, and 4 (Bonus)** on 2D architectural floor plans with a **single unified, zero-hardcoding codebase**.

---

## Headline Metrology & Accuracy Scorecard

All runtime inference operates strictly on flat `360 DPI` RGB pixel arrays rendered within each page's visible `CropBox` — **never reading AutoCAD layer names (`sfc_Wall`, `sfc_Door`), vector paths, or cropped-out schedule tables**.

| Benchmark Metric | `FloorPlan1.pdf` (Boys Hostel) | `FloorPlan2.pdf` (Principal Residence) | Verification Method |
| :--- | :---: | :---: | :--- |
| **True Plotted Scale (`@ 360 DPI`)** | `10.5833 mm/px` (`1:150.00`) | `6.3500 mm/px` (`1:90.00` fit-to-paper*) | Analytical CAD Geometry |
| **Visual 1D RANSAC Calibrated Scale** | `10.5885 mm/px` (`44` spans) | `6.3466 mm/px` (`46` spans) | Pure Pixel Extension-Tick RANSAC |
| **Scale Calibration Error** | **`0.049%`** | **`0.054%`** | [`test_scale_calibration.py`](tests/test_scale_calibration.py) |
| **Outer Envelope Length vs. CAD Dim** | `14,072 mm` vs `14,050 mm` (**`0.16%` err**) | `11,887 mm` vs `11,950 mm` (**`0.53%` err**) | [`evaluate_accuracy.py`](evaluate_accuracy.py) |
| **Task 1 Continuous Walls Detected** | `57` walls (`281,742 mm` span) | `31` walls (`137,013 mm` span) | Corridor-Safe Opening & Column Bridging |
| **Task 2 Grid Precision / Recall** | **`100% / 100%`** (`4` Num + `10` Alpha) | **`100% / 100%`** (`7` Num + `8` Alpha) | Hungarian Peak + Elbow Tracer |
| **Task 3 & 4 Openings Mapped** | `28` Doors + `25` Windows/Vents | `12` Doors + `18` Windows/Vents | Two-Factor Radial Arc & Glazing Lock |
| **Task 4 Window Modular Width Hit Rate** | **`100.0%` (`25/25`)** | **`100.0%` (`18/18`)** | Sub-Pixel Parabolic Jamb Caliper |
| **Task 4 Raw Sub-Pixel Jamb Width MAE** | **`9.97 mm`** (`< 1 px` at `1:150`) | **`4.08 mm`** (`0.6 px` at `1:90`) | [`Quantitative_Benchmark_Report.md`](outputs/Quantitative_Benchmark_Report.md) |
| **Pure-`.png` vs `.pdf` Invariance** | **Bit-Exact (`0.000000 mm/px` diff)** | **Bit-Exact (`0.000000 mm/px` diff)** | [`test_end_to_end_and_png_invariance.py`](tests/test_end_to_end_and_png_invariance.py) |

*\*Note on `FloorPlan2.pdf`: Although its cropped-out title block states `1:100`, AutoCAD fit-to-paper plotting scaled the page to `1:90.0`. Assuming `1:100` would introduce an **11.1% error** across all measurements — avoided automatically by our visual 1D RANSAC scale calibrator.*
*\*Note on Blueprint Conventions: Both `FloorPlan1.pdf` and `FloorPlan2.pdf` label horizontal grids numerically (`1–4`, `1–7`) and vertical grids alphabetically (`A–J`, `A–H`). Our orientation-agnostic detector classifies grids by their actual printed bubble labels and exports strictly separated Numbered vs. Alphabetical totals; intermediate metric wall classes (e.g., `200 mm` Purple on `Grid F`) and tandem `MD`/`CG` entrance gate assumptions are documented in [`APPROACH_AND_DOCUMENTATION.md`](APPROACH_AND_DOCUMENTATION.md).*

---

## System Architecture & Deterministic Anti-Hallucination Guardrails

```mermaid
flowchart TD
    A["Input (.pdf / .png / .jpg / .tiff)"] --> B["Stage 1: CropBox-Strict 360-DPI Rasterizer (Flat RGB NumPy Array)"]
    B --> C["Stage 2: 3-Pass RapidOCR + ONNXRuntime (Ink-Gated Tiles + 90-Deg Margin Pass + Hough Circle Tag Scanner)"]
    C --> D["Stage 3: 1D RANSAC Visual Scale Self-Calibrator (Extension-Tick Spans + Chained Midpoint Differentials)"]
    B --> E["Stage 4A: Trained FloorPlanNet ONNX Inference (6-Ch ResUNet + ASPP + SE Attention, Blank-Tile Gated)"]
    B --> F["Stage 4B: Classical Multi-Spectral CV (Scale-Aware Parallel-Face Scanline Calipers + Hatched Column Closure)"]
    E --> G["Stage 5: Two-Factor Deterministic Consensus (Neural Proposals Locked by Euclidean Geometry)"]
    F --> G
    D --> H["Stage 6: Topological Structural Graph & Sub-Pixel Metrology"]
    G --> H
    C --> H
    H --> T1["Task 1: Thickness Classification (125 Red / 150 Blue / 250 Green) + Door/Window/Column Wall Bridging"]
    T1 --> T2["Task 2: Margin Bubble Leader-Elbow Tracer + Twin-Grid Centerline Wall Length Aggregator"]
    T1 --> T3["Task 3: Hinged-Leaf + 20-70 Deg Radial Swing-Arc Verifier + Serra Un-Eroded Glazing & Wall Thickness Map"]
    T3 --> T4["Task 4: 3-Point Parabolic Sub-Pixel Jamb Stroke-Centerline Caliper (Exact Opening Widths in mm)"]
```

### Why the AI Never Hallucinates (Two-Factor Classical + Neural Lock)
1. **Blank-Tile Ink Gating**: Tiles with `< 0.2%` ink density bypass neural/OCR inference entirely.
2. **ISO/IS Radial Swing-Arc & Hinged-Leaf Lock (`Task 3`)**: `FloorPlanNet` `door_prob` cannot emit an untagged door unless classical geometry verifies **both** a perpendicular door leaf ($\ge 38\%$ coverage) and curved swing-arc strokes across intermediate circular angles $20^\circ\text{–}70^\circ$ ($\ge 35\%$ coverage — rectangular furniture scores $0$, and open hallways without swing arcs are rejected).
3. **Serra Morphological Glazing Reconstruction (`Task 3 & 4`)**: Seeds horizontal/vertical glazing with `MORPH_OPEN(11, 1)` (eliminating 1-px crossing section lines) and reconstructs exact un-eroded endpoints (`dilate(seed) ∩ raw_glazing`) while bridging central casement mullions ($\le 190\text{ mm}$) so `1,800 mm` double-panel `W1` windows stay unified.
4. **Grammar-Locked Callout Circle OCR**: Interior Hough-detected tag circles strip the outer ring (`r ≥ 0.76 R`) and pass a strict architectural regex grammar (`^(D[1-9]\d*'?|W[1-9]\d*|V[1-9]\d*|...)$`) at `confidence ≥ 0.84`.
5. **Open-Corridor & Hallway Crossing Guardrail (`Task 1`)**: Gaps bounded at both ends by continuous perpendicular corridor walls (such as the `2400 MM WIDE CORRIDOR` or open living/lightwell recesses) are blocked from collinear bridging unless an orientation-locked single-leaf (`≤ 1,380 mm`) or symmetric double-leaf (`1,100–2,650 mm`, e.g., corridor door `D1`) swing arc is verified directly on the wall axis.

---

## Visual Outputs Showcase

### 1. `FloorPlan1.pdf` (Boys Hostel — Scale `1:150`, Grids `1–4` & `A–J`)

| Task 1: Wall Thickness & Continuous Lengths | Task 2: Grid-Wise Wall Lengths (`1–4` & `A–J`) |
| :---: | :---: |
| ![FloorPlan1 Task 1](outputs/FloorPlan1/Task1_Walls_Annotated.png) | ![FloorPlan1 Task 2](outputs/FloorPlan1/Task2_Grids_Annotated.png) |
| **Task 3: Door & Window Host-Wall Thickness Mapping** | **Task 4: Sub-Pixel Jamb Boundaries & Opening Widths (`mm`)** |
| ![FloorPlan1 Task 3](outputs/FloorPlan1/Task3_Openings_Annotated.png) | ![FloorPlan1 Task 4](outputs/FloorPlan1/Task4_Opening_Widths_Annotated.png) |

---

### 2. `FloorPlan2.pdf` (Principal Residence — Plotted Scale `1:90`, Twin `75 mm` Eccentric Grids Resolved)

| Task 1: Wall Thickness & Continuous Lengths | Task 2: Grid-Wise Wall Lengths (`1–7` & `A–H`) |
| :---: | :---: |
| ![FloorPlan2 Task 1](outputs/FloorPlan2/Task1_Walls_Annotated.png) | ![FloorPlan2 Task 2](outputs/FloorPlan2/Task2_Grids_Annotated.png) |
| **Task 3: Door & Window Host-Wall Thickness Mapping** | **Task 4: Sub-Pixel Jamb Boundaries & Opening Widths (`mm`)** |
| ![FloorPlan2 Task 3](outputs/FloorPlan2/Task3_Openings_Annotated.png) | ![FloorPlan2 Task 4](outputs/FloorPlan2/Task4_Opening_Widths_Annotated.png) |

---

### 3. `FloorPlanNet` Multi-Task PyTorch/ONNX Training Progression

Trained on procedural synthetic CAD floor plans (with hard-negative furniture, stairs, dashed grids, cyan framing lines, and 25% monochrome augmentation) plus multi-scale crops (`Mean Foreground Dice = 0.8515`, `Column Dice = 0.9854`, `Door Dice = 0.9534` [peaked `0.9620`], `Window Dice = 0.7898`).

![FloorPlanNet Training Curves](models/training_curves.png)

---

## Direct Links to Generated Deliverables

| Deliverable Type | `FloorPlan1` (Boys Hostel) | `FloorPlan2` (Principal Residence) |
| :--- | :--- | :--- |
| **Styled Multi-Sheet Excel Workbook (`.xlsx`)** | [`FloorPlan1_Complete_Report.xlsx`](outputs/FloorPlan1/FloorPlan1_Complete_Report.xlsx) | [`FloorPlan2_Complete_Report.xlsx`](outputs/FloorPlan2/FloorPlan2_Complete_Report.xlsx) |
| **4-Page High-Res Annotated Floor Plan (`.pdf`)** | [`FloorPlan1_All_Tasks_Annotated.pdf`](outputs/FloorPlan1/FloorPlan1_All_Tasks_Annotated.pdf) | [`FloorPlan2_All_Tasks_Annotated.pdf`](outputs/FloorPlan2/FloorPlan2_All_Tasks_Annotated.pdf) |
| **Task 1 CSVs — Wall Measurements & Class Breakdown** | [`Task1_Wall_Measurements.csv`](outputs/FloorPlan1/Task1_Wall_Measurements.csv) · [`Classes`](outputs/FloorPlan1/Task1_Thickness_Class_Summary.csv) | [`Task1_Wall_Measurements.csv`](outputs/FloorPlan2/Task1_Wall_Measurements.csv) · [`Classes`](outputs/FloorPlan2/Task1_Thickness_Class_Summary.csv) |
| **Task 2 CSVs — Numbered & Alphabetical Grids (Separated)** | [`All`](outputs/FloorPlan1/Task2_Grid_Wall_Lengths.csv) · [`Numbered`](outputs/FloorPlan1/Task2_Numbered_Grids.csv) · [`Alphabetical`](outputs/FloorPlan1/Task2_Alphabetical_Grids.csv) | [`All`](outputs/FloorPlan2/Task2_Grid_Wall_Lengths.csv) · [`Numbered`](outputs/FloorPlan2/Task2_Numbered_Grids.csv) · [`Alphabetical`](outputs/FloorPlan2/Task2_Alphabetical_Grids.csv) |
| **Task 3 CSV — Door & Window Wall Mapping** | [`Task3_Door_Window_Wall_Association.csv`](outputs/FloorPlan1/Task3_Door_Window_Wall_Association.csv) | [`Task3_Door_Window_Wall_Association.csv`](outputs/FloorPlan2/Task3_Door_Window_Wall_Association.csv) |
| **Task 4 CSV — Sub-Pixel Opening Widths (`mm`)** | [`Task4_Door_Window_Opening_Widths.csv`](outputs/FloorPlan1/Task4_Door_Window_Opening_Widths.csv) | [`Task4_Door_Window_Opening_Widths.csv`](outputs/FloorPlan2/Task4_Door_Window_Opening_Widths.csv) |

- **Cross-Plan Executive Summary Workbook**: [`outputs/Executive_Summary_Both_Plans.xlsx`](outputs/Executive_Summary_Both_Plans.xlsx)
- **Quantitative Metrology & CPU Latency Report**: [`outputs/Quantitative_Benchmark_Report.md`](outputs/Quantitative_Benchmark_Report.md)
- **Detailed Methodology, Math, Assumptions & Limitations**: [`APPROACH_AND_DOCUMENTATION.md`](APPROACH_AND_DOCUMENTATION.md)

---

## Quick Start & Reproducibility

### 1. Local Python 3.11 Setup
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

### 2. Run Unified Tasks 1–4 Pipeline on Any `.pdf` / `.png` / `.jpg`
```powershell
.\.venv\Scripts\python.exe run_pipeline.py --inputs FloorPlan1.pdf FloorPlan2.pdf --output-dir outputs
```

### 3. Launch Interactive Full-Stack Web Studio (`FastAPI` + HTML5 Pan/Zoom Canvas)
```powershell
.\.venv\Scripts\python.exe app.py --port 8050
```
Open `http://127.0.0.1:8050` to interactively pan/zoom floor plans, toggle Tasks 1–4 layers, hover or click walls/grids/openings for live millimetre inspection, upload new floor plans, and download `.xlsx`/`.csv`/`.pdf` deliverables.

### 4. Re-Train `FloorPlanNet` (with Leave-One-Plan-Out CV & ONNX Export)
```powershell
.\.venv\Scripts\python.exe train_model.py --epochs 10 --loocv-epochs 4 --base-ch 24
```

### 5. Run Automated Verification Suite (`pytest`) & Metrology Profiler
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
.\.venv\Scripts\python.exe evaluate_accuracy.py
```

### 6. Run via Docker
```bash
docker build -t architectural-vision-studio .
docker run -p 8050:8050 architectural-vision-studio
```

---

## Repository Structure

```text
├── run_pipeline.py                 # Unified CLI batch runner (Tasks 1–4 on PDFs & raster images)
├── train_model.py                  # Synthetic + multi-scale LOOCV trainer & ONNX exporter
├── evaluate_accuracy.py            # Metrology error (MAE/RMSE) & per-stage CPU latency profiler
├── app.py                          # Interactive FastAPI + HTML5 Canvas Studio server
├── APPROACH_AND_DOCUMENTATION.md   # Deep-dive methodology, equations, assumptions & limitations
├── Dockerfile                      # Production container definition
├── requirements.txt                # Pinned cross-platform dependencies
├── models/
│   ├── floorplan_net.onnx          # Production ONNXRuntime inference graph
│   ├── floorplan_net_best.pt       # PyTorch multi-task checkpoint
│   ├── training_curves.png         # Loss & validation Dice progression
│   └── training_metrics.json       # Validation & LOOCV metrics
├── src/
│   ├── ingestion/rasterizer.py     # CropBox-strict 360-DPI PDF/image RGB loader
│   ├── ocr/rapid_ocr_engine.py     # 3-pass RapidOCR + Hough callout grammar scanner
│   ├── calibration/                # 1D RANSAC visual dimension-tick scale calibrator
│   ├── models/                     # FloorPlanNet ResUNet+ASPP+SE & blank-gated ONNX predictor
│   ├── cv/                         # Parallel-face scanline pairing, hatched columns & grid detector
│   ├── tasks/                      # Task 1 (walls), Task 2 (grids), Task 3 (D/W), Task 4 (widths)
│   ├── reporting/                  # Collision-free high-DPI annotator & styled Excel/CSV exporter
│   └── web/                        # FastAPI REST endpoints & interactive HTML5 Canvas frontend
├── outputs/
│   ├── FloorPlan1/                 # Annotated PNGs, 4-page PDF, Task 1–4 CSVs & Complete .xlsx
│   ├── FloorPlan2/                 # Annotated PNGs, 4-page PDF, Task 1–4 CSVs & Complete .xlsx
│   ├── Executive_Summary_Both_Plans.xlsx
│   └── Quantitative_Benchmark_Report.md
└── tests/                          # Scale error, 5000mm+900mm bridging, Web API & pure-PNG invariance
```
