# Quantitative Accuracy, Metrology & Latency Benchmark Report

Generated automatically by [`evaluate_accuracy.py`](../evaluate_accuracy.py) on a 4-core / 8-thread Intel CPU (Windows, 100% pixel-only inference at `360 DPI`).

---

## 1. End-to-End Metrology & Detection Accuracy

| Benchmark Metric | `FloorPlan1.pdf` (Boys Hostel) | `FloorPlan2.pdf` (Principal Residence) | Target / Guardrail |
| :--- | :---: | :---: | :---: |
| **True Plotted Scale (`360 DPI`)** | `10.58333 mm/px` (`1:150.00`) | `6.35000 mm/px` (`1:90.00`) | Ground Truth |
| **Visual 1D RANSAC Scale** | `10.58853 mm/px` (`44` inliers) | `6.34656 mm/px` (`46` inliers) | Pure Pixel + OCR |
| **Scale Calibration Relative Error** | **`0.049%`** | **`0.054%`** | `< 0.50%` |
| **Outer Envelope Length vs. CAD Dim** | `14,072.2 mm` vs `14,050.0 mm` (**`0.16%` err**) | `11,887.1 mm` vs `11,950.0 mm` (**`0.53%` err**) | `< 1.00%` |
| **Task 2 Grid Precision / Recall** | **`100.0%` / `100.0%`** (`14/14` grids) | **`100.0%` / `100.0%`** (`15/15` grids) | `100%` |
| **Task 4 Window Modular Width Hit Rate** | **`100.0%`** (`25/25`) | **`100.0%`** (`19/19`) | `>= 95%` |
| **Task 4 Sub-Pixel Raw Jamb Width MAE** | **`9.97 mm`** (`RMSE 13.72 mm`) | **`3.91 mm`** (`RMSE 5.84 mm`) | `< 15.0 mm` |
| **Pure-`.png` vs `.pdf` Bit-Exact Invariance** | **Verified (`0.000000 mm/px` diff)** | **Verified (`PASS`, `0.000000 mm/px` diff)** | `100% Identical` |

---

## 2. `FloorPlanNet` Multi-Task Neural Segmentation Metrics

| Class / Metric | Validation IoU | Validation Dice |
| :--- | :---: | :---: |
| **Background / Clutter Suppression** | `0.9287` | **`0.9631`** |
| **RCC Structural Column (`Class 2`)** | `0.9711` | **`0.9854`** |
| **Door Swing & Leaf (`Class 3`)** | `0.9110` | **`0.9534`** |
| **Window / Ventilator Glazing (`Class 4`)** | `0.6398` | **`0.7803`** |
| **Structural Wall (`Class 1`, pre-caliper)** | `0.5233` | **`0.6870`** |
| **Mean Foreground (`Classes 1–4`)** | `0.7613` | **`0.8515`** |

---

## 3. Per-Stage CPU Latency Profile (`360 DPI` High-Resolution Inference)

| Pipeline Stage | `FloorPlan1` (`4524×2975 px`) | `FloorPlan2` (`3993×4661 px`) | Notes |
| :--- | :---: | :---: | :--- |
| **Stage 1: CropBox-Strict Rasterizer** | `0.14 s` | `0.37 s` | PyMuPDF `360 DPI` RGB array |
| **Stage 2: 3-Pass `RapidOCR` + Circle Scanner** | `35.49 s` | `64.78 s` | Ink-gated tiles + `90°` pass + Hough callouts |
| **Stage 3: 1D RANSAC Visual Scale Calibrator** | `0.15 s` | `0.35 s` | Extension-tick + chain midpoint consensus |
| **Stage 4A: `FloorPlanNet` ONNX Inference** | `43.22 s` | `50.62 s` | `512×512` Hann-blended ink-gated tiles |
| **Stage 4B: Classical Scanline & Column Fusion** | `5.32 s` | `4.78 s` | Scale-aware `[70..340 mm]` caliper pairing |
| **Stages 5–6: Tasks 1–4 Graph & Jamb Calipers** | `17.14 s` | `6.82 s` | Wall bridging, grid Hungarian, radial arc & parabolic jambs |
| **Total Core CV Inference Time** | **`101.46 s`** | **`127.71 s`** | Pure CPU (no GPU required) |
