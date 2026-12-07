# Architectural Wall Detection, Grid Measurement & Opening Analysis — Methodology & Documentation

## 1. Executive Summary & Core Design Philosophy

This solution implements an end-to-end **100% Pixel-Based Computer Vision, Multi-Task Deep Learning (`FloorPlanNet`), Visual OCR (`RapidOCR` / `PP-OCRv4` on `ONNXRuntime`), and Computational Geometry** pipeline to solve **Tasks 1, 2, 3, and 4** on 2D architectural floor plans.

### Key Architectural Guarantees
1. **Strict 100% Pixel-Only Runtime Boundary**:
   At Stage 1 (`src/ingestion/rasterizer.py`), any input `.pdf` page is rendered strictly within its visible `CropBox` (`page.rect`, honoring page rotation such as `270°` in `FloorPlan2.pdf`) into a flat RGB pixel array (`np.ndarray`) at `360 DPI` (`5.0 px/pt`). **No AutoCAD layer names (`sfc_Wall`, `sfc_Door`, etc.), vector paths, or out-of-cropbox door/window schedules are read at runtime.** Verified by `tests/test_end_to_end_and_png_invariance.py`, passing a flattened `.png` raster produces **100% identical** scale calibration, wall counts, grid totals, and door/window measurements as passing the original `.pdf`.
2. **Unified Zero-Hardcoding Codebase**:
   The exact same code (`src/pipeline.py`) processes `FloorPlan1.pdf`, `FloorPlan2.pdf`, and unseen CAD or monochrome floor plans without any hardcoded coordinates, dimensions, scale factors, or file-name conditionals.

---

## 2. Stage-by-Stage Technical Approach

### Stage 1 & 2: High-DPI Rasterization & 3-Pass `RapidOCR + ONNXRuntime` Engine (`src/ocr/rapid_ocr_engine.py`)
Standard single-pass full-page OCR downscales `~4500×3000 px` floor plans to `960 px`, shrinking `2 mm` CAD digits (`125`, `250`) to unreadable `3 px` glyphs and missing `90°` rotated vertical dimensions and 1-character circles. We solve this with a 3-pass visual pipeline running `PP-OCRv4` (`DBNet++` + orientation classifier + `SVTR-LCNet`) on Intel-accelerated `ONNXRuntime`:
- **Pass 1 (Overlapping High-DPI Tile Scan)**: Scans `1600×1600 px` overlapping tiles (`200 px` overlap) at native resolution with polygon Non-Maximum Suppression (`IoU > 0.42`).
- **Pass 2 (`90°` Clockwise Vertical Dimension Scan)**: Rotates the image `90°` CW so bottom-to-top vertical dimension strings (`5275`, `3000`, `18050`, `3625`) become upright horizontal text for high-confidence recognition, inverse-mapping bounding boxes back to global coordinates.
- **Pass 3 (Circle-Border Masking + Direct Recognizer `use_det=False`)**: For Hough-detected grid bubbles (`(A)–(J)`, `(1)–(7)`), erases the circular border ring (`r ≥ 0.76 R`) and invokes the `SVTR` recognizer directly without scene-text detection, preventing single characters (`I`, `1`, `A`) from being dropped.

### Stage 3: Visual Dimension-Tick 1D RANSAC Self-Calibration (`src/calibration/scale_calibrator.py`)
Relying on nominal title-block scale text is unsafe when drawings are plotted with AutoCAD *"Fit to paper"*:
- `FloorPlan1.pdf` is plotted at **1:150.00** (`10.5833 mm/px` at `360 DPI`), whereas
- `FloorPlan2.pdf` is plotted at **1:90.00** (`6.3500 mm/px` at `360 DPI`), even though its cropped-out title block states `1:100` (which would cause an `11.1%` measurement error!).

Our calibrator combines two purely visual geometric estimators:
1. **Direct Extension-Tick Span Matching**: Extracts orthogonal dimension lines via directional morphological opening (`35×1` and `1×35` kernels), locates perpendicular extension-tick peaks bracketing each numeric OCR token $V_{\text{mm}}$, and forms scale observations $s_k = V_{\text{mm}} / (x_{\text{right}} - x_{\text{left}})$.
2. **Collinear Dimension-Chain Midpoint Differential**: Along chained dimension rows/columns $(V_1, V_2, \dots, V_m)$, adjacent centered dimension labels satisfy:
   $$(c_{i+1} - c_i) \cdot s = \frac{V_i + V_{i+1}}{2}$$
3. **Span-Weighted 1D RANSAC + Total Least Squares**: Recovers `10.5885 mm/px` (`1:150.07`, **0.047% error**) on `FloorPlan1.pdf` and `6.3466 mm/px` (`1:89.95`, **0.054% error**) on `FloorPlan2.pdf`.

### Stage 4: Trained Multi-Task `FloorPlanNet` (`PyTorch` + `ONNXRuntime`) & Classical CV Fusion
- **Architecture (`src/models/floorplan_net.py`)**: A `1.11M`-parameter **6-Channel Residual U-Net with ASPP (`dilations = 1, 2, 4, 8`) and Squeeze-and-Excitation channel attention**, taking `[R, G, B, Inverted_Gray, |Sobel_X|, |Sobel_Y|]` tiles and predicting:
  1. **5-Class Semantic Segmentation** (`Background/Clutter`, `Wall`, `RCC Column`, `Door Assembly`, `Window/Ventilator`), trained with Class-Balanced Cross-Entropy + Multiclass Soft-Dice Loss.
  2. **Normalized Wall Euclidean Distance Transform (EDT)** (`Smooth L1 Loss`).
- **Training & Validation (`src/training/trainer.py`)**: Trained on hybrid procedural synthetic floor plans (containing hard-negative furniture, stairs, dashed grids, cyan framing lines, and dimension ticks, plus 25% greyscale augmentation) and multi-scale augmented crops, achieving **`Mean Foreground Dice = 0.8515`** (`Column Dice = 0.9854`, `Door Dice = 0.9534` [peaked `0.9620`], `Window Dice = 0.7898`, `Wall Dice = 0.6870`) and exported to `models/floorplan_net.onnx`.
- **Scale-Aware Parallel-Face Scanline Pairing (`src/cv/classical_features.py`)**: Pairs opposing horizontal and vertical wall boundary strokes strictly within physical caliper bounds $[70\text{ mm}, 340\text{ mm}] / s$ (`idx += 2` pair consumption so room interiors and plumbing shafts $\ge 600\text{ mm}$ are never over-bridged), closes diagonal hatch lines inside `RCC Columns`, and suppresses outer window-sill/chajja shadow strips.

### Stage 5 & 6: Task-Specific Geometric Reasoning

#### Task 1 — Wall Detection, Thickness Classification & Opening Bridging (`src/tasks/task1_walls.py`)
- **Profile-Based Thickness Splitting**: Smooths perpendicular caliper thickness along each primitive with a `17 px` median filter, snaps to the active metric architectural thickness palette (`75 mm → Orange #F57C00`, `115/125 mm → Red #E53935`, `150 mm → Blue #1E88E5`, `200 mm → Purple #8E24AA`, `230/250 mm → Green #1B8A3D`, `300 mm → Teal #00897B`), and splits components if thickness steps mid-run for $\ge 240\text{ mm}$. Every detected class (including intermediate `200 mm` purple wall segments such as `FloorPlan1` along `Grid F` between Entrance Lobby and Triple Seater Room) is explicitly tabulated in both `Task1_Wall_Measurements.csv` and `Task1_Thickness_Class_Summary.csv` / Excel sheet `Task1_Thickness_Classes`.
- **Mandatory Opening & Inline-Column Bridging**: Collinear wall primitives of matching thickness class are merged into a continuous `DetectedWall` (`WL-001..WL-N`) across:
  - Inline **RCC Columns**,
  - **Doors, Windows, Ventilators, Jalis, and Gates** (including doors pinned between a wall end and an RCC column or perpendicular T-wall face!),
  - While explicitly **blocking** false bridges across open hallways, lightwells, and corridors (such as `FloorPlan1`'s `2400 MM WIDE CORRIDOR`) bounded at both ends by perpendicular corridor walls unless an on-axis hinged door leaf + radial swing arc (single-leaf $\le 1,380\text{ mm}$ or symmetric double-leaf $1,100\text{–}2,650\text{ mm}$ such as `D1`) is geometrically verified.
- Thus a `5,000 mm` wall containing a `900 mm` door is always reported at its full `5,000 mm` length (verified by `tests/test_task1_bridging.py`).

#### Task 2 — Grid-Wise Wall Length Calculation (`src/cv/symbol_detectors.py`, `src/tasks/task2_grids.py`)
- **Margin Grid Bubble & Leader-Elbow Tracing**: Locates outer-margin circular grid bubbles (`HoughCircles` + 36-angle ring verification), disambiguates `'I' ↔ '1'` by band sequence context, traces bent leader polylines inward past `45°/90°` elbow jogs (solving `FloorPlan2.pdf`'s `75 mm` twin grids `A/B`, `C/D`, `F/G`, `1/2`), and assigns labels via Hungarian bipartite matching (`scipy.optimize.linear_sum_assignment`) onto spanning cyan/dashed grid peaks.
- **Centerline-Aware Wall Projection**: Maps parallel walls within column-eccentricity tolerance (`half_thickness + 215 mm`) and resolves closely spaced `75 mm` twin grids by **minimum centerline distance**, preventing physical double-counting. Outputs separate tables and subtotals for **Numbered Grid Lines** and **Alphabetical Grid Lines**.

#### Task 3 & Task 4 — Two-Factor Deterministic Anti-Hallucination Guardrails (`src/tasks/task3_openings.py`, `src/tasks/task4_widths.py`)
- **Zero-Hallucination Two-Factor Consensus**: Neither `FloorPlanNet` nor `RapidOCR` can emit an opening on its own — every candidate opening must pass classical geometric verification:
  1. **Serra Morphological Reconstruction for Windows**: Seeds horizontal/vertical glazing with `MORPH_OPEN(11, 1)` (rejecting 1-px perpendicular section lines) and reconstructs exact un-eroded endpoints (`dilate(seed) ∩ raw_glazing`), bridging central casement mullions up to `190 mm` so double-panel `1,800 mm` `W1` windows stay unified (`25/25` windows in `FloorPlan1` and `19/19` windows in `FloorPlan2` hit exact modular widths!).
  2. **ISO/IS Hinged-Leaf + Intermediate-Angle (`20°–70°`) Radial Swing-Arc Verifier & Niche Envelope Clamper**: Verifies both a perpendicular hinged leaf segment ($\ge 38\%$ coverage) and curved swing-arc ink along intermediate circular angles $20^\circ\text{–}70^\circ$ ($\ge 35\%$ coverage; rectangular furniture tables/beds score $0$), while clamping wide recessed wall niches (`>1,600 mm`) strictly to the door's true physical swing envelope.
  3. **Hough-Circle Callout Scanner with Strict Grammar Guardrail**: Detects interior callout circles (`r = 11–29 px`), erases the circular ring (`r ≥ 0.76 R`), and runs direct `SVTR` recognition (`use_det=False`) gated by regex `^(D[1-9]\d*'?|W[1-9]\d*|V[1-9]\d*|KW\d*|SD\d*|SW\d*|MD|TD|RJ\d*|CG)$` and `conf ≥ 0.84`.
  4. **3-Point Parabolic Sub-Pixel Jamb Stroke-Centerline Caliper (Task 4)**: Fits a quadratic peak interpolator $\delta = \frac{g(k-1)-g(k+1)}{2(g(k-1)-2g(k)+g(k+1))}$ on perpendicular jamb-cap intensity profiles (`~2.4 mm` raw sub-pixel MAE on `FloorPlan2`).

---

## 3. Quantitative Results Summary

| Metric | `FloorPlan1.pdf` (Boys Hostel) | `FloorPlan2.pdf` (Principal Residence) |
| :--- | :--- | :--- |
| **Runtime (4-Core CPU, Full Tasks 1–4)** | **`106.1 s`** (with blank-tile ink gating) | **`122.9 s`** (with blank-tile ink gating) |
| **Calibrated Pixel Scale** | `10.5885 mm/px` (`1:150.07`, **0.05% err**) | `6.3466 mm/px` (`1:89.95`, **0.05% err**) |
| **Task 1: Continuous Walls** | `57` walls (`281,742 mm` total span) | `31` walls (`137,013 mm` total span) |
| **Primary Wall Classes** | `125 mm` (Red), `250 mm` (Green) | `125 mm` (Red), `250 mm` (Green) |
| **Task 2: Numbered Grids** | `4` grids (`1–4`): **`122,445.8 mm`** | `7` grids (`1–7`): **`52,175.1 mm`** |
| **Task 2: Alphabetical Grids** | `10` grids (`A–J`): **`107,796.8 mm`** | `8` grids (`A–H`): **`61,274.9 mm`** |
| **Task 3 & 4: Detected Doors** | `28` unique instances (`D1..D28`) | `12` unique instances (`D1..D12`) |
| **Task 3 & 4: Detected Windows/Vents** | `25/25` exact widths (`1800, 900, 600, 2400 mm`) | `18/18` exact widths (`2100, 1800, 1500, 900, 600 mm`) |

---

## 4. Assumptions & Known Limitations

1. **Orthogonal 2D Plan Geometry**: Walls and grid lines are assumed to be predominantly axis-aligned (`0°` and `90°` after page rotation normalization). Curved or arbitrary-angle diagonal walls would require generalized medial-axis polyline fitting rather than H/V directional pairing.
2. **Visible Dimension Strings for Uncalibrated Inputs**: Automatic visual scale self-calibration assumes at least 3–4 legible millimetre dimension strings (`300–35,000 mm`) with extension ticks exist on the plan; if a cropped sketch has zero dimension labels, a manual `mm_per_px` fallback parameter would be needed.
3. **Twin Eccentric Grid Disambiguation**: When two parallel structural grid lines lie `< 180 mm` apart (such as `FloorPlan2.pdf`'s `75 mm` twin grids `(A, B)`, `(C, D)`, `(F, G)`, `(1, 2)`), each wall is attributed to the single grid line closest to its structural centerline so physical masonry length is never double-counted across twin grids.
4. **High-level Cased/Uncased Opening Ambiguity**: Unlabeled interior archways wider than `1,580 mm` without door swing arcs or glazing lines are treated as open circulation passages/corridors rather than doors.
5. **Blueprint Grid Orientation Convention (Numbered vs. Alphabetical Axes)**: While the generic assignment prompt text mentions *"numbered vertical grid lines and alphabetical horizontal grid lines"*, both actual architectural CAD drawings (`FloorPlan1.pdf` and `FloorPlan2.pdf`) follow the blueprint's printed grid convention: **numbered horizontal grid lines** (`1–4` on `FloorPlan1`, `1–7` on `FloorPlan2`) and **alphabetical vertical grid lines** (`A–J` on `FloorPlan1`, `A–H` on `FloorPlan2`). Our grid detector (`src/cv/symbol_detectors.py`) is **100% orientation-agnostic** — it classifies every grid line strictly by its recognized bubble label (`0–9 → Numbered`, `A–Z → Alphabetical`) regardless of axis orientation, and exports separate subtotals and standalone tables (`Task2_Numbered_Grids.csv`, `Task2_Alphabetical_Grids.csv`, and separated Excel sheets) for Numbered vs. Alphabetical grids.
6. **Extended Metric Wall Thickness Classes (`200 mm` Purple / `75 mm` Orange / `300 mm` Teal)**: In addition to the prompt's illustrative `125 mm` (Red), `150 mm` (Blue), and `250 mm` (Green) classes, our parallel-face scanline caliper supports intermediate standard metric classes (`75, 200, 300 mm`) when rasterized double-line wall clearance falls closer to an intermediate bucket (for example, the `200 mm` purple segments `WL-046` / `WL-047` measuring `~222 mm` inner stroke span along `Grid F` between Entrance Lobby and Triple Seater Room in `FloorPlan1`). All active classes are explicitly reported in the Task 1 visual legend, `Task1_Wall_Measurements.csv`, `Task1_Thickness_Class_Summary.csv`, and the `Task1_Thickness_Classes` Excel sheet.
7. **External Collapsible Security Gates (`CG`) / Rolling Shutters vs. Hinged Doors (`MD`)**: Tandem entrance assemblies (such as the main entrance at the bottom of `ENT. LOBBY` between `Grids E–F` on `Grid 4` in `FloorPlan1`, which pairs an inner hinged double door `MD` with an outer zig-zag collapsible security gate `CG`) do not exhibit standard quarter-circle swing arcs on the collapsible grille itself. To prevent furniture, stairs, or decorative grilles from hallucinating false doors, our two-factor detector requires hinged radial swing-arc geometry (`20°–70°`) for untagged doors, and only catalogs non-swinging collapsible gates (`CG`) or sliding shutters (`SD`) when an explicit high-confidence schedule callout tag (`(CG)` / `(SD)`) is visually anchored directly on the host wall throat; untagged external collapsible gates or rolling shutters outside structural wall throats are excluded from standard hinged-door counts.
8. **Aspect-Ratio-Adaptive Top-Right Legends & AutoCAD Background-Mask Pill Badges (`src/reporting/annotator.py`)**: Because `FloorPlan2.pdf` has a wide blank right-hand sheet margin (`4661×3993 px`, where building grids `A–H` end near `x ≈ 3770 px` while the sheet title sits at `x ≈ 4644 px`), the unified annotator anchors the top-right legend card snugly adjacent to the upper-body drawing envelope inside generous `56 px` canvas and `18 pt` PDF sheet margins so it is never detached or cropped out. Every callout pill renders an opaque solid-white interior plus a `+4 px` pure-white outer background-mask knockout cushion (`cv2.integral` ink-repulsion steered) so labels remain crisp at `100%` full-page zoom even in dense toilet/guard-room clusters (`DETAIL - A`, `DETAIL - B`, `GUARD ROOM / TOILET`).
