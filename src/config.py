"""Central configuration and architectural constants (100% plan-agnostic)."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# High-resolution rasterization DPI (5.0 px/pt -> 125mm wall is ~12-20px wide)
DEFAULT_RENDER_DPI: int = 360

# Standard architectural masonry/RCC wall thicknesses in mm (Indian IS / Metric CAD standards)
STANDARD_WALL_THICKNESSES_MM: Tuple[int, ...] = (75, 100, 115, 125, 150, 200, 230, 250, 300)

# Primary thickness colour mapping (RGB tuples & Hex) aligned with Assignment Task 1:
# 125 mm -> Red, 150 mm -> Blue, 230/250 mm -> Green, plus high-contrast auxiliary colours
THICKNESS_COLORS_RGB: Dict[int, Tuple[int, int, int]] = {
    75: (251, 140, 0),     # Amber/Orange
    100: (245, 124, 0),    # Deep Orange
    115: (229, 57, 53),    # Red
    125: (229, 57, 53),    # Red (#E53935)
    150: (30, 136, 229),   # Blue (#1E88E5)
    200: (142, 36, 170),   # Purple (#8E24AA)
    230: (46, 125, 50),    # Green (#2E7D32)
    250: (27, 138, 61),    # Green (#1B8A3D)
    300: (0, 137, 123),    # Teal (#00897B)
}

FALLBACK_PALETTE_RGB: Tuple[Tuple[int, int, int], ...] = (
    (216, 27, 96),
    (57, 73, 171),
    (0, 172, 193),
    (124, 179, 66),
    (109, 76, 65),
)


def get_thickness_color_rgb(thickness_mm: int) -> Tuple[int, int, int]:
    """Return consistent RGB colour for a classified wall thickness in mm."""
    if thickness_mm in THICKNESS_COLORS_RGB:
        return THICKNESS_COLORS_RGB[thickness_mm]
    nearest = min(STANDARD_WALL_THICKNESSES_MM, key=lambda t: abs(t - thickness_mm))
    if abs(nearest - thickness_mm) <= 15:
        return THICKNESS_COLORS_RGB[nearest]
    idx = abs(int(round(thickness_mm))) % len(FALLBACK_PALETTE_RGB)
    return FALLBACK_PALETTE_RGB[idx]


def get_thickness_color_bgr(thickness_mm: int) -> Tuple[int, int, int]:
    """Return OpenCV BGR colour tuple for a classified wall thickness in mm."""
    r, g, b = get_thickness_color_rgb(thickness_mm)
    return (b, g, r)


def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    """Convert RGB tuple to #RRGGBB hex string."""
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


# FloorPlanNet 5-class semantic segmentation schema
SEG_CLASSES: Dict[int, str] = {
    0: "background",
    1: "wall",
    2: "column",
    3: "door",
    4: "window",
}


@dataclass
class PipelineConfig:
    """Runtime configuration for the pure-CV floor plan analysis pipeline."""

    render_dpi: int = DEFAULT_RENDER_DPI
    ocr_tile_size: int = 1280
    ocr_tile_overlap: int = 256
    dl_tile_size: int = 512
    dl_tile_overlap: int = 96
    use_tta: bool = False
    min_wall_length_mm: float = 240.0
    min_wall_thickness_mm: float = 70.0
    max_wall_thickness_mm: float = 340.0
    max_opening_bridge_mm: float = 4200.0
    grid_alignment_extra_tol_mm: float = 215.0
    model_onnx_path: Path = field(default_factory=lambda: MODELS_DIR / "floorplan_net.onnx")
    model_pt_path: Path = field(default_factory=lambda: MODELS_DIR / "floorplan_net_best.pt")
