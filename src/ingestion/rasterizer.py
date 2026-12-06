"""Stage 1 Ingestion: Strict CropBox-clipped PDF-to-RGB rasterizer and image loader.

Guarantees a 100% pixel-only runtime boundary: PDFs are immediately rendered to a flat
8-bit RGB NumPy array (respecting page CropBox and page rotation), identical to loading
a PNG/JPG/TIFF raster image. No PDF vector layers or text streams are returned.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import cv2
import pymupdf as fitz
import numpy as np

from src.config import DEFAULT_RENDER_DPI


@dataclass
class RasterizedPlan:
    """Container for a flat RGB floor plan image and basic raster dimensions."""

    name: str
    source_path: Path
    image_rgb: np.ndarray  # H x W x 3 uint8
    dpi: int
    width_px: int
    height_px: int

    @property
    def image_bgr(self) -> np.ndarray:
        return cv2.cvtColor(self.image_rgb, cv2.COLOR_RGB2BGR)


def load_floorplan_raster(
    input_path: Union[str, Path],
    dpi: int = DEFAULT_RENDER_DPI,
    page_index: int = 0,
) -> RasterizedPlan:
    """Load a PDF page or raster image (.png/.jpg/.tif) strictly as an RGB pixel array."""
    path = Path(input_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Floor plan file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        doc = fitz.open(str(path))
        if page_index >= len(doc):
            doc.close()
            raise IndexError(f"Page index {page_index} out of range for {path.name}")
        page = doc[page_index]
        # Render strictly the visible page.rect (CropBox with page.rotation applied)
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB, alpha=False)
        img_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
        doc.close()
    elif suffix in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}:
        raw = np.fromfile(str(path), dtype=np.uint8)
        img_bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError(f"Could not decode raster image: {path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError(f"Unsupported input file format '{suffix}' for {path}")

    h, w = img_rgb.shape[:2]
    return RasterizedPlan(
        name=path.stem,
        source_path=path,
        image_rgb=img_rgb,
        dpi=dpi,
        width_px=w,
        height_px=h,
    )
