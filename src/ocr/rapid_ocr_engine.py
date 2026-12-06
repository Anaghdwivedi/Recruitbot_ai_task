"""3-Stage RapidOCR (PP-OCRv4 on ONNXRuntime) Visual Text & Symbol Recognition Engine.

Operates 100% on raster pixels:
  - Pass 1: Overlapping high-DPI horizontal tile scan with NMS deduplication.
  - Pass 2: 90-degree clockwise rotated scan to capture vertical architectural dimensions
            (e.g., 5275, 3000, 18050, 125, 250) at full horizontal recognizer accuracy.
  - Pass 3: Circle/capsule border-masked direct SVTR recognizer (use_det=False) for
            single-character grid bubbles (A-Z, 1-20) and compact door/window tags (D1, W1, V1).
"""

from dataclasses import dataclass
import math
import re
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class OCRTextItem:
    """Detected visual text token in global pixel coordinates."""

    text: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    quad: List[Tuple[float, float]]          # 4-point polygon
    is_vertical: bool = False

    @property
    def cx(self) -> float:
        return 0.5 * (self.bbox[0] + self.bbox[2])

    @property
    def cy(self) -> float:
        return 0.5 * (self.bbox[1] + self.bbox[3])

    @property
    def width(self) -> float:
        return max(1.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(1.0, self.bbox[3] - self.bbox[1])


def _generate_tile_windows(length: int, tile_size: int, overlap: int) -> List[int]:
    if length <= tile_size:
        return [0]
    stride = max(64, tile_size - overlap)
    starts = list(range(0, max(1, length - tile_size + 1), stride))
    if starts[-1] + tile_size < length:
        starts.append(max(0, length - tile_size))
    return sorted(set(starts))


def _box_iou_or_containment(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> Tuple[float, float]:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0, 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    iou = inter / (area_a + area_b - inter)
    contain = inter / min(area_a, area_b)
    return iou, contain


class RapidOCREngine:
    """Singleton-cached wrapper around RapidOCR + ONNXRuntime."""

    _instance_engine = None

    def __init__(self, tile_size: int = 1600, tile_overlap: int = 200):
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        if RapidOCREngine._instance_engine is None:
            from rapidocr_onnxruntime import RapidOCR

            RapidOCREngine._instance_engine = RapidOCR(
                det_limit_side_len=1600,
                det_db_thresh=0.25,
                det_db_box_thresh=0.45,
                det_db_unclip_ratio=1.6,
            )
        self.ocr = RapidOCREngine._instance_engine

    def scan_full_plan(
        self,
        image_rgb: np.ndarray,
        include_vertical_pass: bool = True,
        min_confidence: float = 0.45,
    ) -> List[OCRTextItem]:
        """Run Pass 1 (horizontal tiles) + Pass 2 (90-deg CW vertical text pass) + NMS."""
        h, w = image_rgb.shape[:2]
        img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        candidates: List[OCRTextItem] = []

        # Pass 1: Horizontal tiled scan
        xs = _generate_tile_windows(w, self.tile_size, self.tile_overlap)
        ys = _generate_tile_windows(h, self.tile_size, self.tile_overlap)
        for y0 in ys:
            for x0 in xs:
                tile = img_bgr[y0 : y0 + self.tile_size, x0 : x0 + self.tile_size]
                # Deterministic blank-tile skip: empty white margin tiles have <0.18% ink pixels
                if float((tile[:, :, 1] < 236).mean()) < 0.0018:
                    continue
                res, _ = self.ocr(tile)
                if not res:
                    continue
                for quad_raw, txt, conf in res:
                    score = float(conf)
                    clean = str(txt).strip()
                    if score < min_confidence or not clean:
                        continue
                    quad = [(float(pt[0]) + x0, float(pt[1]) + y0) for pt in quad_raw]
                    qx = [p[0] for p in quad]
                    qy = [p[1] for p in quad]
                    bbox = (min(qx), min(qy), max(qx), max(qy))
                    # Ignore boxes severely clipped on an interior tile seam unless at image border
                    candidates.append(
                        OCRTextItem(
                            text=clean,
                            confidence=score,
                            bbox=bbox,
                            quad=quad,
                            is_vertical=False,
                        )
                    )

        # Pass 2: 90-degree clockwise rotated scan to read bottom-to-top vertical dimensions cleanly
        if include_vertical_pass:
            rot_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
            rh, rw = rot_bgr.shape[:2]  # rh = w, rw = h
            rxs = _generate_tile_windows(rw, self.tile_size, self.tile_overlap)
            rys = _generate_tile_windows(rh, self.tile_size, self.tile_overlap)
            for ry0 in rys:
                for rx0 in rxs:
                    tile = rot_bgr[ry0 : ry0 + self.tile_size, rx0 : rx0 + self.tile_size]
                    if float((tile[:, :, 1] < 236).mean()) < 0.0018:
                        continue
                    res, _ = self.ocr(tile)
                    if not res:
                        continue
                    for quad_raw, txt, conf in res:
                        score = float(conf)
                        clean = str(txt).strip()
                        if score < min_confidence or not clean:
                            continue
                        # In rotated image, keep primarily horizontal detections (which were vertical in original)
                        rqx = [float(pt[0]) for pt in quad_raw]
                        rqy = [float(pt[1]) for pt in quad_raw]
                        rw_box = max(rqx) - min(rqx)
                        rh_box = max(rqy) - min(rqy)
                        if rh_box > rw_box * 1.15:
                            continue
                        # Inverse map from 90-deg CW rotated (rx, ry) -> original (x = ry, y = h - 1 - rx)
                        quad = []
                        for pt in quad_raw:
                            rx = float(pt[0]) + rx0
                            ry = float(pt[1]) + ry0
                            ox = ry
                            oy = float(h - 1) - rx
                            quad.append((ox, oy))
                        qx = [p[0] for p in quad]
                        qy = [p[1] for p in quad]
                        bbox = (min(qx), min(qy), max(qx), max(qy))
                        candidates.append(
                            OCRTextItem(
                                text=clean,
                                confidence=score,
                                bbox=bbox,
                                quad=quad,
                                is_vertical=True,
                            )
                        )

        return self._nms_merge(candidates)

    @staticmethod
    def _nms_merge(items: List[OCRTextItem]) -> List[OCRTextItem]:
        """Deduplicate overlapping detections across tile seams and rotation passes."""
        if not items:
            return []

        def rank_key(it: OCRTextItem) -> float:
            # Slightly boost crisp alphanumeric/numeric tokens over garbled symbols
            alnum_bonus = 0.04 if any(c.isalnum() for c in it.text) else 0.0
            return it.confidence + alnum_bonus

        ordered = sorted(items, key=rank_key, reverse=True)
        kept: List[OCRTextItem] = []
        for cand in ordered:
            duplicate = False
            for prev in kept:
                iou, contain = _box_iou_or_containment(cand.bbox, prev.bbox)
                if iou > 0.42:
                    duplicate = True
                    break
                if contain > 0.78 and (cand.text == prev.text or cand.text in prev.text or prev.text in cand.text):
                    duplicate = True
                    break
            if not duplicate:
                kept.append(cand)
        return kept

    def recognize_symbol_crop(
        self,
        crop_rgb: np.ndarray,
        mask_circle_border: bool = True,
        try_rotations: bool = False,
        allow_det_fallback: bool = True,
    ) -> Tuple[str, float]:
        """Pass 3: Direct SVTR recognition on a cropped grid bubble or door/window tag ROI."""
        if crop_rgb is None or crop_rgb.size == 0:
            return "", 0.0

        h, w = crop_rgb.shape[:2]
        gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)

        if mask_circle_border and min(h, w) >= 12:
            # Erase outer circular ring and connected leader ticks touching the perimeter
            work = gray.copy()
            cy, cx = h * 0.5, w * 0.5
            radius = 0.5 * min(h, w)
            yy, xx = np.ogrid[:h, :w]
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            work[dist >= radius * 0.76] = 255
        else:
            work = gray.copy()

        # Pad with clean white margin and upscale for crisp SVTR 48px-height input
        pad = max(8, int(0.28 * max(h, w)))
        padded = cv2.copyMakeBorder(work, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        scale = max(1.5, 64.0 / max(12, padded.shape[0]))
        resized = cv2.resize(padded, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        bgr_patch = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)

        rotations = [0, 90, 270] if try_rotations else [0]
        best_txt, best_conf = "", 0.0

        for ang in rotations:
            if ang == 90:
                test_img = cv2.rotate(bgr_patch, cv2.ROTATE_90_CLOCKWISE)
            elif ang == 270:
                test_img = cv2.rotate(bgr_patch, cv2.ROTATE_90_COUNTERCLOCKWISE)
            else:
                test_img = bgr_patch

            # Direct recognizer mode (use_det=False) avoids DBNet dropping 1-char glyphs!
            rec_res, _ = self.ocr(test_img, use_det=False, use_cls=True, use_rec=True)
            if rec_res:
                for entry in rec_res:
                    txt, score = str(entry[0]).strip(), float(entry[1])
                    if score > best_conf and txt:
                        best_txt, best_conf = txt, score

            # Fallback with detector if direct recognizer confidence is weak (grid bubbles only)
            if allow_det_fallback and best_conf < 0.65:
                det_res, _ = self.ocr(test_img, use_det=True, use_cls=True, use_rec=True)
                if det_res:
                    for _, txt, score in det_res:
                        t, s = str(txt).strip(), float(score)
                        if s > best_conf and t:
                            best_txt, best_conf = t, s

        return best_txt, best_conf

    def scan_opening_callout_circles(
        self,
        image_rgb: np.ndarray,
        existing_items: List[OCRTextItem],
        dpi: int = 360,
    ) -> List[OCRTextItem]:
        """Detect small circular D/W callout tags (e.g. D3, W1, V1, SW1) via HoughCircles,
        erase the enclosing circle border, and recognize with strict anti-hallucination guardrails.
        """
        strict_tag_re = re.compile(
            r"^(?:D[1-9]\d*'?|W[1-9]\d*|V[1-9]\d*|KW\d*|SD\d*|SW\d*|MD|TD|RJ\d*|CG)$"
        )
        h, w = image_rgb.shape[:2]
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        scale_f = dpi / 360.0

        min_r = max(9, int(round(11 * scale_f)))
        max_r = max(min_r + 6, int(round(29 * scale_f)))
        blurred = cv2.GaussianBlur(gray, (3, 3), 0.7)

        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.0,
            minDist=max(16, int(round(20 * scale_f))),
            param1=85,
            param2=20,
            minRadius=min_r,
            maxRadius=max_r,
        )
        if circles is None:
            return []

        ink_dark = (gray < 215).astype(np.uint8)
        angles = np.linspace(0, 2 * np.pi, 28, endpoint=False)
        recovered: List[OCRTextItem] = []

        for c in circles[0]:
            cx, cy, r = float(c[0]), float(c[1]), float(c[2])
            # Skip if an existing high-confidence opening tag is already centered in this circle
            if any(
                math.hypot(it.cx - cx, it.cy - cy) <= r * 0.80
                and strict_tag_re.match(it.text.strip().strip("()[]{}").upper())
                for it in existing_items
            ):
                continue

            # Guardrail A: Verify genuine closed circular perimeter ring (>= 20/28 angles)
            ring_hits = 0
            for ang in angles:
                for dr in (-1.5, 0.0, 1.5):
                    px = int(round(cx + (r + dr) * math.cos(ang)))
                    py = int(round(cy + (r + dr) * math.sin(ang)))
                    if 0 <= px < w and 0 <= py < h and ink_dark[py, px] > 0:
                        ring_hits += 1
                        break
            if ring_hits < 20:
                continue

            # Guardrail B: Interior must contain crisp character ink (not empty stove burner or solid dot)
            ix0, iy0 = max(0, int(round(cx - 0.55 * r))), max(0, int(round(cy - 0.55 * r)))
            ix1, iy1 = min(w, int(round(cx + 0.55 * r))), min(h, int(round(cy + 0.55 * r)))
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            inner_frac = float(ink_dark[iy0:iy1, ix0:ix1].mean())
            if not (0.04 <= inner_frac <= 0.52):
                continue

            x0, y0 = max(0, int(round(cx - r))), max(0, int(round(cy - r)))
            x1, y1 = min(w, int(round(cx + r))), min(h, int(round(cy + r)))
            raw_txt, conf = self.recognize_symbol_crop(
                image_rgb[y0:y1, x0:x1],
                mask_circle_border=True,
                try_rotations=False,
                allow_det_fallback=False,
            )
            cleaned = re.sub(r"[^A-Za-z0-9']", "", raw_txt.strip()).upper()
            # Guardrail C: Strict architectural schedule tag grammar + high confidence (>= 0.84)
            if conf >= 0.84 and strict_tag_re.match(cleaned):
                bbox = (float(x0), float(y0), float(x1), float(y1))
                quad = [(bbox[0], bbox[1]), (bbox[2], bbox[1]), (bbox[2], bbox[3]), (bbox[0], bbox[3])]
                recovered.append(
                    OCRTextItem(
                        text=cleaned,
                        confidence=conf,
                        bbox=bbox,
                        quad=quad,
                        is_vertical=False,
                    )
                )

        return recovered
