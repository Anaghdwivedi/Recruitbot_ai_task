"""Tiled Hann-Window Blended Inference Engine for FloorPlanNet (ONNXRuntime / PyTorch).

Runs 100% on raster RGB images, producing full-resolution 5-class probability maps
(background, wall, column, door, window) and normalized wall distance-transform maps.
"""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src.models.floorplan_net import FloorPlanNet, build_6channel_input


@dataclass
class FloorPlanNetPrediction:
    """Full-resolution pixel predictions from FloorPlanNet."""

    probs: np.ndarray      # (5, H, W) float32 softmax probabilities
    seg_mask: np.ndarray   # (H, W) uint8 argmax class IDs [0..4]
    dist_map: np.ndarray   # (H, W) float32 normalized wall EDT [0..1]

    @property
    def wall_prob(self) -> np.ndarray:
        return self.probs[1]

    @property
    def column_prob(self) -> np.ndarray:
        return self.probs[2]

    @property
    def door_prob(self) -> np.ndarray:
        return self.probs[3]

    @property
    def window_prob(self) -> np.ndarray:
        return self.probs[4]


def _make_2d_hann_weight(size: int) -> np.ndarray:
    w1d = np.hanning(size + 2)[1:-1].astype(np.float32)
    w1d = np.maximum(w1d, 0.08)
    return np.outer(w1d, w1d).astype(np.float32)


def _tile_starts(length: int, tile_size: int, overlap: int) -> list[int]:
    if length <= tile_size:
        return [0]
    stride = max(64, tile_size - overlap)
    pos = list(range(0, max(1, length - tile_size + 1), stride))
    if pos[-1] + tile_size < length:
        pos.append(length - tile_size)
    return sorted(set(pos))


class FloorPlanPredictor:
    """Accelerated ONNXRuntime (preferred) or PyTorch tiled predictor."""

    def __init__(
        self,
        onnx_path: Optional[Path] = None,
        pt_path: Optional[Path] = None,
        tile_size: int = 512,
        tile_overlap: int = 192,
        use_tta: bool = True,
    ):
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.use_tta = use_tta
        self.ort_session = None
        self.pt_model: Optional[FloorPlanNet] = None

        if onnx_path is not None and Path(onnx_path).exists():
            import onnxruntime as ort

            # Prefer dynamically quantized INT8/UINT8 ONNX graph if verified & available alongside FP32 ONNX
            quant_candidate = Path(onnx_path).with_name(Path(onnx_path).stem + "_quant.onnx")
            active_onnx = quant_candidate if quant_candidate.exists() else Path(onnx_path)

            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = min(4, max(1, os.cpu_count() or 4))
            sess_opts.enable_cpu_mem_arena = False
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.ort_session = ort.InferenceSession(
                str(active_onnx),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
        elif pt_path is not None and Path(pt_path).exists():
            ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
            base_ch = int(ckpt.get("base_ch", 32)) if isinstance(ckpt, dict) else 32
            model = FloorPlanNet(in_channels=6, num_classes=5, base_ch=base_ch)
            state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
            model.load_state_dict(state)
            model.eval()
            self.pt_model = model
        else:
            raise FileNotFoundError(
                f"Neither ONNX model ({onnx_path}) nor PyTorch checkpoint ({pt_path}) found."
            )

    def _forward_batch(self, batch_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run forward pass on (B, 6, T, T) float32 -> softmax probs (B, 5, T, T), dist (B, 1, T, T)."""
        if self.ort_session is not None:
            try:
                logits, dist = self.ort_session.run(None, {"input": batch_x})
            except Exception:
                if batch_x.shape[0] <= 1:
                    raise
                # Automatic micro-batch fallback if host contiguous RAM is transiently tight
                logits_parts, dist_parts = [], []
                for idx_b in range(batch_x.shape[0]):
                    lg_i, dt_i = self.ort_session.run(None, {"input": batch_x[idx_b : idx_b + 1]})
                    logits_parts.append(lg_i)
                    dist_parts.append(dt_i)
                logits = np.concatenate(logits_parts, axis=0)
                dist = np.concatenate(dist_parts, axis=0)
            # Numerically stable softmax
            shifted = logits - np.max(logits, axis=1, keepdims=True)
            exp_l = np.exp(shifted)
            probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
            return probs.astype(np.float32), dist.astype(np.float32)

        assert self.pt_model is not None
        with torch.no_grad():
            tx = torch.from_numpy(batch_x)
            logits_t, dist_t = self.pt_model(tx)
            probs_t = torch.softmax(logits_t, dim=1)
            return probs_t.numpy().astype(np.float32), dist_t.numpy().astype(np.float32)

    def predict(self, image_rgb: np.ndarray, batch_size: int = 8) -> FloorPlanNetPrediction:
        """Run seamless Hann-blended sliding-window prediction on arbitrary-sized RGB floor plan."""
        orig_h, orig_w = image_rgb.shape[:2]
        ts = self.tile_size
        pad_h = max(0, ts - orig_h)
        pad_w = max(0, ts - orig_w)
        if pad_h > 0 or pad_w > 0:
            work_rgb = np.pad(
                image_rgb,
                ((0, pad_h), (0, pad_w), (0, 0)),
                mode="constant",
                constant_values=255,
            )
        else:
            work_rgb = image_rgb

        h, w = work_rgb.shape[:2]
        feat_full = build_6channel_input(work_rgb)

        prob_acc = np.zeros((5, h, w), dtype=np.float32)
        dist_acc = np.zeros((h, w), dtype=np.float32)
        weight_acc = np.zeros((h, w), dtype=np.float32)
        hann = _make_2d_hann_weight(ts)

        xs = _tile_starts(w, ts, self.tile_overlap)
        ys = _tile_starts(h, ts, self.tile_overlap)
        all_coords = [(x0, y0) for y0 in ys for x0 in xs]

        # Deterministic Blank-Tile Guardrail: pure white/empty margin tiles (<0.25% ink pixels)
        # cannot contain structural walls, columns, doors, or windows -> assign exact background
        # probability [1,0,0,0,0] directly (eliminates neural hallucinations in blank margins & speeds up!)
        active_coords: list[tuple[int, int]] = []
        for x0, y0 in all_coords:
            inv_gray_tile = feat_full[3, y0 : y0 + ts, x0 : x0 + ts]
            if float((inv_gray_tile > 0.08).mean()) < 0.0025:
                prob_acc[0, y0 : y0 + ts, x0 : x0 + ts] += hann
                weight_acc[y0 : y0 + ts, x0 : x0 + ts] += hann
            else:
                active_coords.append((x0, y0))

        for i in range(0, len(active_coords), batch_size):
            chunk = active_coords[i : i + batch_size]
            tiles = np.stack([feat_full[:, y0 : y0 + ts, x0 : x0 + ts] for x0, y0 in chunk], axis=0)
            probs_0, dist_0 = self._forward_batch(tiles)

            if self.use_tta:
                # Horizontal flip TTA (ch 4 = |Gx| and ch 5 = |Gy| stay invariant under H/V flips!)
                tiles_hf = tiles[:, :, :, ::-1].copy()
                probs_hf, dist_hf = self._forward_batch(tiles_hf)
                probs_hf = probs_hf[:, :, :, ::-1]
                dist_hf = dist_hf[:, :, :, ::-1]

                # 90-degree rotation TTA (swap |Gx| ch4 and |Gy| ch5!)
                tiles_r90 = np.rot90(tiles, k=1, axes=(2, 3)).copy()
                tiles_r90[:, [4, 5]] = tiles_r90[:, [5, 4]]
                probs_r90, dist_r90 = self._forward_batch(tiles_r90)
                probs_r90 = np.rot90(probs_r90, k=-1, axes=(2, 3))
                dist_r90 = np.rot90(dist_r90, k=-1, axes=(2, 3))

                probs_b = (probs_0 + probs_hf + probs_r90) / 3.0
                dist_b = (dist_0 + dist_hf + dist_r90) / 3.0
            else:
                probs_b, dist_b = probs_0, dist_0

            for idx, (x0, y0) in enumerate(chunk):
                prob_acc[:, y0 : y0 + ts, x0 : x0 + ts] += probs_b[idx] * hann[None, :, :]
                dist_acc[y0 : y0 + ts, x0 : x0 + ts] += dist_b[idx, 0] * hann
                weight_acc[y0 : y0 + ts, x0 : x0 + ts] += hann

        denom = np.maximum(weight_acc, 1e-6)
        probs_out = (prob_acc / denom[None, :, :])[:, :orig_h, :orig_w]
        dist_out = (dist_acc / denom)[:orig_h, :orig_w]
        seg_mask = np.argmax(probs_out, axis=0).astype(np.uint8)

        return FloorPlanNetPrediction(
            probs=probs_out,
            seg_mask=seg_mask,
            dist_map=dist_out,
        )
