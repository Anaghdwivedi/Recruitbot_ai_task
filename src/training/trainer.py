"""Multi-Threaded CPU Trainer, LOOCV Evaluator & ONNX Exporter for FloorPlanNet."""

import json
import os
from pathlib import Path
import random
import time
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.models.floorplan_net import FloorPlanNet, build_6channel_input
from src.training.synth_floorplan import (
    extract_offline_supervision_from_cad_pdf,
    generate_synthetic_floorplan_patch,
)


def _augment_patch_triplet(
    img_rgb: np.ndarray,
    seg: np.ndarray,
    dist: np.ndarray,
    rng: random.Random,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply dihedral rotations/flips + colour/monochrome/contrast jitter."""
    k = rng.randint(0, 3)
    if k > 0:
        img_rgb = np.rot90(img_rgb, k).copy()
        seg = np.rot90(seg, k).copy()
        dist = np.rot90(dist, k).copy()
    if rng.random() < 0.5:
        img_rgb = img_rgb[:, ::-1].copy()
        seg = seg[:, ::-1].copy()
        dist = dist[:, ::-1].copy()

    # Randomly desaturate 25% of real patches so model never overfits to red/blue CAD colours!
    if rng.random() < 0.25:
        g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        img_rgb = np.stack([g, g, g], axis=-1)
    elif rng.random() < 0.35:
        alpha = rng.uniform(0.88, 1.12)
        beta = rng.uniform(-10.0, 10.0)
        img_rgb = np.clip(img_rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    return img_rgb, seg, dist


class ArchitecturalPatchDataset(Dataset):
    """Combines procedural synthetic CAD patches with heavily augmented full-plan crops."""

    def __init__(
        self,
        real_scenes: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        num_samples: int = 320,
        patch_size: int = 384,
        synth_ratio: float = 0.45,
        seed: int = 42,
        augment: bool = True,
    ):
        self.real_scenes = real_scenes
        self.num_samples = num_samples
        self.patch_size = patch_size
        self.synth_ratio = synth_ratio if real_scenes else 1.0
        self.seed = seed
        self.augment = augment

        # Pre-generate synthetic patches once so epochs iterate rapidly on CPU
        rng = random.Random(seed)
        n_synth = max(24, int(round(num_samples * self.synth_ratio)))
        self.synth_cache = [
            generate_synthetic_floorplan_patch(patch_size=patch_size, rng=rng)
            for _ in range(n_synth)
        ]

        # Pre-index foreground-rich anchor centers in real scenes for balanced sampling
        self.fg_centers: List[List[Tuple[int, int]]] = []
        for _, seg, _ in self.real_scenes:
            ys, xs = np.where(seg > 0)
            if len(xs) > 200:
                step = max(1, len(xs) // 600)
                pts = list(zip(xs[::step].tolist(), ys[::step].tolist()))
            else:
                pts = [(seg.shape[1] // 2, seg.shape[0] // 2)]
            self.fg_centers.append(pts)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = random.Random(self.seed * 10007 + idx + int(time.time() * 10) % 997)
        ps = self.patch_size

        if not self.real_scenes or rng.random() < self.synth_ratio:
            img, seg, dist = self.synth_cache[idx % len(self.synth_cache)]
            img, seg, dist = img.copy(), seg.copy(), dist.copy()
        else:
            s_idx = idx % len(self.real_scenes)
            full_img, full_seg, full_dist = self.real_scenes[s_idx]
            fh, fw = full_seg.shape
            # Random multi-scale zoom jitter [0.80 .. 1.20] so model learns scale-invariant geometry
            scale = rng.uniform(0.82, 1.18) if self.augment else 1.0
            crop_sz = max(128, int(round(ps / scale)))
            if rng.random() < 0.80 and self.fg_centers[s_idx]:
                cx, cy = rng.choice(self.fg_centers[s_idx])
                x0 = int(np.clip(cx - crop_sz // 2 + rng.randint(-60, 60), 0, max(0, fw - crop_sz)))
                y0 = int(np.clip(cy - crop_sz // 2 + rng.randint(-60, 60), 0, max(0, fh - crop_sz)))
            else:
                x0 = rng.randint(0, max(0, fw - crop_sz))
                y0 = rng.randint(0, max(0, fh - crop_sz))

            c_img = full_img[y0 : y0 + crop_sz, x0 : x0 + crop_sz]
            c_seg = full_seg[y0 : y0 + crop_sz, x0 : x0 + crop_sz]
            c_dist = full_dist[y0 : y0 + crop_sz, x0 : x0 + crop_sz]
            if c_img.shape[0] != ps or c_img.shape[1] != ps:
                img = cv2.resize(c_img, (ps, ps), interpolation=cv2.INTER_LINEAR)
                seg = cv2.resize(c_seg, (ps, ps), interpolation=cv2.INTER_NEAREST)
                dist = cv2.resize(c_dist, (ps, ps), interpolation=cv2.INTER_LINEAR)
            else:
                img, seg, dist = c_img.copy(), c_seg.copy(), c_dist.copy()

        if self.augment:
            img, seg, dist = _augment_patch_triplet(img, seg, dist, rng)

        feat = build_6channel_input(img)
        return (
            torch.from_numpy(feat),
            torch.from_numpy(seg.astype(np.int64)),
            torch.from_numpy(dist.astype(np.float32)).unsqueeze(0),
        )


class MultiTaskFloorPlanLoss(nn.Module):
    """Weighted Cross-Entropy + Multiclass Soft-Dice + Wall EDT Smooth-L1 Loss."""

    def __init__(self) -> None:
        super().__init__()
        # Up-weight structural classes relative to abundant white background
        self.register_buffer(
            "class_weights",
            torch.tensor([0.35, 2.2, 2.8, 3.2, 3.2], dtype=torch.float32),
        )

    def forward(
        self,
        seg_logits: torch.Tensor,
        dist_pred: torch.Tensor,
        seg_target: torch.Tensor,
        dist_target: torch.Tensor,
    ) -> torch.Tensor:
        ce = F.cross_entropy(seg_logits, seg_target, weight=self.class_weights)

        probs = torch.softmax(seg_logits, dim=1)
        one_hot = F.one_hot(seg_target, num_classes=5).permute(0, 3, 1, 2).float()
        # Compute foreground classes (1..4) soft Dice loss
        fg_probs = probs[:, 1:]
        fg_true = one_hot[:, 1:]
        inter = (fg_probs * fg_true).sum(dim=(0, 2, 3))
        denom = fg_probs.sum(dim=(0, 2, 3)) + fg_true.sum(dim=(0, 2, 3)) + 1.0
        dice_loss = 1.0 - (2.0 * inter + 1.0) / denom
        mean_dice_loss = dice_loss.mean()

        # Distance regression loss weighted stronger inside & near walls
        wall_weight = 1.0 + 4.0 * (seg_target == 1).unsqueeze(1).float()
        edt_loss = (F.smooth_l1_loss(dist_pred, dist_target, reduction="none") * wall_weight).mean()

        return ce + 1.15 * mean_dice_loss + 0.85 * edt_loss


def evaluate_segmentation_metrics(
    model: FloorPlanNet,
    loader: DataLoader,
) -> Dict[str, float]:
    """Compute per-class IoU & Dice on validation patches."""
    model.eval()
    inter = np.zeros(5, dtype=np.float64)
    union = np.zeros(5, dtype=np.float64)
    pred_sum = np.zeros(5, dtype=np.float64)
    true_sum = np.zeros(5, dtype=np.float64)

    with torch.no_grad():
        for bx, bseg, _ in loader:
            logits, _ = model(bx)
            preds = torch.argmax(logits, dim=1).numpy()
            trues = bseg.numpy()
            for c in range(5):
                p_c = preds == c
                t_c = trues == c
                inter[c] += np.logical_and(p_c, t_c).sum()
                union[c] += np.logical_or(p_c, t_c).sum()
                pred_sum[c] += p_c.sum()
                true_sum[c] += t_c.sum()

    names = ["background", "wall", "column", "door", "window"]
    metrics: Dict[str, float] = {}
    fg_ious = []
    fg_dices = []
    for c, name in enumerate(names):
        iou = float(inter[c] / max(1.0, union[c]))
        dice = float(2.0 * inter[c] / max(1.0, pred_sum[c] + true_sum[c]))
        metrics[f"{name}_iou"] = round(iou, 4)
        metrics[f"{name}_dice"] = round(dice, 4)
        if c >= 1 and true_sum[c] > 0:
            fg_ious.append(iou)
            fg_dices.append(dice)

    metrics["mean_fg_iou"] = round(float(np.mean(fg_ious)) if fg_ious else 0.0, 4)
    metrics["mean_fg_dice"] = round(float(np.mean(fg_dices)) if fg_dices else 0.0, 4)
    return metrics


def train_and_export_floorplan_net(
    pdf_paths: List[Path],
    models_dir: Path,
    epochs: int = 12,
    loocv_epochs: int = 5,
    base_ch: int = 24,
    patch_size: int = 256,
    batch_size: int = 8,
) -> Dict[str, object]:
    """Run Leave-One-Plan-Out CV + Full Multi-Task Training + ONNX Export."""
    models_dir.mkdir(parents=True, exist_ok=True)
    # 4 physical Tiger Lake cores avoid HyperThreading MKL-DNN cache thrashing
    num_threads = min(4, max(1, os.cpu_count() or 4))
    torch.set_num_threads(num_threads)

    print(f"[Trainer] Extracting offline supervision scenes ({len(pdf_paths)} plans) on {num_threads} physical cores...", flush=True)
    scenes: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    scene_names: List[str] = []
    for p in pdf_paths:
        if p.exists():
            scenes.append(extract_offline_supervision_from_cad_pdf(p, dpi=360))
            scene_names.append(p.stem)

    # -------------------------------------------------------------------------
    # Phase 1: Quick Leave-One-Plan-Out Cross-Validation (LOOCV) Proof
    # -------------------------------------------------------------------------
    loocv_results: Dict[str, Dict[str, float]] = {}
    if len(scenes) >= 2 and loocv_epochs > 0:
        for hold_idx in range(len(scenes)):
            held_name = scene_names[hold_idx]
            train_scenes = [s for i, s in enumerate(scenes) if i != hold_idx]
            val_scenes = [scenes[hold_idx]]
            print(f"[LOOCV] Fold {hold_idx + 1}/{len(scenes)}: Training without {held_name} -> Validating on unseen {held_name}...", flush=True)
            tr_ds = ArchitecturalPatchDataset(
                train_scenes, num_samples=96, patch_size=patch_size, synth_ratio=0.45, seed=100 + hold_idx, augment=True
            )
            va_ds = ArchitecturalPatchDataset(
                val_scenes, num_samples=32, patch_size=patch_size, synth_ratio=0.0, seed=500 + hold_idx, augment=False
            )
            tr_ld = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
            va_ld = DataLoader(va_ds, batch_size=batch_size, shuffle=False)

            fold_model = FloorPlanNet(in_channels=6, num_classes=5, base_ch=base_ch)
            opt = torch.optim.AdamW(fold_model.parameters(), lr=3.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=3.8e-3, epochs=loocv_epochs, steps_per_epoch=len(tr_ld)
            )
            criterion = MultiTaskFloorPlanLoss()

            for ep in range(loocv_epochs):
                fold_model.train()
                for bx, bseg, bdist in tr_ld:
                    opt.zero_grad()
                    logits, dpred = fold_model(bx)
                    loss = criterion(logits, dpred, bseg, bdist)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(fold_model.parameters(), 2.0)
                    opt.step()
                    sched.step()

            fold_metrics = evaluate_segmentation_metrics(fold_model, va_ld)
            loocv_results[f"unseen_{held_name}"] = fold_metrics
            print(
                f"  -> Unseen {held_name}: Wall Dice={fold_metrics['wall_dice']:.3f}, "
                f"Mean FG Dice={fold_metrics['mean_fg_dice']:.3f}",
                flush=True,
            )

    # -------------------------------------------------------------------------
    # Phase 2: Full Production Model Training (Synthetic + Multi-Augmented Scenes)
    # -------------------------------------------------------------------------
    print(f"[Trainer] Training production FloorPlanNet ({epochs} epochs)...", flush=True)
    train_ds = ArchitecturalPatchDataset(
        scenes, num_samples=160, patch_size=patch_size, synth_ratio=0.40, seed=42, augment=True
    )
    val_ds = ArchitecturalPatchDataset(
        scenes, num_samples=48, patch_size=patch_size, synth_ratio=0.25, seed=999, augment=False
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = FloorPlanNet(in_channels=6, num_classes=5, base_ch=base_ch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=3.8e-3, epochs=epochs, steps_per_epoch=len(train_loader)
    )
    criterion = MultiTaskFloorPlanLoss()

    history: List[Dict[str, float]] = []
    best_dice = -1.0
    best_pt_path = models_dir / "floorplan_net_best.pt"

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        for bx, bseg, bdist in train_loader:
            optimizer.zero_grad()
            logits, dpred = model(bx)
            loss = criterion(logits, dpred, bseg, bdist)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())
            steps += 1

        avg_loss = running_loss / max(1, steps)
        val_m = evaluate_segmentation_metrics(model, val_loader)
        val_m["epoch"] = ep
        val_m["train_loss"] = round(avg_loss, 4)
        history.append(val_m)

        score = 0.45 * val_m["wall_dice"] + 0.55 * val_m["mean_fg_dice"]
        if score >= best_dice:
            best_dice = score
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "base_ch": base_ch,
                    "epoch": ep,
                    "val_metrics": val_m,
                },
                str(best_pt_path),
            )
        print(
            f"  Epoch {ep:02d}/{epochs:02d} | Loss={avg_loss:.4f} | "
            f"Wall Dice={val_m['wall_dice']:.3f} | Door Dice={val_m['door_dice']:.3f} | "
            f"Win Dice={val_m['window_dice']:.3f} | Mean FG Dice={val_m['mean_fg_dice']:.3f}",
            flush=True,
        )

    elapsed = round(time.time() - t0, 1)

    # Reload best checkpoint and export to ONNXRuntime graph (512x512 dynamic batch)
    best_ckpt = torch.load(str(best_pt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state"])
    model.eval()

    onnx_path = models_dir / "floorplan_net.onnx"
    dummy = torch.randn(1, 6, 512, 512, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["seg_logits", "dist_pred"],
        dynamic_axes={
            "input": {0: "batch"},
            "seg_logits": {0: "batch"},
            "dist_pred": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    # Plot training progression curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=160)
    eps = [h["epoch"] for h in history]
    axes[0].plot(eps, [h["train_loss"] for h in history], marker="o", color="#D32F2F", lw=2, label="Multi-Task Loss")
    axes[0].set_title("FloorPlanNet Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(eps, [h["wall_dice"] for h in history], marker="s", color="#2E7D32", lw=2, label="Wall Dice")
    axes[1].plot(eps, [h["column_dice"] for h in history], marker="^", color="#546E7A", lw=1.6, label="Column Dice")
    axes[1].plot(eps, [h["door_dice"] for h in history], marker="d", color="#F57C00", lw=1.6, label="Door Dice")
    axes[1].plot(eps, [h["window_dice"] for h in history], marker="o", color="#1976D2", lw=1.6, label="Window Dice")
    axes[1].plot(eps, [h["mean_fg_dice"] for h in history], linestyle="--", color="#111111", lw=2, label="Mean FG Dice")
    axes[1].set_title("Validation Segmentation Dice Progression")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice Score")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    curves_path = models_dir / "training_curves.png"
    fig.savefig(str(curves_path))
    plt.close(fig)

    summary = {
        "architecture": "FloorPlanNet (6-ch Residual Depthwise-Separable U-Net + ASPP + SE Attention)",
        "parameters_count": sum(p.numel() for p in model.parameters()),
        "training_seconds": elapsed,
        "cpu_threads": num_threads,
        "best_validation_metrics": best_ckpt["val_metrics"],
        "leave_one_plan_out_cv": loocv_results,
        "epoch_history": history,
        "onnx_model_path": str(onnx_path),
        "pytorch_checkpoint_path": str(best_pt_path),
    }
    metrics_path = models_dir / "training_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Trainer] Saved best PyTorch & ONNX models to {models_dir} in {elapsed}s.")
    return summary
