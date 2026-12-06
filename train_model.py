"""CLI Entry Point to Synthesize Data, Run LOOCV & Train FloorPlanNet (PyTorch + ONNX)."""

import argparse
from pathlib import Path

from src.config import MODELS_DIR, PROJECT_ROOT
from src.training.trainer import train_and_export_floorplan_net


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FloorPlanNet multi-task CV model and export ONNX.")
    parser.add_argument(
        "--pdfs",
        nargs="*",
        default=[
            str(PROJECT_ROOT / "FloorPlan1.pdf"),
            str(PROJECT_ROOT / "FloorPlan2.pdf"),
        ],
        help="Training PDF floor plans for offline multi-scale augmentation & LOOCV.",
    )
    parser.add_argument("--epochs", type=int, default=12, help="Production training epochs.")
    parser.add_argument("--loocv-epochs", type=int, default=5, help="Leave-One-Plan-Out CV epochs.")
    parser.add_argument("--base-ch", type=int, default=24, help="Base channel width.")
    parser.add_argument("--batch-size", type=int, default=8, help="Mini-batch size.")
    args = parser.parse_args()

    pdf_paths = [Path(p).resolve() for p in args.pdfs]
    train_and_export_floorplan_net(
        pdf_paths=pdf_paths,
        models_dir=MODELS_DIR,
        epochs=args.epochs,
        loocv_epochs=args.loocv_epochs,
        base_ch=args.base_ch,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
