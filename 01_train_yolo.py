"""Train the three candidate detectors with identical settings.

Example (Colab, T4 GPU):  python 01_train_yolo.py --data data.yaml
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

MODELS = ["yolov8n.pt", "yolov8s.pt", "yolo11s.pt"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--project", default="runs")
    args = parser.parse_args()

    # An absolute path stops Ultralytics placing the runs in its own default folder.
    project = str(Path(args.project).resolve())

    for weights in MODELS:
        name = weights.replace(".pt", "_ppe")
        print(f"\n=== Training {weights} -> {name} ===")
        model = YOLO(weights)  # COCO-pretrained weights (transfer learning)
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=640,
            batch=args.batch,
            seed=0,
            patience=20,
            project=project,
            name=name,
            exist_ok=True,
        )
        print("Best weights:", model.trainer.best)


if __name__ == "__main__":
    main()
