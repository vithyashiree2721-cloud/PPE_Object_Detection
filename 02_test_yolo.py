"""Evaluate the three trained models on the validation or test split.

Confusion matrices and curves are saved under runs/<split>_plots.
Use --split val to choose a model, then --split test for the final result.
Example:  python 02_test_yolo.py --split test
"""
import argparse
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

RUNS = {"YOLOv8n": "yolov8n_ppe", "YOLOv8s": "yolov8s_ppe", "YOLO11s": "yolo11s_ppe"}
SHARED = {"YOLOv8n": "models/yolov8n_ppe.pt", "YOLOv8s": "best.pt", "YOLO11s": "models/yolo11s_ppe.pt"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data.yaml")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--project", default="runs")
    args = parser.parse_args()

    summary, recall, ap50 = [], {}, {}
    for label, run in RUNS.items():
        weights = Path(args.project) / run / "weights" / "best.pt"
        if not weights.exists():  # fall back to the trained weights stored in this repository
            weights = Path(__file__).parent / SHARED[label]
        if not weights.exists():
            print(f"Skipping {label}: no trained weights found")
            continue
        model = YOLO(str(weights))
        m = model.val(data=args.data, split=args.split, imgsz=640, verbose=False,
                      plots=True, project=str(Path(args.project).resolve() / f"{args.split}_plots"),
                      name=run, exist_ok=True)
        p, r = float(m.box.mp), float(m.box.mr)
        summary.append({
            "Model": label,
            "Params(M)": round(sum(p.numel() for p in model.model.parameters()) / 1e6, 2),
            "Size(MB)": round(weights.stat().st_size / 1024 / 1024, 1),
            "P": round(p, 3),
            "R": round(r, 3),
            "F1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
            "mAP50": round(float(m.box.map50), 3),
            "mAP50-95": round(float(m.box.map), 3),
            "Inference(ms)": round(m.speed["inference"], 1),
            "FPS": round(1000 / sum(m.speed.values()), 1),  # preprocess + inference + NMS
        })
        classes = [m.names[int(i)] for i in m.box.ap_class_index]
        recall[label] = dict(zip(classes, [round(float(v), 3) for v in m.box.r]))
        ap50[label] = dict(zip(classes, [round(float(v), 3) for v in m.box.ap50]))

    if not summary:
        raise SystemExit("No trained weights found. Run 01_train_yolo.py first.")

    table = pd.DataFrame(summary)
    print(f"\nSummary ({args.split} split)\n{table.to_string(index=False)}")
    print(f"\nPer-class recall\n{pd.DataFrame(recall).to_string()}")
    print(f"\nPer-class mAP50\n{pd.DataFrame(ap50).to_string()}")
    Path(args.project).mkdir(exist_ok=True)
    out = Path(args.project) / f"{args.split}_results.csv"
    table.to_csv(out, index=False)
    print("\nSaved", out)


if __name__ == "__main__":
    main()
