"""
train_and_evaluate.py
Reproducible experiment script to compare YOLO11n (Detection) vs YOLO11n-seg (Segmentation)
on the PUST Cafeteria Food Image Dataset (Mendeley DOI: 10.17632/fn6yhzjz83.2).

Run on Google Colab GPU or locally to generate verified metrics for your submission.
"""
import argparse
import time
from ultralytics import YOLO


def run_experiment(detect_yaml: str, seg_yaml: str, epochs: int = 30, imgsz: int = 640):
    print("=== STEP 1: Training & Evaluating Candidate 1: YOLO11n (Bounding Box Detection) ===")
    det_model = YOLO("yolo11n.pt")
    det_model.train(data=detect_yaml, epochs=epochs, imgsz=imgsz, project="runs/wastewise", name="pust_yolo11n_det")
    det_metrics = det_model.val(data=detect_yaml, split="test")

    print("\n=== STEP 2: Training & Evaluating Candidate 2: YOLO11n-seg (Polygon Segmentation) ===")
    seg_model = YOLO("yolo11n-seg.pt")
    seg_model.train(data=seg_yaml, epochs=epochs, imgsz=imgsz, project="runs/wastewise", name="pust_yolo11n_seg")
    seg_metrics = seg_model.val(data=seg_yaml, split="test")

    print("\n================ VERIFIED BENCHMARK SUMMARY (HELD-OUT TEST SPLIT) ================")
    print(f"YOLO11n (Det)     | Box mAP50: {det_metrics.box.map50:.4f} | Box mAP50-95: {det_metrics.box.map:.4f}")
    print(f"YOLO11n-seg (Seg) | Box mAP50: {seg_metrics.box.map50:.4f} | Mask mAP50: {seg_metrics.seg.map50:.4f} | Mask mAP50-95: {seg_metrics.seg.map:.4f}")
    print("==================================================================================")
    print("Copy 'runs/wastewise/pust_yolo11n_seg/weights/best.pt' to 'models/pust_yolo11n_seg.pt'!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and compare YOLO11n vs YOLO11n-seg on PUST Dataset")
    parser.add_argument("--detect_yaml", type=str, required=True, help="Path to 02_processed_dataset/yolo_detect/data.yaml")
    parser.add_argument("--seg_yaml", type=str, required=True, help="Path to 02_processed_dataset/yolo_seg/data.yaml")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    run_experiment(args.detect_yaml, args.seg_yaml, args.epochs)