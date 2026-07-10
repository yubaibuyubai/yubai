#!/usr/bin/env python3

import argparse
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATASET_DIR = os.path.join(
    PROJECT_ROOT, "datasets", "ua_detrac", "yolo_dataset"
)
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "datasets", "ua_detrac", "vis_output")

COLORS = [
    (0, 255, 0),
    (255, 0, 0),
    (0, 0, 255),
    (255, 255, 0),
    (0, 255, 255),
    (255, 0, 255),
    (128, 255, 0),
    (255, 128, 0),
    (0, 128, 255),
    (128, 0, 255),
    (255, 255, 128),
    (128, 255, 255),
    (255, 128, 255),
    (0, 128, 128),
    (128, 0, 128),
    (128, 128, 0),
    (64, 255, 64),
    (255, 64, 64),
    (64, 64, 255),
    (255, 200, 0),
]


def load_class_names(dataset_dir):
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    if not os.path.exists(yaml_path):
        return {}
    names = {}
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            in_names = False
            for line in f:
                line = line.strip()
                if line.startswith("names:"):
                    in_names = True
                    continue
                if in_names and line:
                    if line[0].isdigit():
                        parts = line.split(":", 1)
                        if len(parts) == 2:
                            class_id = int(parts[0].strip())
                            class_name = parts[1].strip()
                            names[class_id] = class_name
                elif in_names and not line:
                    break
    except Exception:
        pass
    return names


def draw_yolo_annotations(image, label_file, class_names, thickness=2, font_scale=0.6):
    img_h, img_w = image.shape[:2]
    if not os.path.exists(label_file):
        return image
    with open(label_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        try:
            class_id = int(parts[0])
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])
        except ValueError:
            continue
        x1 = int((x_center - width / 2) * img_w)
        y1 = int((y_center - height / 2) * img_h)
        x2 = int((x_center + width / 2) * img_w)
        y2 = int((y_center + height / 2) * img_h)
        x1 = max(0, min(x1, img_w - 1))
        y1 = max(0, min(y1, img_h - 1))
        x2 = max(0, min(x2, img_w - 1))
        y2 = max(0, min(y2, img_h - 1))
        color = COLORS[class_id % len(COLORS)]
        class_name = class_names.get(class_id, f"class_{class_id}")
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        label_text = class_name
        (text_w, text_h), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )
        label_y = max(y1, text_h + 10)
        cv2.rectangle(
            image,
            (x1, label_y - text_h - 10),
            (x1 + text_w, label_y),
            color,
            -1,
        )
        cv2.putText(
            image,
            label_text,
            (x1, label_y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return image


def collect_image_label_pairs(dataset_dir, splits=None):
    if splits is None:
        splits = ["train", "val", "test"]
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    pairs = []
    for split in splits:
        img_dir = os.path.join(dataset_dir, "images", split)
        lbl_dir = os.path.join(dataset_dir, "labels", split)
        if not os.path.exists(img_dir):
            continue
        for fname in sorted(os.listdir(img_dir)):
            stem = Path(fname).stem
            ext = Path(fname).suffix.lower()
            if ext not in image_exts:
                continue
            img_path = os.path.join(img_dir, fname)
            lbl_path = os.path.join(lbl_dir, f"{stem}.txt")
            pairs.append((img_path, lbl_path, split, fname))
    return pairs


def visualize_random_samples(
    dataset_dir, output_dir=None, count=5, splits=None, class_names=None
):
    if class_names is None:
        class_names = load_class_names(dataset_dir)
    pairs = collect_image_label_pairs(dataset_dir, splits)
    if not pairs:
        print("[ERROR] No image-label pairs found.")
        return
    samples = random.sample(pairs, min(count, len(pairs)))
    print(f"\nFound {len(pairs)} images, sampling {len(samples)} for visualization\n")
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    for img_path, lbl_path, split, fname in samples:
        image = cv2.imread(img_path)
        if image is None:
            print(f"[SKIP] Cannot read image: {img_path}")
            continue
        annotated = draw_yolo_annotations(image, lbl_path, class_names)
        cv2.putText(
            annotated,
            f"split: {split} | file: {fname}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        if output_dir:
            out_path = os.path.join(output_dir, f"vis_{split}_{fname}")
            cv2.imwrite(out_path, annotated)
            print(f"[SAVED] {out_path}")
        else:
            window_name = f"{split}_{fname}"
            cv2.imshow(window_name, annotated)
            print(f"[DISPLAY] {fname} - press any key to continue, q to quit")
            key = cv2.waitKey(0) & 0xFF
            cv2.destroyAllWindows()
            if key == ord("q"):
                print("User quit")
                break
    if output_dir:
        print(f"\nVisualization saved to: {output_dir}")


def visualize_single_image(
    dataset_dir, image_relpath, output_path=None, class_names=None
):
    if class_names is None:
        class_names = load_class_names(dataset_dir)
    parts = image_relpath.replace("\\", "/").split("/")
    if len(parts) >= 2:
        split = parts[0]
        fname = parts[-1]
    else:
        print("[ERROR] Please provide path like train/000001.jpg")
        return
    img_path = os.path.join(dataset_dir, "images", split, fname)
    stem = Path(fname).stem
    lbl_path = os.path.join(dataset_dir, "labels", split, f"{stem}.txt")
    if not os.path.exists(img_path):
        print(f"[ERROR] Image not found: {img_path}")
        return
    image = cv2.imread(img_path)
    if image is None:
        print(f"[ERROR] Cannot read image: {img_path}")
        return
    annotated = draw_yolo_annotations(image, lbl_path, class_names)
    if output_path:
        cv2.imwrite(output_path, annotated)
        print(f"[SAVED] {output_path}")
    else:
        cv2.imshow(f"{split}_{fname}", annotated)
        print(f"[DISPLAY] {fname} - press any key to close")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def generate_overview_grid(
    dataset_dir, output_path, grid_size=(4, 4), splits=None, class_names=None
):
    if class_names is None:
        class_names = load_class_names(dataset_dir)
    pairs = collect_image_label_pairs(dataset_dir, splits)
    if not pairs:
        print("[ERROR] No image-label pairs found.")
        return
    rows, cols = grid_size
    total_cells = rows * cols
    samples = random.sample(pairs, min(total_cells, len(pairs)))
    thumb_w, thumb_h = 400, 300
    grid_img = np.zeros((rows * thumb_h, cols * thumb_w, 3), dtype=np.uint8)
    for idx, (img_path, lbl_path, split, fname) in enumerate(samples):
        row = idx // cols
        col = idx % cols
        image = cv2.imread(img_path)
        if image is None:
            continue
        annotated = draw_yolo_annotations(
            image, lbl_path, class_names, thickness=1, font_scale=0.4
        )
        thumb = cv2.resize(annotated, (thumb_w, thumb_h))
        cv2.putText(
            thumb,
            f"{split}/{fname[:15]}",
            (5, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        y_start = row * thumb_h
        x_start = col * thumb_w
        grid_img[y_start : y_start + thumb_h, x_start : x_start + thumb_w] = thumb
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    cv2.imwrite(output_path, grid_img)
    print(f"Overview grid saved to: {output_path}")
    print(f"Grid size: {rows} x {cols} = {len(samples)} images")


def main():
    parser = argparse.ArgumentParser(description="YOLO Dataset Visualization Tool")
    parser.add_argument(
        "--dataset",
        "-d",
        type=str,
        default=DEFAULT_DATASET_DIR,
        help=f"Dataset directory (default: {DEFAULT_DATASET_DIR})",
    )
    parser.add_argument(
        "--count",
        "-n",
        type=int,
        default=5,
        help="Number of random samples (default: 5)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output directory (if not set, display in windows)",
    )
    parser.add_argument(
        "--image",
        "-i",
        type=str,
        default=None,
        help="Specific image relative path, e.g. train/000001.jpg",
    )
    parser.add_argument(
        "--grid", action="store_true", help="Generate overview grid (4x4)"
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        help="Splits to process (default: train val)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.dataset):
        print(f"[ERROR] Dataset directory not found: {args.dataset}")
        sys.exit(1)

    class_names = load_class_names(args.dataset)
    if class_names:
        print(f"Loaded classes: {class_names}")
    else:
        print("[WARNING] data.yaml not found, using class IDs as names")

    if args.grid:
        output_path = args.output or os.path.join(DEFAULT_OUTPUT_DIR, "overview.jpg")
        generate_overview_grid(
            args.dataset,
            output_path,
            grid_size=(4, 4),
            splits=args.splits,
            class_names=class_names,
        )
    elif args.image:
        visualize_single_image(
            args.dataset, args.image, output_path=args.output, class_names=class_names
        )
    else:
        visualize_random_samples(
            args.dataset,
            output_dir=args.output,
            count=args.count,
            splits=args.splits,
            class_names=class_names,
        )


if __name__ == "__main__":
    main()
