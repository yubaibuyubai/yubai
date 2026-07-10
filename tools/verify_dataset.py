#!/usr/bin/env python3
"""
YOLO Dataset Verification Script (Enhanced)

Features:
1. Check directory structure (images/train, images/val, labels/train, labels/val)
2. Verify image-label pairing (filename matching)
3. Validate label format (5 values per line: class_id x_center y_center width height)
4. Check class IDs are valid integers
5. Check normalized coordinates are in [0, 1]
6. Generate class distribution statistics
7. Detect class imbalance (warning if ratio > 10:1)
8. Bounding box statistics (average size, min/max, small object ratio)
9. Per-split (train/val/test) detailed statistics

Usage:
    cd rsod-agent-platform/backend
    python ../tools/verify_dataset.py
    # or specify dataset path:
    python ../tools/verify_dataset.py /path/to/dataset

Output: Detailed verification report with warnings and suggestions.
"""

import os
import sys
from pathlib import Path

# Supported image extensions
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_yaml_classes(dataset_path):
    """
    Load class names from data.yaml if present.
    Returns dict {class_id: class_name} or empty dict if not found.
    """
    yaml_path = dataset_path / "data.yaml"
    if not yaml_path.exists():
        return {}
    try:
        import yaml

        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        names = data.get("names", {})
        if isinstance(names, list):
            # Convert list to dict: index -> name
            return {i: name for i, name in enumerate(names)}
        elif isinstance(names, dict):
            # Convert keys to int
            return {int(k): v for k, v in names.items()}
        else:
            return {}
    except Exception:
        return {}


def verify_dataset(dataset_dir: str) -> dict:
    """
    Verify YOLO dataset integrity and return detailed results.

    Args:
        dataset_dir: path to dataset root (string)

    Returns:
        dict with verification results.
    """
    dataset_path = Path(dataset_dir)

    # Load class names from data.yaml
    class_names = load_yaml_classes(dataset_path)

    # Initialize results
    results = {
        "total_images": 0,
        "total_labels": 0,
        "total_annotations": 0,
        "missing_labels": [],
        "missing_images": [],
        "empty_labels": 0,
        "invalid_format": [],
        "out_of_range": [],
        "class_distribution": {},
        "class_names": class_names,
        "bbox_stats": {
            "total": 0,
            "avg_width": 0.0,
            "avg_height": 0.0,
            "max_width": 0.0,
            "max_height": 0.0,
            "min_width": float("inf"),
            "min_height": float("inf"),
            "small_boxes": 0,
            "large_boxes": 0,
        },
        "split_stats": {},
        "has_warnings": False,
    }

    # For computing final averages
    all_widths = []
    all_heights = []

    for split in ["train", "val", "test"]:
        img_dir = dataset_path / "images" / split
        lbl_dir = dataset_path / "labels" / split

        split_result = {
            "images": 0,
            "labels": 0,
            "annotations": 0,
            "missing_labels": 0,
            "missing_images": 0,
            "class_distribution": {},
        }

        if not img_dir.exists():
            if split != "test":
                print(f"[WARNING] Missing directory: {img_dir}")
            results["split_stats"][split] = split_result
            continue

        if not lbl_dir.exists():
            print(f"[WARNING] Missing directory: {lbl_dir}")
            results["split_stats"][split] = split_result
            continue

        # Get stems (filenames without extension)
        image_stems = {
            f.stem for f in img_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS
        }
        label_stems = {f.stem for f in lbl_dir.iterdir() if f.suffix == ".txt"}

        missing_labels = image_stems - label_stems
        missing_images = label_stems - image_stems

        split_result["images"] = len(image_stems)
        split_result["labels"] = len(label_stems)
        split_result["missing_labels"] = len(missing_labels)
        split_result["missing_images"] = len(missing_images)

        results["missing_labels"].extend([f"{split}/{name}" for name in missing_labels])
        results["missing_images"].extend([f"{split}/{name}" for name in missing_images])
        results["total_images"] += len(image_stems)
        results["total_labels"] += len(label_stems)

        # Process each label file
        split_widths = []
        split_heights = []

        for label_file in lbl_dir.glob("*.txt"):
            try:
                content = label_file.read_text(encoding="utf-8").strip()
            except Exception:
                continue

            if not content:
                results["empty_labels"] += 1
                continue

            for line_num, line in enumerate(content.split("\n"), 1):
                parts = line.strip().split()
                if len(parts) != 5:
                    results["invalid_format"].append(
                        f"{split}/{label_file.name}:{line_num} (expected 5 values, got {len(parts)})"
                    )
                    continue

                # Validate class_id
                try:
                    class_id = int(parts[0])
                except ValueError:
                    results["invalid_format"].append(
                        f"{split}/{label_file.name}:{line_num} (class_id not integer)"
                    )
                    continue

                # Update class distribution
                results["class_distribution"][class_id] = (
                    results["class_distribution"].get(class_id, 0) + 1
                )
                split_result["class_distribution"][class_id] = (
                    split_result["class_distribution"].get(class_id, 0) + 1
                )
                results["total_annotations"] += 1
                split_result["annotations"] += 1

                # Validate coordinates
                try:
                    xc, yc, w, h = map(float, parts[1:5])
                except ValueError:
                    results["invalid_format"].append(
                        f"{split}/{label_file.name}:{line_num} (coordinates not float)"
                    )
                    continue

                # Check range [0,1]
                for i, v in enumerate([xc, yc, w, h]):
                    if v < 0.0 or v > 1.0:
                        field = ["x_center", "y_center", "width", "height"][i]
                        results["out_of_range"].append(
                            f"{split}/{label_file.name}:{line_num} {field} = {v:.6f} outside [0,1]"
                        )
                        break

                split_widths.append(w)
                split_heights.append(h)
                all_widths.append(w)
                all_heights.append(h)

        # Update bounding box stats for this split (accumulate for global)
        if split_widths:
            results["bbox_stats"]["total"] += len(split_widths)
            results["bbox_stats"]["avg_width"] += sum(split_widths)
            results["bbox_stats"]["avg_height"] += sum(split_heights)
            results["bbox_stats"]["max_width"] = max(
                results["bbox_stats"]["max_width"], max(split_widths)
            )
            results["bbox_stats"]["max_height"] = max(
                results["bbox_stats"]["max_height"], max(split_heights)
            )
            results["bbox_stats"]["min_width"] = min(
                results["bbox_stats"]["min_width"], min(split_widths)
            )
            results["bbox_stats"]["min_height"] = min(
                results["bbox_stats"]["min_height"], min(split_heights)
            )
            # Count small/large boxes in this split
            small = sum(1 for w, h in zip(split_widths, split_heights) if w * h < 0.001)
            large = sum(1 for w, h in zip(split_widths, split_heights) if w * h > 0.5)
            results["bbox_stats"]["small_boxes"] += small
            results["bbox_stats"]["large_boxes"] += large

        results["split_stats"][split] = split_result

    # Compute average width/height
    if results["bbox_stats"]["total"] > 0:
        results["bbox_stats"]["avg_width"] /= results["bbox_stats"]["total"]
        results["bbox_stats"]["avg_height"] /= results["bbox_stats"]["total"]

    return results


def print_report(results: dict):
    """Print formatted verification report."""
    print("\n" + "=" * 70)
    print("              YOLO Dataset Verification Report")
    print("=" * 70)

    # Overall stats
    print("\n[Overall Statistics]")
    print(f"  Total images:        {results['total_images']}")
    print(f"  Total label files:   {results['total_labels']}")
    print(f"  Total annotations:   {results['total_annotations']}")
    print(f"  Empty label files:   {results['empty_labels']}")
    avg = (
        results["total_annotations"] / results["total_images"]
        if results["total_images"] > 0
        else 0
    )
    print(f"  Avg annotations/img: {avg:.2f}")

    # Split stats
    print("\n[Split Statistics]")
    for split in ["train", "val", "test"]:
        s = results["split_stats"].get(split, {})
        print(
            f"  {split}: {s.get('images', 0)} images, {s.get('labels', 0)} labels, {s.get('annotations', 0)} annotations"
        )

    # Warnings
    if results["missing_labels"]:
        print(f"\n[WARNING] Missing label files ({len(results['missing_labels'])}):")
        for name in results["missing_labels"][:5]:
            print(f"    - {name}")
        if len(results["missing_labels"]) > 5:
            print(f"    ... and {len(results['missing_labels']) - 5} more")
        results["has_warnings"] = True

    if results["missing_images"]:
        print(f"\n[WARNING] Missing image files ({len(results['missing_images'])}):")
        for name in results["missing_images"][:5]:
            print(f"    - {name}")
        if len(results["missing_images"]) > 5:
            print(f"    ... and {len(results['missing_images']) - 5} more")
        results["has_warnings"] = True

    if results["invalid_format"]:
        print(f"\n[ERROR] Invalid format ({len(results['invalid_format'])}):")
        for item in results["invalid_format"][:5]:
            print(f"    - {item}")
        if len(results["invalid_format"]) > 5:
            print(f"    ... and {len(results['invalid_format']) - 5} more")
        results["has_warnings"] = True

    if results["out_of_range"]:
        print(f"\n[WARNING] Coordinates out of range ({len(results['out_of_range'])}):")
        for item in results["out_of_range"][:5]:
            print(f"    - {item}")
        if len(results["out_of_range"]) > 5:
            print(f"    ... and {len(results['out_of_range']) - 5} more")
        results["has_warnings"] = True

    # Class distribution
    print("\n[Class Distribution]")
    total_ann = results["total_annotations"] or 1
    class_names = results["class_names"]
    dist = results["class_distribution"]
    if dist:
        max_count = max(dist.values())
        min_count = min(dist.values())
        imbalance_ratio = max_count / min_count if min_count > 0 else 0

        for class_id in sorted(dist.keys()):
            count = dist[class_id]
            pct = (count / total_ann) * 100
            name = class_names.get(class_id, f"class_{class_id}")
            bar_len = int((count / max_count) * 40) if max_count > 0 else 0
            bar = "#" * bar_len + " " * (40 - bar_len)
            print(f"  {class_id:2d}. {name:15s} {count:6d} ({pct:5.2f}%)  {bar}")

        if imbalance_ratio > 10:
            print(
                f"\n[WARNING] Severe class imbalance! Max/min ratio = {imbalance_ratio:.1f}:1"
            )
            print(
                "  Consider adding more samples for minority classes or use augmentation."
            )
            results["has_warnings"] = True
        elif imbalance_ratio > 5:
            print(
                f"\n[INFO] Moderate class imbalance (ratio = {imbalance_ratio:.1f}:1)"
            )

    # Bounding box statistics
    print("\n[Bounding Box Statistics]")
    bbox = results["bbox_stats"]
    if bbox["total"] > 0:
        print(f"  Total boxes:         {bbox['total']}")
        print(f"  Average width:       {bbox['avg_width']:.4f}")
        print(f"  Average height:      {bbox['avg_height']:.4f}")
        print(f"  Min width:           {bbox['min_width']:.4f}")
        print(f"  Min height:          {bbox['min_height']:.4f}")
        print(f"  Max width:           {bbox['max_width']:.4f}")
        print(f"  Max height:          {bbox['max_height']:.4f}")
        small_pct = (bbox["small_boxes"] / bbox["total"]) * 100
        large_pct = (bbox["large_boxes"] / bbox["total"]) * 100
        print(f"  Small boxes (<0.001): {bbox['small_boxes']} ({small_pct:.1f}%)")
        print(f"  Large boxes (>0.5):   {bbox['large_boxes']} ({large_pct:.1f}%)")
        if small_pct > 30:
            print(
                "  [INFO] High proportion of small objects (>30%). Consider using appropriate anchor sizes."
            )

    # Final verdict
    print("\n" + "-" * 70)
    if results["has_warnings"]:
        print("  RESULT: Dataset has issues/warnings. Please fix before training.")
    else:
        print("  RESULT: Dataset verification passed. Ready for training!")
    print("-" * 70 + "\n")


if __name__ == "__main__":
    # Determine dataset directory
    if len(sys.argv) > 1:
        dataset_dir = sys.argv[1]
    else:
        # Default: assuming script is in tools/ and dataset is ../datasets/ua_detrac/yolo_dataset
        script_dir = Path(__file__).parent
        project_root = script_dir.parent
        dataset_dir = (
            project_root / "backend" / "datasets" / "ua_detrac" / "yolo_dataset"
        )
        if not dataset_dir.exists():
            # fallback to rsod example
            dataset_dir = project_root / "datasets" / "rsod" / "yolo_dataset"

    dataset_dir = str(dataset_dir)
    if not os.path.exists(dataset_dir):
        print(f"ERROR: Dataset directory not found: {dataset_dir}")
        sys.exit(1)

    print(f"Verifying dataset: {dataset_dir}")
    results = verify_dataset(dataset_dir)
    print_report(results)
