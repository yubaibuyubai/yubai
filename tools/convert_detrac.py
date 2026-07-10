#!/usr/bin/env python3
"""
Convert UA-DETRAC XML annotations to YOLO TXT format.
Handles nested folders for both images and annotations.
"""

import os
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

RAW_IMAGE_DIR = (
    r"C:\Users\vipyc\project1\datasets\ua_detrac\DETRAC-Images\DETRAC-Images"
)
RAW_ANNOTATION_DIR = r"C:\Users\vipyc\project1\datasets\ua_detrac\DETRAC-Train-Annotations-XML\DETRAC-Train-Annotations-XML"
OUTPUT_DIR = r"C:\Users\vipyc\project1\datasets\ua_detrac\yolo_dataset"

# DETRAC image size (fixed)
IMAGE_WIDTH = 960
IMAGE_HEIGHT = 540

# Class mapping (DETRAC -> YOLO ID)
CLASS_MAPPING = {
    "car": 0,
    "bus": 1,
    "van": 2,
    "others": 3,
    # Add 'truck': 4 if needed
}

# Split ratios
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
RANDOM_SEED = 42

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_detrac_xml(xml_path):
    """Parse DETRAC XML and return list of frames with targets."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    frames = []

    for frame_elem in root.findall("frame"):
        num = int(frame_elem.get("num", "0"))
        targets = []

        # Ищем <target_list> внутри <frame>
        target_list = frame_elem.find("target_list")
        if target_list is None:
            # Если нет target_list, возможно, targets напрямую во frame (для других форматов) - но в DETRAC они внутри target_list
            # Для безопасности можно попробовать искать targets напрямую, но мы оставим только через target_list
            continue

        for target_elem in target_list.findall("target"):
            box = target_elem.find("box")
            if box is None:
                continue
            left = float(box.get("left", "0.0"))
            top = float(box.get("top", "0.0"))
            width = float(box.get("width", "0.0"))
            height = float(box.get("height", "0.0"))

            attr = target_elem.find("attribute")
            if attr is None:
                continue
            vehicle_type = attr.get("vehicle_type")
            if vehicle_type not in CLASS_MAPPING:
                continue
            class_id = CLASS_MAPPING[vehicle_type]

            # Convert to YOLO normalized coords
            x_center = (left + width / 2) / IMAGE_WIDTH
            y_center = (top + height / 2) / IMAGE_HEIGHT
            bbox_w = width / IMAGE_WIDTH
            bbox_h = height / IMAGE_HEIGHT

            # Clamp to [0,1]
            x_center = max(0.0, min(1.0, x_center))
            y_center = max(0.0, min(1.0, y_center))
            bbox_w = max(0.0, min(1.0, bbox_w))
            bbox_h = max(0.0, min(1.0, bbox_h))

            if bbox_w <= 0 or bbox_h <= 0:
                continue

            targets.append((class_id, x_center, y_center, bbox_w, bbox_h))

        frames.append({"frame_num": num, "targets": targets})

    return frames


def get_actual_image_root(path):
    """Check if there is a nested folder with the same name and return the actual root."""
    nested = os.path.join(path, "DETRAC-Images")
    if os.path.isdir(nested):
        subdirs = [
            d for d in os.listdir(nested) if os.path.isdir(os.path.join(nested, d))
        ]
        if any(d.startswith("MVI_") for d in subdirs):
            return nested
    return path


def get_actual_annotation_root(path):
    """Check if there is a nested folder with the same name and return the actual root."""
    nested = os.path.join(path, "DETRAC-Train-Annotations-XML")
    if os.path.isdir(nested):
        xml_files = list(Path(nested).glob("*.xml"))
        if xml_files:
            return nested
    return path


def main():
    print("=" * 70)
    print("      UA-DETRAC to YOLO Converter")
    print("=" * 70)

    # Resolve image root (handle nesting)
    image_root = get_actual_image_root(RAW_IMAGE_DIR)
    if not os.path.isdir(image_root):
        print(f"ERROR: Images folder not found at {image_root}")
        return
    print(f"Using images from: {image_root}")

    # Resolve annotation root (handle nesting)
    ann_root = get_actual_annotation_root(RAW_ANNOTATION_DIR)
    if not os.path.isdir(ann_root):
        print(f"ERROR: Annotations folder not found at {ann_root}")
        return
    print(f"Using annotations from: {ann_root}")

    # Verify we have XML files
    xml_files = list(Path(ann_root).glob("*.xml"))
    if not xml_files:
        print(f"ERROR: No XML files found in {ann_root}")
        return
    print(f"Found {len(xml_files)} XML files.")

    # Create output dirs
    labels_train = os.path.join(OUTPUT_DIR, "labels", "train")
    images_train = os.path.join(OUTPUT_DIR, "images", "train")
    os.makedirs(labels_train, exist_ok=True)
    os.makedirs(images_train, exist_ok=True)

    print("\n[1] Converting DETRAC annotations to YOLO TXT...")

    all_stems = []
    total_frames = 0
    converted_frames = 0
    skipped_frames = 0

    for xml_path in xml_files:
        seq_name = xml_path.stem
        print(f"  Processing {xml_path.name}...")

        # Look for the sequence folder inside image_root
        img_seq_dir = os.path.join(image_root, seq_name)
        if not os.path.isdir(img_seq_dir):
            print(f"    Warning: Image folder {seq_name} not found, skipping.")
            continue

        frames = parse_detrac_xml(str(xml_path))
        total_frames += len(frames)

        for frame in frames:
            frame_num = frame["frame_num"]
            # Try 5-digit then 4-digit
            img_filename = f"img{frame_num:05d}.jpg"
            img_path = os.path.join(img_seq_dir, img_filename)
            if not os.path.isfile(img_path):
                img_filename = f"img{frame_num:04d}.jpg"
                img_path = os.path.join(img_seq_dir, img_filename)
                if not os.path.isfile(img_path):
                    skipped_frames += 1
                    continue

            stem = f"{seq_name}_{img_filename.replace('.jpg', '')}"

            # Copy image
            shutil.copy2(img_path, os.path.join(images_train, f"{stem}.jpg"))

            # Write label
            txt_path = os.path.join(labels_train, f"{stem}.txt")
            with open(txt_path, "w") as f:
                for class_id, xc, yc, w, h in frame["targets"]:
                    f.write(f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

            converted_frames += 1
            all_stems.append(stem)

    print(f"\n  Total frames: {total_frames}")
    print(f"  Converted: {converted_frames}")
    print(f"  Skipped (no image): {skipped_frames}")

    if not all_stems:
        print("No data to split.")
        return

    # --- Split into train/val/test ---
    print("\n[2] Splitting into train/val/test...")
    random.seed(RANDOM_SEED)
    random.shuffle(all_stems)

    total = len(all_stems)
    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    splits = {
        "train": all_stems[:train_end],
        "val": all_stems[train_end:val_end],
        "test": all_stems[val_end:],
    }

    for split_name, stems in splits.items():
        if split_name == "train":
            continue
        img_dst = os.path.join(OUTPUT_DIR, "images", split_name)
        lbl_dst = os.path.join(OUTPUT_DIR, "labels", split_name)
        os.makedirs(img_dst, exist_ok=True)
        os.makedirs(lbl_dst, exist_ok=True)

        for stem in stems:
            # Move image
            src_img = os.path.join(images_train, f"{stem}.jpg")
            if os.path.isfile(src_img):
                shutil.move(src_img, os.path.join(img_dst, f"{stem}.jpg"))
            # Move label
            src_txt = os.path.join(labels_train, f"{stem}.txt")
            if os.path.isfile(src_txt):
                shutil.move(src_txt, os.path.join(lbl_dst, f"{stem}.txt"))
            else:
                # Create empty if missing
                open(os.path.join(lbl_dst, f"{stem}.txt"), "w").close()

        print(f"  {split_name}: {len(stems)} files")

    # --- Generate data.yaml ---
    print("\n[3] Generating data.yaml...")
    class_names = sorted(CLASS_MAPPING.keys(), key=lambda x: CLASS_MAPPING[x])
    yaml_content = f"""path: {OUTPUT_DIR}
train: images/train
val: images/val
test: images/test
nc: {len(class_names)}
names:
"""
    for i, name in enumerate(class_names):
        yaml_content += f"  {i}: {name}\n"

    yaml_path = os.path.join(OUTPUT_DIR, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)
    print(f"  Config saved: {yaml_path}")

    print("\n" + "=" * 70)
    print(f"  DONE! Output folder: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
