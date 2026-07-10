#!/usr/bin/env python3
import csv
import os
import xml.etree.ElementTree as ET
from pathlib import Path

ANNOTATION_DIR = r"C:\Users\vipyc\project1\datasets\ua_detrac\DETRAC-Train-Annotations-XML\DETRAC-Train-Annotations-XML"
OUTPUT_CSV = r"C:\Users\vipyc\project1\datasets\ua_detrac\metadata_analysis.csv"


def find_xml_files():
    xml_dir = Path(ANNOTATION_DIR)
    if not xml_dir.exists():
        nested = xml_dir.parent / "DETRAC-Train-Annotations-XML"
        if nested.exists():
            xml_dir = nested
    return list(xml_dir.glob("*.xml"))


def extract_metadata(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    seq_name = root.get("name", "unknown")
    weather = "unknown"
    camera_state = "unknown"

    seq_attr = root.find("sequence_attribute")
    if seq_attr is not None:
        weather = seq_attr.get("sence_weather", "unknown")
        camera_state = seq_attr.get("camera_state", "unknown")

    rows = []
    for frame in root.findall("frame"):
        frame_num = frame.get("num", "0")
        target_list = frame.find("target_list")
        if target_list is None:
            continue

        for target in target_list.findall("target"):
            target_id = target.get("id", "0")
            box = target.find("box")
            if box is None:
                continue

            left = float(box.get("left", "0"))
            top = float(box.get("top", "0"))
            width = float(box.get("width", "0"))
            height = float(box.get("height", "0"))

            attr = target.find("attribute")
            if attr is None:
                continue

            speed = float(attr.get("speed", "0"))
            orientation = float(attr.get("orientation", "0"))
            trajectory_length = int(attr.get("trajectory_length", "0"))
            truncation_ratio = float(attr.get("truncation_ratio", "0"))
            vehicle_type = attr.get("vehicle_type", "unknown")

            has_occlusion = 1 if target.find("occlusion") is not None else 0

            rows.append(
                [
                    seq_name,
                    frame_num,
                    target_id,
                    weather,
                    camera_state,
                    vehicle_type,
                    speed,
                    orientation,
                    trajectory_length,
                    truncation_ratio,
                    has_occlusion,
                    left,
                    top,
                    width,
                    height,
                ]
            )

    return rows


def main():
    print("=" * 70)
    print("      UA-DETRAC Metadata Extractor (Test)")
    print("=" * 70)

    xml_files = find_xml_files()
    if not xml_files:
        print(f"ERROR: No XML files found in {ANNOTATION_DIR}")
        return

    print(f"Found {len(xml_files)} XML files.")
    print(f"Extracting metadata from first 5 XML files (sample)...")

    all_rows = []
    processed = 0
    total_frames = 0
    total_targets = 0

    for xml_path in xml_files[:5]:
        print(f"  Processing {xml_path.name}...")
        try:
            rows = extract_metadata(xml_path)
            all_rows.extend(rows)
            processed += 1
            if rows:
                frames = set(row[1] for row in rows)
                total_frames += len(frames)
                total_targets += len(rows)
        except Exception as e:
            print(f"    Error: {e}")

    if not all_rows:
        print("No metadata extracted. Check XML structure.")
        return

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "sequence",
                "frame",
                "target_id",
                "weather",
                "camera_state",
                "vehicle_type",
                "speed",
                "orientation",
                "trajectory_length",
                "truncation_ratio",
                "has_occlusion",
                "left",
                "top",
                "width",
                "height",
            ]
        )
        writer.writerows(all_rows)

    print(
        f"\nExtracted {len(all_rows)} objects from {total_frames} frames across {processed} files."
    )
    print(f"CSV saved to: {OUTPUT_CSV}")
    print("\n" + "=" * 70)
    print("  Sample of extracted data:")
    print("=" * 70)

    import pandas as pd

    df = pd.read_csv(OUTPUT_CSV)
    print("\nWeather values found:")
    print(df["weather"].value_counts())
    print("\nVehicle types:")
    print(df["vehicle_type"].value_counts())
    print("\nSpeed stats:")
    print(df["speed"].describe())
    print("\nTruncation ratio stats:")
    print(df["truncation_ratio"].describe())
    print("\nOcclusion stats:")
    print(df["has_occlusion"].value_counts())


if __name__ == "__main__":
    main()
