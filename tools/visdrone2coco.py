import argparse
import json
from pathlib import Path

from PIL import Image


CATEGORIES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert VisDrone DET annotations to contiguous COCO labels."
    )
    parser.add_argument("root", type=Path, help="VisDrone split directory")
    parser.add_argument("--output", type=Path, help="Output COCO JSON path")
    return parser.parse_args()


def convert(root: Path, output: Path):
    image_dir = root / "images"
    annotation_dir = root / "annotations"
    if not image_dir.is_dir() or not annotation_dir.is_dir():
        raise FileNotFoundError(
            f"Expected images/ and annotations/ under {root.resolve()}"
        )

    image_paths = sorted(
        path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise RuntimeError(f"No images found in {image_dir.resolve()}")

    coco = {
        "info": {"description": "VisDrone2019 DET converted to COCO"},
        "licenses": [],
        "categories": [
            {"id": category_id, "name": name, "supercategory": "object"}
            for category_id, name in enumerate(CATEGORIES)
        ],
        "images": [],
        "annotations": [],
    }
    skipped = {"score": 0, "category": 0, "invalid": 0}
    annotation_id = 1

    for image_id, image_path in enumerate(image_paths, start=1):
        with Image.open(image_path) as image:
            width, height = image.size

        coco["images"].append(
            {
                "id": image_id,
                "file_name": image_path.name,
                "width": width,
                "height": height,
            }
        )

        annotation_path = annotation_dir / f"{image_path.stem}.txt"
        if not annotation_path.is_file():
            raise FileNotFoundError(f"Missing annotation: {annotation_path}")

        for line_number, raw_line in enumerate(
            annotation_path.read_text(encoding="utf-8-sig").splitlines(), start=1
        ):
            line = raw_line.strip().rstrip(",")
            if not line:
                continue
            fields = line.split(",")
            if len(fields) < 8:
                raise ValueError(
                    f"{annotation_path}:{line_number}: expected 8 fields, got {len(fields)}"
                )

            try:
                x, y, box_width, box_height = map(float, fields[:4])
                score = int(float(fields[4]))
                native_category = int(float(fields[5]))
                truncation = int(float(fields[6]))
                occlusion = int(float(fields[7]))
            except ValueError as error:
                raise ValueError(
                    f"{annotation_path}:{line_number}: invalid numeric fields"
                ) from error

            if score <= 0:
                skipped["score"] += 1
                continue
            if native_category < 1 or native_category > len(CATEGORIES):
                skipped["category"] += 1
                continue

            x1 = min(max(x, 0.0), float(width))
            y1 = min(max(y, 0.0), float(height))
            x2 = min(max(x + box_width, 0.0), float(width))
            y2 = min(max(y + box_height, 0.0), float(height))
            clipped_width = x2 - x1
            clipped_height = y2 - y1
            if clipped_width <= 0 or clipped_height <= 0:
                skipped["invalid"] += 1
                continue

            coco["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": native_category - 1,
                    "bbox": [x1, y1, clipped_width, clipped_height],
                    "area": clipped_width * clipped_height,
                    "iscrowd": 0,
                    "segmentation": [],
                    "visdrone_truncation": truncation,
                    "visdrone_occlusion": occlusion,
                }
            )
            annotation_id += 1

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_suffix(output.suffix + ".tmp")
    temporary_output.write_text(
        json.dumps(coco, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    temporary_output.replace(output)
    print(
        f"wrote={output.resolve()} images={len(coco['images'])} "
        f"annotations={len(coco['annotations'])} skipped={skipped}"
    )


def main():
    args = parse_args()
    root = args.root.resolve()
    output = args.output or root / "annotations" / f"{root.name}.json"
    convert(root, output.resolve())


if __name__ == "__main__":
    main()
