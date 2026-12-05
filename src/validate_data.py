from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

EXPECTED_SPLITS = {"train": 1034, "validation": 133, "test": 128}
EXPECTED_CLASSES = {"angular_leaf_spot", "bean_rust", "healthy"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def validate_dataset(raw_root: Path) -> dict:
    """Validate the raw dataset and return a deterministic quality report.

    Required Core checks:
    1. required splits exist;
    2. exactly the expected classes exist in every split;
    3. expected image counts are present;
    4. every image can be fully decoded by Pillow (`Image.load()` or equivalent);
    5. no split or class is empty.
    """
    root = Path(raw_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    sorted_classes = sorted(EXPECTED_CLASSES)
    splits_report: dict[str, dict] = {}
    total_images = 0

    for split_name, expected_count in EXPECTED_SPLITS.items():
        # 1. Required split exists
        split_dir = root / split_name
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing required split: {split_name}")

        # 2. Exactly the expected classes exist in every split
        actual_classes = {
            entry.name for entry in split_dir.iterdir() if entry.is_dir()
        }
        if actual_classes != EXPECTED_CLASSES:
            raise RuntimeError(
                f"Invalid classes in split '{split_name}': "
                f"got {sorted(actual_classes)}, expected {sorted_classes}"
            )

        class_counts: dict[str, int] = {}
        split_total = 0

        for class_name in sorted_classes:
            class_dir = split_dir / class_name
            image_files = sorted(
                path
                for path in class_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )

            # 5. No class is empty
            if not image_files:
                raise RuntimeError(f"Empty class directory: {split_name}/{class_name}")

            # 4. Every image can be fully decoded by Pillow
            for image_path in image_files:
                try:
                    with Image.open(image_path) as img:
                        img.load()
                except Exception as exc:
                    raise OSError(
                        f"Corrupt or unreadable image '{image_path}': {exc}"
                    ) from exc

            count = len(image_files)
            class_counts[class_name] = count
            split_total += count

        # 5. No split is empty & 3. Expected image counts are present
        if split_total == 0:
            raise RuntimeError(f"Empty split: {split_name}")
        if split_total != expected_count:
            raise RuntimeError(
                f"Image count mismatch in split '{split_name}': "
                f"got {split_total}, expected {expected_count}"
            )

        splits_report[split_name] = {
            "images": split_total,
            "class_counts": class_counts,
        }
        total_images += split_total

    return {
        "status": "PASS",
        "classes": sorted_classes,
        "splits": splits_report,
        "total_images": total_images,
    }


def main() -> None:
    report = validate_dataset(Path("data/raw"))
    Path("reports").mkdir(exist_ok=True)
    Path("reports/data_quality.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
