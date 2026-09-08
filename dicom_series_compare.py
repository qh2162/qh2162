"""Compare two DICOM directory trees without exposing patient data.

The tool inventories relative paths and compares raw Pixel Data hashes for files
present in both inputs. It intentionally writes only relative paths, byte counts,
and SHA-256 hashes to its reports.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import pydicom


def pixel_signature(path: Path) -> tuple[str | None, int | None, str | None]:
    """Return a hash and byte count for DICOM Pixel Data, if it is present."""
    try:
        dataset = pydicom.dcmread(path, force=True, stop_before_pixels=False)
        if "PixelData" not in dataset:
            return None, None, "no PixelData"
        payload = bytes(dataset.PixelData)
        return hashlib.sha256(payload).hexdigest(), len(payload), None
    except Exception as error:  # Report malformed/unreadable inputs instead of stopping.
        return None, None, f"{type(error).__name__}: {error}"


def inventory(root: Path) -> dict[str, Path]:
    return {
        str(path.relative_to(root)): path
        for path in root.rglob("*")
        if path.is_file()
    }


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compare(left_root: Path, right_root: Path, output_dir: Path) -> dict[str, int]:
    left = inventory(left_root)
    right = inventory(right_root)
    shared = sorted(set(left) & set(right))
    output_dir.mkdir(parents=True, exist_ok=True)

    missing_from_left = [{"relative_path": value} for value in sorted(set(right) - set(left))]
    missing_from_right = [{"relative_path": value} for value in sorted(set(left) - set(right))]
    mismatches: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []

    for relative_path in shared:
        left_hash, left_bytes, left_error = pixel_signature(left[relative_path])
        right_hash, right_bytes, right_error = pixel_signature(right[relative_path])
        if left_error or right_error:
            errors.append(
                {
                    "relative_path": relative_path,
                    "left_error": left_error or "",
                    "right_error": right_error or "",
                }
            )
        elif left_hash != right_hash or left_bytes != right_bytes:
            mismatches.append(
                {
                    "relative_path": relative_path,
                    "left_pixel_bytes": left_bytes,
                    "right_pixel_bytes": right_bytes,
                    "left_pixel_sha256": left_hash,
                    "right_pixel_sha256": right_hash,
                }
            )

    write_csv(output_dir / "missing_from_left.csv", missing_from_left, ["relative_path"])
    write_csv(output_dir / "missing_from_right.csv", missing_from_right, ["relative_path"])
    write_csv(
        output_dir / "pixel_mismatches.csv",
        mismatches,
        ["relative_path", "left_pixel_bytes", "right_pixel_bytes", "left_pixel_sha256", "right_pixel_sha256"],
    )
    write_csv(output_dir / "read_errors.csv", errors, ["relative_path", "left_error", "right_error"])

    summary = {
        "shared_files": len(shared),
        "missing_from_left": len(missing_from_left),
        "missing_from_right": len(missing_from_right),
        "pixel_mismatches": len(mismatches),
        "read_errors": len(errors),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare two DICOM directory trees.")
    parser.add_argument("left", type=Path, help="First DICOM directory tree.")
    parser.add_argument("right", type=Path, help="Second DICOM directory tree.")
    parser.add_argument("output", type=Path, help="Directory for CSV and JSON reports.")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    print(json.dumps(compare(arguments.left, arguments.right, arguments.output), indent=2))
