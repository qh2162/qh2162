from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import SimpleITK as sitk


METADATA_COLUMNS = {
    "patient_id",
    "image_path",
    "mask_path",
    "os_time",
    "os_event",
    "cohort",
}


def _load_sitk_image(path: str | Path) -> sitk.Image:
    image_path = Path(path)
    if image_path.is_dir():
        reader = sitk.ImageSeriesReader()
        series_ids = reader.GetGDCMSeriesIDs(str(image_path))
        if not series_ids:
            raise ValueError(f"No DICOM series found in {image_path}")
        names = reader.GetGDCMSeriesFileNames(str(image_path), series_ids[0])
        reader.SetFileNames(names)
        return reader.Execute()
    return sitk.ReadImage(str(image_path))


def _stringify_paths(frame: pd.DataFrame, path_columns: list[str]) -> pd.DataFrame:
    frame = frame.copy()
    for column in path_columns:
        frame[column] = frame[column].map(lambda value: str(Path(str(value)).expanduser()))
    return frame


def extract_case_features(
    extractor: Any,
    image_path: str,
    mask_path: str,
    label: int | None,
    keep_diagnostics: bool,
) -> dict[str, Any]:
    image = _load_sitk_image(image_path)
    mask = _load_sitk_image(mask_path)
    kwargs = {"label": label} if label is not None else {}
    result = extractor.execute(image, mask, **kwargs)
    if keep_diagnostics:
        return dict(result)
    return {key: value for key, value in result.items() if not key.startswith("diagnostics_")}


def build_output_row(
    source_row: pd.Series,
    features: dict[str, Any],
    id_col: str,
    time_col: str,
    event_col: str,
    cohort_col: str | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        id_col: source_row[id_col],
        time_col: source_row[time_col],
        event_col: source_row[event_col],
    }
    if cohort_col and cohort_col in source_row.index:
        row[cohort_col] = source_row[cohort_col]

    for column, value in source_row.items():
        if column not in METADATA_COLUMNS and column not in {id_col, time_col, event_col, cohort_col}:
            row[column] = value

    row.update(features)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract CT tumor PyRadiomics features.")
    parser.add_argument("--manifest", required=True, help="CSV with patient_id, image_path, mask_path, os_time, os_event.")
    parser.add_argument("--params", default="configs/ct_radscore_pyradiomics.yaml", help="PyRadiomics YAML settings.")
    parser.add_argument("--out", required=True, help="Output feature CSV.")
    parser.add_argument("--id-col", default="patient_id")
    parser.add_argument("--time-col", default="os_time")
    parser.add_argument("--event-col", default="os_event")
    parser.add_argument("--image-col", default="image_path")
    parser.add_argument("--mask-col", default="mask_path")
    parser.add_argument("--cohort-col", default="cohort")
    parser.add_argument("--label", type=int, default=None, help="Mask label to extract. Defaults to YAML label.")
    parser.add_argument("--keep-diagnostics", action="store_true", help="Keep PyRadiomics diagnostics columns.")
    parser.add_argument("--failed-out", default=None, help="Optional CSV for failed cases.")
    args = parser.parse_args()

    try:
        from radiomics import featureextractor
    except ImportError as exc:
        raise SystemExit("PyRadiomics is required. Install with: python -m pip install pyradiomics") from exc

    manifest = pd.read_csv(args.manifest)
    required = [args.id_col, args.image_col, args.mask_col, args.time_col, args.event_col]
    missing = [column for column in required if column not in manifest.columns]
    if missing:
        raise SystemExit(f"Manifest is missing required columns: {missing}")

    manifest = _stringify_paths(manifest, [args.image_col, args.mask_col])
    extractor = featureextractor.RadiomicsFeatureExtractor(args.params)

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for index, source_row in manifest.iterrows():
        case_id = source_row[args.id_col]
        try:
            features = extract_case_features(
                extractor=extractor,
                image_path=source_row[args.image_col],
                mask_path=source_row[args.mask_col],
                label=args.label,
                keep_diagnostics=args.keep_diagnostics,
            )
            rows.append(
                build_output_row(
                    source_row,
                    features,
                    id_col=args.id_col,
                    time_col=args.time_col,
                    event_col=args.event_col,
                    cohort_col=args.cohort_col,
                )
            )
            print(f"[{index + 1}/{len(manifest)}] extracted {case_id}")
        except Exception as exc:  # noqa: BLE001 - keep batch extraction moving.
            failures.append({args.id_col: str(case_id), "error": str(exc)})
            print(f"[{index + 1}/{len(manifest)}] failed {case_id}: {exc}")

    if not rows:
        raise SystemExit("No cases were extracted successfully.")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Wrote {len(rows)} extracted cases to {out_path}")

    if failures and args.failed_out:
        failed_path = Path(args.failed_out)
        failed_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(failures).to_csv(failed_path, index=False)
        print(f"Wrote {len(failures)} failed cases to {failed_path}")


if __name__ == "__main__":
    main()

