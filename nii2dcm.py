#!/usr/bin/env python
"""Convert 3D NIfTI CT and tumor-mask volumes into DICOM CT slices and SEG."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pydicom
import SimpleITK as sitk
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.pixels.utils import pack_bits
from pydicom.sequence import Sequence
from pydicom.tag import Tag
from pydicom.uid import (
    CTImageStorage,
    ExplicitVRLittleEndian,
    MRImageStorage,
    SecondaryCaptureImageStorage,
    SegmentationStorage,
    generate_uid,
)

LabelMapSegmentationStorage = "1.2.840.10008.5.1.4.1.1.66.7"


def format_ds(value: float) -> str:
    """Format a float for DICOM decimal-string fields."""
    text = f"{float(value):.10g}"
    return "0" if text == "-0" else text


def format_ds_list(values: Iterable[float]) -> list[str]:
    return [format_ds(value) for value in values]


def code_dataset(code_value: str, scheme: str, meaning: str) -> Dataset:
    dataset = Dataset()
    dataset.CodeValue = code_value
    dataset.CodingSchemeDesignator = scheme
    dataset.CodeMeaning = meaning
    return dataset


def parse_code(value: str) -> Dataset:
    parts = value.split("^", 2)
    if len(parts) != 3 or not all(parts):
        raise ValueError(
            "Code values must use the format CODE_VALUE^SCHEME^MEANING, "
            f"got: {value!r}"
        )
    return code_dataset(parts[0], parts[1], parts[2])


@dataclass(frozen=True)
class SegmentMask:
    segment_number: int
    source_label: int | None
    segment_label: str
    mask: np.ndarray


def require_empty_or_create(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. "
            "Use a new directory so old DICOM files are not mixed into the series."
        )


def require_new_output_file(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"Output file already exists: {output_path}")


def get_direction_matrix(image: sitk.Image) -> np.ndarray:
    return np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)


def get_slice_position(image: sitk.Image, slice_index: int) -> list[str]:
    point = image.TransformIndexToPhysicalPoint((0, 0, slice_index))
    return format_ds_list(point)


def get_image_orientation_patient(image: sitk.Image) -> list[str]:
    direction = get_direction_matrix(image)
    row_direction = direction[:, 0]
    column_direction = direction[:, 1]
    return format_ds_list([*row_direction, *column_direction])


def get_slice_location(image: sitk.Image, slice_index: int) -> str:
    direction = get_direction_matrix(image)
    row_direction = direction[:, 0]
    column_direction = direction[:, 1]
    slice_normal = np.cross(row_direction, column_direction)
    position = np.asarray(image.TransformIndexToPhysicalPoint((0, 0, slice_index)))
    return format_ds(float(np.dot(position, slice_normal)))


def to_int16_image(pixel_array: np.ndarray, *, storage_description: str) -> np.ndarray:
    if np.issubdtype(pixel_array.dtype, np.floating):
        pixel_array = np.rint(pixel_array)

    min_value = np.nanmin(pixel_array)
    max_value = np.nanmax(pixel_array)
    if min_value < np.iinfo(np.int16).min or max_value > np.iinfo(np.int16).max:
        raise ValueError(
            f"Input voxel values do not fit in signed 16-bit {storage_description} storage "
            f"({min_value:g} to {max_value:g})."
        )

    return pixel_array.astype(np.int16, copy=False)


def to_int16_hu(pixel_array: np.ndarray) -> np.ndarray:
    return to_int16_image(pixel_array, storage_description="CT")


def to_uint8_mask(
    pixel_array: np.ndarray,
    *,
    preserve_labels: bool,
    foreground_value: int,
) -> np.ndarray:
    pixel_array = np.nan_to_num(pixel_array, nan=0.0)

    if preserve_labels:
        if np.issubdtype(pixel_array.dtype, np.floating):
            pixel_array = np.rint(pixel_array)

        min_value = np.nanmin(pixel_array)
        max_value = np.nanmax(pixel_array)
        if min_value < 0 or max_value > np.iinfo(np.uint8).max:
            raise ValueError(
                "Preserved mask label values must fit in unsigned 8-bit storage "
                f"({min_value:g} to {max_value:g})."
            )
        return pixel_array.astype(np.uint8, copy=False)

    if foreground_value < 1 or foreground_value > np.iinfo(np.uint8).max:
        raise ValueError("--mask-foreground-value must be between 1 and 255.")

    return (pixel_array != 0).astype(np.uint8) * foreground_value


def to_binary_seg_mask(pixel_array: np.ndarray, label_value: int | None) -> np.ndarray:
    pixel_array = np.nan_to_num(pixel_array, nan=0.0)
    if label_value is None:
        return pixel_array != 0
    if np.issubdtype(pixel_array.dtype, np.floating):
        pixel_array = np.rint(pixel_array)
    return pixel_array == label_value


def to_label_array(pixel_array: np.ndarray) -> np.ndarray:
    pixel_array = np.nan_to_num(pixel_array, nan=0.0)
    if np.issubdtype(pixel_array.dtype, np.floating):
        pixel_array = np.rint(pixel_array)

    min_value = np.nanmin(pixel_array)
    max_value = np.nanmax(pixel_array)
    if min_value < 0 or max_value > np.iinfo(np.uint16).max:
        raise ValueError(
            "SEG label values must fit in unsigned 16-bit storage "
            f"({min_value:g} to {max_value:g})."
        )

    return pixel_array.astype(np.uint16, copy=False)


def build_segment_masks(
    pixel_array: np.ndarray,
    *,
    seg_mask_label: int | None,
    seg_preserve_labels: bool,
    seg_labelmap: bool,
    segment_label: str,
    segment_label_prefix: str | None,
) -> list[SegmentMask]:
    if seg_preserve_labels or seg_labelmap:
        label_array = to_label_array(pixel_array)
        source_labels = [int(value) for value in np.unique(label_array) if int(value) != 0]
        if not source_labels:
            raise ValueError("SEG mask has no nonzero labels.")

        label_prefix = segment_label_prefix or segment_label
        return [
            SegmentMask(
                segment_number=source_label if seg_labelmap else index,
                source_label=source_label,
                segment_label=f"{label_prefix} {source_label}",
                mask=label_array == source_label,
            )
            for index, source_label in enumerate(source_labels, start=1)
        ]

    mask = to_binary_seg_mask(pixel_array, seg_mask_label)
    if not np.any(mask):
        raise ValueError("SEG mask has no foreground voxels.")
    return [
        SegmentMask(
            segment_number=1,
            source_label=seg_mask_label,
            segment_label=segment_label,
            mask=mask,
        )
    ]


def validate_matching_geometry(ct_path: Path, mask_path: Path) -> None:
    ct_image = sitk.ReadImage(str(ct_path))
    mask_image = sitk.ReadImage(str(mask_path))

    if ct_image.GetDimension() != 3:
        raise ValueError(f"Expected a 3D CT image, got {ct_image.GetDimension()}D: {ct_path}")
    if mask_image.GetDimension() != 3:
        raise ValueError(
            f"Expected a 3D tumor mask image, got {mask_image.GetDimension()}D: {mask_path}"
        )
    if ct_image.GetSize() != mask_image.GetSize():
        raise ValueError(
            "CT and mask image sizes do not match: "
            f"{ct_image.GetSize()} != {mask_image.GetSize()}"
        )

    checks = (
        ("spacing", ct_image.GetSpacing(), mask_image.GetSpacing()),
        ("origin", ct_image.GetOrigin(), mask_image.GetOrigin()),
        ("direction", ct_image.GetDirection(), mask_image.GetDirection()),
    )
    for name, ct_value, mask_value in checks:
        if not np.allclose(ct_value, mask_value, rtol=0, atol=1e-4):
            raise ValueError(f"CT and mask {name} do not match: {ct_value} != {mask_value}")


def read_reference_metadata(reference_dicom_dir: Path | None) -> dict[str, str]:
    if reference_dicom_dir is None:
        return {}

    if not reference_dicom_dir.is_dir():
        raise NotADirectoryError(f"Reference DICOM path is not a directory: {reference_dicom_dir}")

    dicom_files = sorted(reference_dicom_dir.glob("*.dcm"))
    if not dicom_files:
        dicom_files = sorted(path for path in reference_dicom_dir.iterdir() if path.is_file())
    if not dicom_files:
        raise FileNotFoundError(f"No reference DICOM files found in: {reference_dicom_dir}")

    reference = pydicom.dcmread(str(dicom_files[0]), stop_before_pixels=True)
    metadata: dict[str, str] = {}
    for keyword in (
        "PatientName",
        "PatientID",
        "StudyInstanceUID",
        "FrameOfReferenceUID",
        "StudyID",
        "AccessionNumber",
        "ReferringPhysicianName",
    ):
        if keyword in reference:
            metadata[keyword] = str(getattr(reference, keyword))
    return metadata


def copy_if_present(target: Dataset, source: Dataset, keyword: str) -> None:
    if keyword in source:
        setattr(target, keyword, getattr(source, keyword))


def build_base_dataset(
    *,
    sop_class_uid: str,
    modality: str,
    image_type: list[str],
    patient_name: str,
    patient_id: str,
    study_instance_uid: str,
    series_instance_uid: str,
    frame_of_reference_uid: str,
    study_id: str,
    series_number: int,
    series_description: str,
    study_datetime: datetime,
    accession_number: str = "",
    referring_physician_name: str = "",
) -> FileDataset:
    file_meta = FileMetaDataset()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    dataset = FileDataset(None, {}, file_meta=file_meta, preamble=b"\0" * 128)
    dataset.is_little_endian = True
    dataset.is_implicit_VR = False

    dataset.SpecificCharacterSet = "ISO_IR 100"
    dataset.ImageType = image_type
    dataset.Modality = modality
    dataset.SOPClassUID = sop_class_uid

    dataset.PatientName = patient_name
    dataset.PatientID = patient_id
    dataset.PatientBirthDate = ""
    dataset.PatientSex = ""

    dataset.StudyInstanceUID = study_instance_uid
    dataset.SeriesInstanceUID = series_instance_uid
    dataset.FrameOfReferenceUID = frame_of_reference_uid
    dataset.StudyID = study_id
    dataset.SeriesNumber = series_number
    dataset.SeriesDescription = series_description
    dataset.AccessionNumber = accession_number
    dataset.ReferringPhysicianName = referring_physician_name

    dataset.StudyDate = study_datetime.strftime("%Y%m%d")
    dataset.StudyTime = study_datetime.strftime("%H%M%S")
    dataset.SeriesDate = dataset.StudyDate
    dataset.SeriesTime = dataset.StudyTime
    dataset.ContentDate = dataset.StudyDate
    dataset.ContentTime = dataset.StudyTime

    dataset.Manufacturer = "nii2dcm"
    dataset.ConversionType = "WSD"
    dataset.BurnedInAnnotation = "NO"
    dataset.LossyImageCompression = "00"

    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"

    return dataset


def configure_ct_pixels(dataset: FileDataset) -> None:
    dataset.BitsAllocated = 16
    dataset.BitsStored = 16
    dataset.HighBit = 15
    dataset.PixelRepresentation = 1
    dataset.RescaleIntercept = "0"
    dataset.RescaleSlope = "1"
    dataset.RescaleType = "HU"


def configure_mr_pixels(dataset: FileDataset) -> None:
    dataset.BitsAllocated = 16
    dataset.BitsStored = 16
    dataset.HighBit = 15
    dataset.PixelRepresentation = 1
    dataset.RescaleIntercept = "0"
    dataset.RescaleSlope = "1"


def configure_mask_pixels(dataset: FileDataset) -> None:
    dataset.BitsAllocated = 8
    dataset.BitsStored = 8
    dataset.HighBit = 7
    dataset.PixelRepresentation = 0
    dataset.RescaleIntercept = "0"
    dataset.RescaleSlope = "1"
    dataset.WindowCenter = "0.5"
    dataset.WindowWidth = "1"


def write_dicom_series(
    input_path: Path,
    output_dir: Path,
    *,
    patient_name: str,
    patient_id: str,
    study_id: str,
    series_number: int,
    series_description: str,
    file_prefix: str,
    window_center: float | None,
    window_width: float | None,
    image_modality: str,
    is_mask: bool,
    preserve_mask_labels: bool,
    mask_foreground_value: int,
    reference_dicom_dir: Path | None,
) -> int:
    image = sitk.ReadImage(str(input_path))
    if image.GetDimension() != 3:
        raise ValueError(f"Expected a 3D image, got {image.GetDimension()}D: {input_path}")

    require_empty_or_create(output_dir)

    size_x, size_y, size_z = image.GetSize()
    spacing_x, spacing_y, spacing_z = image.GetSpacing()
    if is_mask:
        volume = to_uint8_mask(
            sitk.GetArrayFromImage(image),
            preserve_labels=preserve_mask_labels,
            foreground_value=mask_foreground_value,
        )
        sop_class_uid = SecondaryCaptureImageStorage
        modality = "OT"
        image_type = ["DERIVED", "PRIMARY", "MASK"]
    else:
        if image_modality == "CT":
            volume = to_int16_hu(sitk.GetArrayFromImage(image))
            sop_class_uid = CTImageStorage
            modality = "CT"
            image_type = ["ORIGINAL", "PRIMARY", "AXIAL"]
        elif image_modality == "MR":
            volume = to_int16_image(sitk.GetArrayFromImage(image), storage_description="MR")
            sop_class_uid = MRImageStorage
            modality = "MR"
            image_type = ["ORIGINAL", "PRIMARY"]
        else:
            raise ValueError(f"Unsupported image modality: {image_modality}")

    now = datetime.now()
    reference_metadata = read_reference_metadata(reference_dicom_dir)
    patient_name = reference_metadata.get("PatientName", patient_name)
    patient_id = reference_metadata.get("PatientID", patient_id)
    study_id = reference_metadata.get("StudyID", study_id)
    study_instance_uid = reference_metadata.get("StudyInstanceUID", generate_uid())
    series_instance_uid = generate_uid()
    frame_of_reference_uid = reference_metadata.get("FrameOfReferenceUID", generate_uid())
    orientation = get_image_orientation_patient(image)
    accession_number = reference_metadata.get("AccessionNumber", "")
    referring_physician_name = reference_metadata.get("ReferringPhysicianName", "")

    base_dataset = build_base_dataset(
        sop_class_uid=sop_class_uid,
        modality=modality,
        image_type=image_type,
        patient_name=patient_name,
        patient_id=patient_id,
        study_instance_uid=study_instance_uid,
        series_instance_uid=series_instance_uid,
        frame_of_reference_uid=frame_of_reference_uid,
        study_id=study_id,
        series_number=series_number,
        series_description=series_description,
        study_datetime=now,
        accession_number=accession_number,
        referring_physician_name=referring_physician_name,
    )

    base_dataset.Rows = size_y
    base_dataset.Columns = size_x
    base_dataset.PixelSpacing = format_ds_list([spacing_y, spacing_x])
    base_dataset.SliceThickness = format_ds(spacing_z)
    base_dataset.SpacingBetweenSlices = format_ds(spacing_z)
    base_dataset.ImageOrientationPatient = orientation
    if is_mask:
        configure_mask_pixels(base_dataset)
    elif image_modality == "MR":
        configure_mr_pixels(base_dataset)
    else:
        configure_ct_pixels(base_dataset)

    if window_center is not None:
        base_dataset.WindowCenter = format_ds(window_center)
    if window_width is not None:
        base_dataset.WindowWidth = format_ds(window_width)

    digits = max(4, len(str(size_z)))
    for slice_index in range(size_z):
        dataset = base_dataset.copy()
        sop_instance_uid = generate_uid()

        dataset.file_meta = base_dataset.file_meta.copy()
        dataset.file_meta.MediaStorageSOPClassUID = sop_class_uid
        dataset.file_meta.MediaStorageSOPInstanceUID = sop_instance_uid
        dataset.SOPInstanceUID = sop_instance_uid
        dataset.InstanceNumber = slice_index + 1
        dataset.ImagePositionPatient = get_slice_position(image, slice_index)
        dataset.SliceLocation = get_slice_location(image, slice_index)
        slice_pixels = np.ascontiguousarray(volume[slice_index])
        dataset.SmallestImagePixelValue = int(slice_pixels.min())
        dataset.LargestImagePixelValue = int(slice_pixels.max())
        dataset.PixelData = slice_pixels.tobytes()

        output_path = output_dir / f"{file_prefix}{slice_index + 1:0{digits}d}.dcm"
        pydicom.dcmwrite(str(output_path), dataset, write_like_original=False)

    return size_z


def load_source_dicom_series(dicom_dir: Path) -> list[Dataset]:
    if not dicom_dir.is_dir():
        raise NotADirectoryError(f"Source DICOM path is not a directory: {dicom_dir}")

    image_storage_uids = {str(CTImageStorage), str(MRImageStorage)}
    dicom_paths = sorted(dicom_dir.glob("*.dcm"))
    if not dicom_paths:
        dicom_paths = sorted(path for path in dicom_dir.iterdir() if path.is_file())

    source_images: list[Dataset] = []
    for path in dicom_paths:
        dataset = pydicom.dcmread(str(path), stop_before_pixels=True)
        if str(dataset.SOPClassUID) in image_storage_uids:
            dataset._nii2dcm_source_path = str(path)
            source_images.append(dataset)

    if not source_images:
        raise FileNotFoundError(f"No CT or MR DICOM slices found in: {dicom_dir}")

    def sort_key(dataset: Dataset) -> tuple[int, int | str]:
        if "InstanceNumber" in dataset:
            try:
                return (0, int(dataset.InstanceNumber))
            except ValueError:
                pass
        return (1, dataset._nii2dcm_source_path)

    return sorted(source_images, key=sort_key)


def build_referenced_series_sequence(source_images: list[Dataset]) -> Sequence:
    series_item = Dataset()
    series_item.SeriesInstanceUID = source_images[0].SeriesInstanceUID
    referenced_instances = []
    for source_image in source_images:
        instance_item = Dataset()
        instance_item.ReferencedSOPClassUID = source_image.SOPClassUID
        instance_item.ReferencedSOPInstanceUID = source_image.SOPInstanceUID
        referenced_instances.append(instance_item)
    series_item.ReferencedInstanceSequence = Sequence(referenced_instances)
    return Sequence([series_item])


def build_dimension_sequences(*, include_segment_dimension: bool) -> tuple[Sequence, Sequence]:
    dimension_organization_uid = generate_uid()

    organization = Dataset()
    organization.DimensionOrganizationUID = dimension_organization_uid

    position_dimension = Dataset()
    position_dimension.DimensionOrganizationUID = dimension_organization_uid
    position_dimension.DimensionIndexPointer = Tag(0x00200032)
    position_dimension.FunctionalGroupPointer = Tag(0x00209113)
    position_dimension.DimensionDescriptionLabel = "Image Position Patient"

    dimension_items = []
    if include_segment_dimension:
        segment_dimension = Dataset()
        segment_dimension.DimensionOrganizationUID = dimension_organization_uid
        segment_dimension.DimensionIndexPointer = Tag(0x0062000B)
        segment_dimension.FunctionalGroupPointer = Tag(0x0062000A)
        segment_dimension.DimensionDescriptionLabel = "Segment"
        dimension_items.append(segment_dimension)
    dimension_items.append(position_dimension)

    return Sequence([organization]), Sequence(dimension_items)


def build_seg_shared_functional_groups(mask_image: sitk.Image) -> Sequence:
    _, _, spacing_z = mask_image.GetSpacing()
    spacing_x, spacing_y, _ = mask_image.GetSpacing()

    pixel_measures = Dataset()
    pixel_measures.PixelSpacing = format_ds_list([spacing_y, spacing_x])
    pixel_measures.SliceThickness = format_ds(spacing_z)
    pixel_measures.SpacingBetweenSlices = format_ds(spacing_z)

    plane_orientation = Dataset()
    plane_orientation.ImageOrientationPatient = get_image_orientation_patient(mask_image)

    shared = Dataset()
    shared.PixelMeasuresSequence = Sequence([pixel_measures])
    shared.PlaneOrientationSequence = Sequence([plane_orientation])
    return Sequence([shared])


def build_seg_per_frame_functional_groups(
    mask_image: sitk.Image,
    source_images: list[Dataset],
    segments: list[SegmentMask],
) -> Sequence:
    per_frame_items = []
    for segment in segments:
        for slice_index, source_image in enumerate(source_images):
            frame_content = Dataset()
            frame_content.DimensionIndexValues = [segment.segment_number, slice_index + 1]
            frame_content.StackID = "1"
            frame_content.InStackPositionNumber = slice_index + 1

            plane_position = Dataset()
            plane_position.ImagePositionPatient = get_slice_position(mask_image, slice_index)

            segment_identification = Dataset()
            segment_identification.ReferencedSegmentNumber = segment.segment_number

            source_reference = Dataset()
            source_reference.ReferencedSOPClassUID = source_image.SOPClassUID
            source_reference.ReferencedSOPInstanceUID = source_image.SOPInstanceUID
            source_reference.PurposeOfReferenceCodeSequence = Sequence(
                [
                    code_dataset(
                        "121322",
                        "DCM",
                        "Source Image for Image Processing Operation",
                    )
                ]
            )

            derivation = Dataset()
            derivation.DerivationCodeSequence = Sequence(
                [code_dataset("113076", "DCM", "Segmentation")]
            )
            derivation.SourceImageSequence = Sequence([source_reference])

            item = Dataset()
            item.FrameContentSequence = Sequence([frame_content])
            item.PlanePositionSequence = Sequence([plane_position])
            item.SegmentIdentificationSequence = Sequence([segment_identification])
            item.DerivationImageSequence = Sequence([derivation])
            per_frame_items.append(item)

    return Sequence(per_frame_items)


def build_labelmap_per_frame_functional_groups(
    mask_image: sitk.Image,
    source_images: list[Dataset],
) -> Sequence:
    per_frame_items = []
    for slice_index, source_image in enumerate(source_images):
        frame_content = Dataset()
        frame_content.DimensionIndexValues = [slice_index + 1]
        frame_content.StackID = "1"
        frame_content.InStackPositionNumber = slice_index + 1

        plane_position = Dataset()
        plane_position.ImagePositionPatient = get_slice_position(mask_image, slice_index)

        source_reference = Dataset()
        source_reference.ReferencedSOPClassUID = source_image.SOPClassUID
        source_reference.ReferencedSOPInstanceUID = source_image.SOPInstanceUID
        source_reference.PurposeOfReferenceCodeSequence = Sequence(
            [
                code_dataset(
                    "121322",
                    "DCM",
                    "Source Image for Image Processing Operation",
                )
            ]
        )

        derivation = Dataset()
        derivation.DerivationCodeSequence = Sequence(
            [code_dataset("113076", "DCM", "Segmentation")]
        )
        derivation.SourceImageSequence = Sequence([source_reference])

        item = Dataset()
        item.FrameContentSequence = Sequence([frame_content])
        item.PlanePositionSequence = Sequence([plane_position])
        item.DerivationImageSequence = Sequence([derivation])
        per_frame_items.append(item)

    return Sequence(per_frame_items)


def build_segment_sequence(
    *,
    segments: list[SegmentMask],
    segment_algorithm_type: str,
    segment_algorithm_name: str | None,
    segment_property_category: Dataset,
    segment_property_type: Dataset,
) -> Sequence:
    segment_items = []
    for segment_mask in segments:
        segment = Dataset()
        segment.SegmentNumber = segment_mask.segment_number
        segment.SegmentLabel = segment_mask.segment_label
        if segment_mask.source_label is not None:
            segment.SegmentDescription = f"Source NIfTI label {segment_mask.source_label}"
        segment.SegmentAlgorithmType = segment_algorithm_type
        if segment_algorithm_type != "MANUAL" or segment_algorithm_name:
            segment.SegmentAlgorithmName = segment_algorithm_name or "nii2dcm"
        segment.SegmentedPropertyCategoryCodeSequence = Sequence(
            [segment_property_category.copy()]
        )
        segment.SegmentedPropertyTypeCodeSequence = Sequence([segment_property_type.copy()])
        segment_items.append(segment)
    return Sequence(segment_items)


def normalize_content_label(label: str) -> str:
    normalized = "".join(character if character.isalnum() else "_" for character in label.upper())
    normalized = "_".join(part for part in normalized.split("_") if part)
    return (normalized[:16] or "SEGMENTATION")


def write_dicom_seg(
    mask_path: Path,
    source_dicom_dir: Path,
    output_path: Path,
    *,
    segment_label: str,
    segment_algorithm_type: str,
    segment_algorithm_name: str | None,
    segment_property_category: Dataset,
    segment_property_type: Dataset,
    seg_series_number: int,
    seg_series_description: str,
    seg_content_label: str,
    seg_mask_label: int | None,
    seg_preserve_labels: bool,
    seg_labelmap: bool,
    segment_label_prefix: str | None,
    mask_image_override: sitk.Image | None = None,
) -> int:
    source_images = load_source_dicom_series(source_dicom_dir)
    reference = source_images[0]
    mask_image = mask_image_override if mask_image_override is not None else sitk.ReadImage(str(mask_path))
    if mask_image.GetDimension() != 3:
        raise ValueError(f"Expected a 3D tumor mask image, got {mask_image.GetDimension()}D")

    mask_array = sitk.GetArrayFromImage(mask_image)
    segments = build_segment_masks(
        mask_array,
        seg_mask_label=seg_mask_label,
        seg_preserve_labels=seg_preserve_labels,
        seg_labelmap=seg_labelmap,
        segment_label=segment_label,
        segment_label_prefix=segment_label_prefix,
    )
    label_array = to_label_array(mask_array) if seg_labelmap else None
    reference_mask = label_array if label_array is not None else segments[0].mask
    if reference_mask.shape[0] != len(source_images):
        raise ValueError(
            "Mask slice count does not match CT DICOM slice count: "
            f"{reference_mask.shape[0]} != {len(source_images)}"
        )
    if (
        reference_mask.shape[1] != int(reference.Rows)
        or reference_mask.shape[2] != int(reference.Columns)
    ):
        raise ValueError(
            "Mask rows/columns do not match CT DICOM rows/columns: "
            f"{reference_mask.shape[1:]} != {(int(reference.Rows), int(reference.Columns))}"
        )

    require_new_output_file(output_path)

    now = datetime.now()
    sop_instance_uid = generate_uid()
    sop_class_uid = LabelMapSegmentationStorage if seg_labelmap else SegmentationStorage
    file_meta = FileMetaDataset()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.MediaStorageSOPClassUID = sop_class_uid
    file_meta.MediaStorageSOPInstanceUID = sop_instance_uid
    file_meta.ImplementationClassUID = generate_uid()

    dataset = FileDataset(str(output_path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    dataset.is_little_endian = True
    dataset.is_implicit_VR = False

    dataset.SpecificCharacterSet = "ISO_IR 100"
    dataset.SOPClassUID = sop_class_uid
    dataset.SOPInstanceUID = sop_instance_uid

    for keyword in (
        "PatientName",
        "PatientID",
        "PatientBirthDate",
        "PatientSex",
        "StudyInstanceUID",
        "StudyID",
        "StudyDate",
        "StudyTime",
        "AccessionNumber",
        "ReferringPhysicianName",
    ):
        copy_if_present(dataset, reference, keyword)
    if "PatientName" not in dataset:
        dataset.PatientName = "Anonymous"
    if "PatientID" not in dataset:
        dataset.PatientID = "ANON0001"
    if "StudyInstanceUID" not in dataset:
        dataset.StudyInstanceUID = generate_uid()
    if "StudyID" not in dataset:
        dataset.StudyID = "1"
    if "StudyDate" not in dataset:
        dataset.StudyDate = now.strftime("%Y%m%d")
    if "StudyTime" not in dataset:
        dataset.StudyTime = now.strftime("%H%M%S")
    if "AccessionNumber" not in dataset:
        dataset.AccessionNumber = ""
    if "ReferringPhysicianName" not in dataset:
        dataset.ReferringPhysicianName = ""

    dataset.Modality = "SEG"
    dataset.SeriesInstanceUID = generate_uid()
    dataset.SeriesNumber = seg_series_number
    dataset.SeriesDescription = seg_series_description
    dataset.SeriesDate = now.strftime("%Y%m%d")
    dataset.SeriesTime = now.strftime("%H%M%S")

    dataset.FrameOfReferenceUID = reference.FrameOfReferenceUID
    dataset.PositionReferenceIndicator = ""

    dataset.Manufacturer = "nii2dcm"
    dataset.ManufacturerModelName = "nii2dcm"
    dataset.DeviceSerialNumber = "0"
    dataset.SoftwareVersions = "1"

    dataset.InstanceNumber = 1
    dataset.ImageType = ["DERIVED", "PRIMARY"]
    dataset.ContentDate = now.strftime("%Y%m%d")
    dataset.ContentTime = now.strftime("%H%M%S")
    dataset.InstanceCreationDate = dataset.ContentDate
    dataset.InstanceCreationTime = dataset.ContentTime
    dataset.ContentLabel = normalize_content_label(seg_content_label)
    dataset.ContentDescription = seg_series_description
    dataset.ContentCreatorName = "nii2dcm"

    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.Rows = reference_mask.shape[1]
    dataset.Columns = reference_mask.shape[2]
    dataset.NumberOfFrames = (
        reference_mask.shape[0] if seg_labelmap else reference_mask.shape[0] * len(segments)
    )
    if seg_labelmap:
        max_segment_number = max(segment.segment_number for segment in segments)
        if max_segment_number <= np.iinfo(np.uint8).max:
            dataset.BitsAllocated = 8
            dataset.BitsStored = 8
            dataset.HighBit = 7
        else:
            dataset.BitsAllocated = 16
            dataset.BitsStored = 16
            dataset.HighBit = 15
    else:
        dataset.BitsAllocated = 1
        dataset.BitsStored = 1
        dataset.HighBit = 0
    dataset.PixelRepresentation = 0
    dataset.BurnedInAnnotation = "NO"
    dataset.LossyImageCompression = "00"

    dataset.SegmentationType = "LABELMAP" if seg_labelmap else "BINARY"
    dataset.SegmentsOverlap = "NO"
    if seg_labelmap:
        dataset.PixelPaddingValue = 0
    dataset.SegmentSequence = build_segment_sequence(
        segments=segments,
        segment_algorithm_type=segment_algorithm_type,
        segment_algorithm_name=segment_algorithm_name,
        segment_property_category=segment_property_category,
        segment_property_type=segment_property_type,
    )

    (
        dataset.DimensionOrganizationSequence,
        dataset.DimensionIndexSequence,
    ) = build_dimension_sequences(include_segment_dimension=not seg_labelmap)
    dataset.DimensionOrganizationType = "3D"
    dataset.SharedFunctionalGroupsSequence = build_seg_shared_functional_groups(mask_image)
    if seg_labelmap:
        dataset.PerFrameFunctionalGroupsSequence = build_labelmap_per_frame_functional_groups(
            mask_image,
            source_images,
        )
    else:
        dataset.PerFrameFunctionalGroupsSequence = build_seg_per_frame_functional_groups(
            mask_image,
            source_images,
            segments,
        )
    dataset.ReferencedSeriesSequence = build_referenced_series_sequence(source_images)

    if seg_labelmap:
        if dataset.BitsAllocated == 8:
            labelmap_frames = np.ascontiguousarray(reference_mask.astype(np.uint8, copy=False))
            dataset.PixelData = labelmap_frames.tobytes()
            dataset["PixelData"].VR = "OB"
        else:
            labelmap_frames = np.ascontiguousarray(reference_mask.astype("<u2", copy=False))
            dataset.PixelData = labelmap_frames.tobytes()
            dataset["PixelData"].VR = "OW"
        dataset.SmallestImagePixelValue = int(labelmap_frames.min())
        dataset.LargestImagePixelValue = int(labelmap_frames.max())
    else:
        frame_masks = np.stack(
            [
                segment.mask[slice_index]
                for segment in segments
                for slice_index in range(reference_mask.shape[0])
            ],
            axis=0,
        ).astype(np.uint8)
        dataset.PixelData = pack_bits(frame_masks, pad=True)
        dataset["PixelData"].VR = "OB"

    pydicom.dcmwrite(str(output_path), dataset, write_like_original=False)
    return int(np.count_nonzero(reference_mask) if seg_labelmap else sum(segment.mask.sum() for segment in segments))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a 3D NIfTI CT or MR image into DICOM slices, optionally with a "
            "matching tumor mask as a DICOM SEG object."
        )
    )
    parser.add_argument("input", type=Path, help="Path to the input 3D NIfTI image.")
    parser.add_argument("output_dir", type=Path, help="Empty directory for output DICOM slices.")
    parser.add_argument(
        "--mask",
        action="store_true",
        help="Write an unsigned 8-bit tumor-mask label image series instead of a CT HU series.",
    )
    parser.add_argument(
        "--preserve-mask-labels",
        action="store_true",
        help="In mask mode, preserve integer labels 0-255 instead of binarizing nonzero voxels.",
    )
    parser.add_argument(
        "--mask-foreground-value",
        type=int,
        default=1,
        help="In binary mask mode, value used for nonzero voxels. Default: 1.",
    )
    parser.add_argument(
        "--reference-dicom-dir",
        type=Path,
        help=(
            "Optional DICOM series directory to copy patient, study, and frame-of-reference "
            "metadata from. Useful when writing a mask for a converted CT series."
        ),
    )
    parser.add_argument(
        "--seg-mask",
        type=Path,
        help=(
            "Path to a matching 3D NIfTI tumor mask. When provided, the input CT is "
            "converted to DICOM slices and this mask is converted to one DICOM SEG file."
        ),
    )
    parser.add_argument(
        "--seg-output",
        type=Path,
        help="Output path for the DICOM SEG file. Default: <output_dir>\\SEG_Tumor.dcm",
    )
    parser.add_argument(
        "--seg-mask-label",
        type=int,
        help="Optional mask label value to segment. Default: all nonzero voxels.",
    )
    parser.add_argument(
        "--seg-preserve-labels",
        action="store_true",
        help=(
            "Create one DICOM SEG segment for each nonzero integer label in the mask "
            "instead of merging all nonzero voxels."
        ),
    )
    parser.add_argument(
        "--seg-labelmap",
        action="store_true",
        help=(
            "Write the mask as DICOM Label Map Segmentation Storage. This preserves "
            "integer labels in one frame per input slice instead of writing one binary "
            "frame per segment per slice."
        ),
    )
    parser.add_argument(
        "--seg-series-number",
        type=int,
        default=2,
        help="DICOM SeriesNumber for the SEG object.",
    )
    parser.add_argument(
        "--seg-series-description",
        default="Tumor DICOM SEG",
        help="DICOM SeriesDescription and ContentDescription for the SEG object.",
    )
    parser.add_argument(
        "--seg-content-label",
        default="TUMOR_MASK",
        help="DICOM SEG ContentLabel. It will be normalized to DICOM CS format.",
    )
    parser.add_argument(
        "--segment-label",
        default="Tumor",
        help="Segment label stored inside the DICOM SEG SegmentSequence.",
    )
    parser.add_argument(
        "--segment-label-prefix",
        help=(
            "Segment label prefix for --seg-preserve-labels. For example, "
            "'Structure' creates labels 'Structure 1', 'Structure 2', ..."
        ),
    )
    parser.add_argument(
        "--segment-algorithm-type",
        choices=("MANUAL", "SEMIAUTOMATIC", "AUTOMATIC"),
        default="MANUAL",
        help="DICOM SegmentAlgorithmType for the SEG segment.",
    )
    parser.add_argument(
        "--segment-algorithm-name",
        help="DICOM SegmentAlgorithmName. Required by DICOM when the algorithm type is not MANUAL.",
    )
    parser.add_argument(
        "--segment-property-category",
        default="M-01000^SRT^Morphologically Abnormal Structure",
        help="Segmented property category code as CODE_VALUE^SCHEME^MEANING.",
    )
    parser.add_argument(
        "--segment-property-type",
        default="M-80003^SRT^Neoplasm, Primary",
        help="Segmented property type code as CODE_VALUE^SCHEME^MEANING.",
    )
    parser.add_argument("--patient-name", default="Anonymous", help="DICOM PatientName.")
    parser.add_argument("--patient-id", default="ANON0001", help="DICOM PatientID.")
    parser.add_argument("--study-id", default="1", help="DICOM StudyID.")
    parser.add_argument("--series-number", type=int, default=1, help="DICOM SeriesNumber.")
    parser.add_argument(
        "--series-description",
        default=None,
        help="DICOM SeriesDescription.",
    )
    parser.add_argument("--file-prefix", default="IM_", help="Output file name prefix.")
    parser.add_argument("--window-center", type=float, help="Optional DICOM WindowCenter.")
    parser.add_argument("--window-width", type=float, help="Optional DICOM WindowWidth.")
    parser.add_argument(
        "--image-modality",
        choices=("CT", "MR"),
        default="CT",
        help="DICOM modality/SOP class for non-mask image slices. Default: CT.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mask and args.seg_mask is not None:
        raise ValueError("--mask and --seg-mask are separate modes and cannot be used together.")
    if args.seg_preserve_labels and args.seg_mask_label is not None:
        raise ValueError("--seg-preserve-labels and --seg-mask-label cannot be used together.")
    if args.seg_labelmap and args.seg_mask_label is not None:
        raise ValueError("--seg-labelmap and --seg-mask-label cannot be used together.")
    if args.segment_algorithm_type != "MANUAL" and not args.segment_algorithm_name:
        raise ValueError("--segment-algorithm-name is required when algorithm type is not MANUAL.")

    series_description = args.series_description
    if series_description is None:
        series_description = (
            "NIfTI tumor mask" if args.mask else f"NIfTI converted {args.image_modality}"
        )

    if args.seg_mask is not None:
        validate_matching_geometry(args.input, args.seg_mask)

    count = write_dicom_series(
        args.input,
        args.output_dir,
        patient_name=args.patient_name,
        patient_id=args.patient_id,
        study_id=args.study_id,
        series_number=args.series_number,
        series_description=series_description,
        file_prefix=args.file_prefix,
        window_center=args.window_center,
        window_width=args.window_width,
        image_modality=args.image_modality,
        is_mask=args.mask,
        preserve_mask_labels=args.preserve_mask_labels,
        mask_foreground_value=args.mask_foreground_value,
        reference_dicom_dir=args.reference_dicom_dir,
    )
    print(f"Wrote {count} DICOM slices to {args.output_dir}")

    if args.seg_mask is not None:
        seg_output = args.seg_output or (args.output_dir / "SEG_Tumor.dcm")
        foreground_voxels = write_dicom_seg(
            args.seg_mask,
            args.output_dir,
            seg_output,
            segment_label=args.segment_label,
            segment_algorithm_type=args.segment_algorithm_type,
            segment_algorithm_name=args.segment_algorithm_name,
            segment_property_category=parse_code(args.segment_property_category),
            segment_property_type=parse_code(args.segment_property_type),
            seg_series_number=args.seg_series_number,
            seg_series_description=args.seg_series_description,
            seg_content_label=args.seg_content_label,
            seg_mask_label=args.seg_mask_label,
            seg_preserve_labels=args.seg_preserve_labels,
            seg_labelmap=args.seg_labelmap,
            segment_label_prefix=args.segment_label_prefix,
        )
        seg_kind = "DICOM LABELMAP SEG" if args.seg_labelmap else "DICOM SEG"
        print(f"Wrote {seg_kind} to {seg_output} ({foreground_voxels} foreground voxels)")


if __name__ == "__main__":
    main()
