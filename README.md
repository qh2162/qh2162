# Medical Imaging Utilities

Small, research-oriented utilities developed for medical-image interoperability and quantitative imaging workflows.

## Contents

- `nii2dcm.py` converts a 3D NIfTI CT or MR image into a DICOM image series. With a matching label mask, it can also create binary, multi-segment, or label-map DICOM SEG objects.
- `dicom_series_compare.py` compares two DICOM directory trees by relative path and Pixel Data hashes, and produces de-identified CSV/JSON consistency reports.
- `ct-radscore/` provides a compact CT radiomics feature-extraction and survival-modeling scaffold based on PyRadiomics.

## Quick start

```powershell
python -m pip install SimpleITK pydicom numpy
python .\nii2dcm.py .\input_ct.nii.gz .\dicom_output `
  --patient-id ANON001 `
  --patient-name "Anonymous" `
  --series-description "Converted CT"
```

To create a DICOM SEG from a matching NIfTI mask:

```powershell
python .\nii2dcm.py .\input_ct.nii.gz .\dicom_output `
  --seg-mask .\tumor_mask.nii.gz `
  --seg-labelmap
```

To compare two DICOM exports:

```powershell
python .\dicom_series_compare.py .\export_a .\export_b .\comparison_report
```

## Scope and safety

These utilities are for research, development, and data-engineering workflows only. They are not validated medical devices and must not be used for diagnosis, treatment planning, or other clinical decision-making. Use de-identified data, verify geometry and metadata before downstream use, and review local governance requirements before handling any protected health information.
