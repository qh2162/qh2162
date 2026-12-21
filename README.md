# Hi, I’m Qiao Huang

**medical imaging + LLM agents + clinical trial design**


I build practical tools for medical imaging, machine learning, and computer vision.

## Featured project: Medical Imaging Utilities

This repository includes reusable, research-oriented workflows for medical-image interoperability and quantitative imaging:

- [NIfTI to DICOM / DICOM SEG converter](./nii2dcm.py): converts 3D CT or MR NIfTI volumes into DICOM image series, with binary, multi-segment, and label-map SEG support.
- [DICOM series comparator](./dicom_series_compare.py): checks directory-tree inventories and Pixel Data consistency using relative paths and hashes.
- [CT-RadScore radiomics scaffold](./extract_features.py): PyRadiomics feature extraction and survival-modeling utilities, with [configuration](./ct_radscore_pyradiomics.yaml) and [training code](./train_survival.py).

### Quick start

```powershell
python -m pip install SimpleITK pydicom numpy
python .\nii2dcm.py .\input_ct.nii.gz .\dicom_output --patient-id ANON001 --patient-name "Anonymous"
```

## Recent focus

- Medical-image segmentation workflows, with robust preprocessing, inference, and evaluation
- Radiomics and quantitative-imaging pipelines for reproducible research
- Deep-learning experiments for 3D imaging
- DICOM, NIfTI, and segmentation interoperability tooling

## Scope and safety

These utilities are for research, development, and data-engineering workflows only. They are not validated medical devices and must not be used for diagnosis, treatment planning, or other clinical decision-making. Use de-identified data and verify image geometry and metadata before downstream use.

## Tools I work with

Python · PyTorch · MONAI · NumPy · SimpleITK · pydicom · OpenCV · Docker · Git
