# Hi, I'm Qiao Huang

**Medical AI & Multimodal Evals | NSCLC Prognosis & Agents, VLM
Calibration, Clinical Trial Simulation (PROCOVA) | Reproducible &
Negative-Result-First**

I build and evaluate imaging-derived prognostic models, the agents
that explain them, and the trial designs that can use them as locked
prognostic covariates. Negative results are reported as plainly as
positive ones: several headline findings below are things that did
not work, measured carefully.

## Selected work

- [oncology-agent](https://github.com/qh2162/oncology-agent) —
  NSCLC CT radiomics + clinical ridge-Cox prognostic score driven by
  a function-calling agent. Clinical+radiomics pooled out-of-fold
  C-index 0.6064 vs 0.5496 clinical-only (n=422); log-volume alone
  reaches 0.6070, so the increment beyond tumor volume is not
  established, and the imaging gain did not transport to an
  early-stage surgical external cohort. Cross-modality and
  cross-cancer transfer checks are in the same repository: BraTS/MSD
  segmentation reaches median Dice 0.866 on the held-out evaluation
  split, while sarcoma imaging features do not beat clinical
  features for metastasis prediction (LOO AUC 0.508 vs 0.628).
- [medical-vlm-eval](https://github.com/qh2162/medical-vlm-eval) —
  where vision-language intuition fails (n=40 diagnostic probe,
  contour-annotated slices): five slices improve tumor-volume
  ranking (Spearman rho 0.85 to 0.92) while absolute calibration
  stays near 0.52x measured volume. Trained models calculate; VLMs
  communicate.
- [medical-vlm-finetune](https://github.com/qh2162/medical-vlm-finetune)
  — vision-encoder adaptation and calibration on a CPU budget, plus
  a Medical VQA LoRA study on Qwen2.5-VL-3B (SLAKE, n=1,061):
  frozen-LoRA B1 scores 0.8340 and remains the recommended
  checkpoint. Projector adaptation (B2, 0.8466), GRPO post-training
  (C1, 0.8334), and a predicted-ROI crop probe (54.0% vs 83.3%
  full-image on 50 validation questions) are all reported as
  NO WIN / unfavorable under prespecified criteria — measured,
  documented, and deferred rather than tuned into a headline.
- [procova-simulation](https://github.com/qh2162/procova-simulation)
  — what a locked prognostic score actually saves in a randomized
  survival trial, simulated honestly: required enrolled N for 80%
  power at HR 0.75 is 626 unadjusted, 622 clinical-adjusted, 568
  clinical+imaging-adjusted, 526 with enrichment, 501 with
  enrichment plus adjustment (screening about twice as many).
  A component-based v2 conditional simulation shows the radiomics
  advantage over clinical+log-volume collapsing from 16 to 1
  patient when imaging carries no increment beyond volume; these
  are conditional simulation estimates, and the complete v2
  implementation is not yet published.

<!-- CONDITIONAL — include only after the named work is public;
     do not publish these lines while the repositories are unpushed:
- medical-rag — retrieval-augmented generation over medical
  literature with citation-grounded answers. [CONDITIONAL: add link
  and verified headline numbers only after public push]
- oncology-agent service (v0.2.0) — containerized scoring service
  for the prognostic model. [CONDITIONAL: mention only after the
  service code is public in oncology-agent]
-->

## Also in this repository

Medical Imaging Utilities: NIfTI-to-DICOM / DICOM SEG conversion,
DICOM series comparison, and a CT-RadScore radiomics scaffold
(`nii2dcm.py`, `dicom_series_compare.py`, `extract_features.py`,
`train_survival.py`).

## Scope

Research code on public data. Not clinical advice, not a medical
device, and not a trial-design recommendation for any specific
study.

## Technical stack

Python · PyTorch · Hugging Face Transformers · PEFT / LoRA · TRL /
GRPO · AWS SageMaker · MONAI · scikit-learn · NumPy · SimpleITK ·
pydicom · OpenCV · Docker · Git
