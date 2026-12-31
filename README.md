# Hi, I'm Qiao Huang

**Medical AI Scientist | Multimodal Foundation Models | Agentic AI | Biomedical Machine Learning**

I build and evaluate multimodal AI systems for biomedical applications, combining foundation model adaptation, quantitative medical imaging, tool-augmented agents, and reproducible machine learning.

My work emphasizes reliable evaluation, practical engineering, and evidence-driven model selection.

## Selected Projects

| Project | Technical Focus | Selected Results |
|---|---|---|
| [Medical VLM Fine-tuning](https://github.com/qh2162/medical-vlm-finetune) | Qwen2.5-VL-3B, LoRA, GRPO, AWS SageMaker | 83.40% recommended SFT mixed score across 1,061 held-out SLAKE questions |
| [Oncology Agent](https://github.com/qh2162/oncology-agent) | Agentic AI, DICOM, Radiomics, Survival Modeling | 422 NSCLC patients; 0.866 median Dice on 30 held-out BraTS cases |
| [Medical VLM Evaluation](https://github.com/qh2162/medical-vlm-eval) | Multimodal Evaluation, Calibration, Failure Analysis | Volume ranking correlation improved from 0.848 to 0.918 with additional slices in an annotation-assisted 40-case probe |
| [PROCOVA Simulation](https://github.com/qh2162/procova-simulation) | Clinical Trial Simulation, Prognostic Covariate Adjustment | 2,000 Monte Carlo replications per condition in component-based simulations |

## Research & Engineering Focus

- **Foundation Models:** Supervised fine-tuning, PEFT, LoRA, GRPO, multimodal projector adaptation.
- **Agentic AI:** Function calling, deterministic imaging tools, visual tool-use experiments.
- **Medical Imaging:** 3D segmentation, DICOM processing, radiomics, quantitative image analysis.
- **AI Evaluation:** LLM-as-Judge, calibration, controlled ablations, external evaluation, leakage prevention.
- **AI Engineering:** GPU training, automated testing, checkpoint management, reproducible experiments.

## Evidence-Driven Model Development

I evaluate whether additional model complexity produces meaningful gains. Projector adaptation and GRPO did not meet prespecified improvement criteria in the reported medical VQA experiments. The evaluated GRPO run stopped prematurely. Predicted ROI cropping produced unfavorable validation-probe results.

These findings inform model selection and system design rather than being omitted from the research record.

## Technical Stack

Python · PyTorch · Hugging Face Transformers · PEFT · LoRA · TRL · GRPO · AWS SageMaker · MONAI · scikit-learn · SimpleITK · pydicom · OpenCV · Docker · Git

## Scope

Independent research and engineering demonstrations. Not intended for clinical use or medical decision-making. Clinical-trial simulation findings are conditional estimates, not demonstrated clinical benefits.
