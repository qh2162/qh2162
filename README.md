# Hi, I'm Qiao Huang

**Medical AI Scientist | Multimodal Foundation Models | Agentic AI | Biomedical Machine Learning**

I build and evaluate multimodal AI systems for biomedical applications, combining foundation model adaptation, quantitative medical imaging, tool-augmented agents, and reproducible machine learning.

My work emphasizes reliable evaluation, practical engineering, and evidence-driven model selection.

## Selected Projects

| Project | Technical Focus | Selected Results |
|---|---|---|
| [Medical VLM Fine-tuning](https://github.com/qh2162/medical-vlm-finetune) | Qwen2.5-VL-3B, LoRA, GRPO, AWS SageMaker | Recommended frozen-LoRA B1 mixed score 0.8340 on 1,061 SLAKE test questions over 96 images (mean of closed exact-match and open token-recall, not percent-correct; a repeatedly used benchmark, not an untouched test set). Projector adaptation B2 (0.8466) and GRPO C1 (0.8334) were NO WIN under prespecified criteria |
| [Oncology Agent](https://github.com/qh2162/oncology-agent) | Agentic AI, DICOM, Radiomics, Survival Modeling | 422 NSCLC patients; clinical+radiomics pooled out-of-fold C-index 0.6064 vs 0.5496 clinical-only, but log-volume alone reaches 0.6070, so an increment beyond tumor volume is not established (+0.0088 vs clinical+log-volume, 95% CI −0.016 to +0.034) and the imaging gain did not transport to an external cohort (Δ −0.023, CI includes 0). Classical FLAIR-threshold BraTS segmenter, thresholds selected on 10 dev cases: median Dice 0.866 on 30 evaluation cases |
| [Medical RAG](https://github.com/qh2162/medical-rag) | Hybrid Retrieval, RAG, Biomedical QA | 60% → 70% observed accuracy on a 100-question closed-corpus evaluation; 85 automated tests passed |
| [Medical VLM Evaluation](https://github.com/qh2162/medical-vlm-eval) | Multimodal Evaluation, Calibration, Failure Analysis | Annotation-assisted 40-case probe: tumor-volume ranking Spearman rho point estimate 0.848 with one slice and 0.918 with five slices, but the paired Δrho 95% CI (−0.005 to +0.183) includes 0, so an improvement is not established; absolute calibration stayed near 0.52× measured volume |
| [PROCOVA Simulation](https://github.com/qh2162/procova-simulation) | Clinical Trial Simulation, Prognostic Covariate Adjustment | Conditional simulation estimates, not demonstrated savings: required enrolled N for 80% power at HR 0.75 is 626 unadjusted vs 568 clinical+imaging-adjusted, a difference driven mainly by the conditional-vs-marginal estimand change; in a component-based v2 simulation the radiomics advantage over clinical+log-volume collapses from 16 to 1 patient when imaging carries no increment beyond volume |

## Research & Engineering Focus

- **Foundation Models:** Supervised fine-tuning, PEFT, LoRA, GRPO, multimodal projector adaptation.
- **Agentic AI:** Function calling, deterministic imaging tools, visual tool-use experiments.
- **Medical Imaging:** 3D segmentation, DICOM processing, radiomics, quantitative image analysis.
- **AI Evaluation:** LLM-as-Judge, calibration, controlled ablations, external evaluation, leakage checks.
- **AI Engineering:** GPU training, automated testing, checkpoint management, reproducible experiments.

## Evidence-Driven Model Development

I evaluate whether additional model complexity produces meaningful gains. Projector adaptation (B2, 0.8466 vs B1 0.8340) and GRPO (C1, 0.8334) did not meet prespecified improvement criteria in the reported medical VQA experiments, so B1 remains the recommended checkpoint. The evaluated GRPO run stopped prematurely at step 21 of 80, so that NO WIN applies to the evaluated checkpoint, not the full protocol. Predicted ROI cropping produced unfavorable validation-probe results (mean mixed score 0.5400 for predicted crops vs 0.8333 for full images on 50 validation questions; mean scores, not percents).

These findings inform model selection and system design rather than being omitted from the research record.

## Technical Stack

Python · PyTorch · Hugging Face Transformers · PEFT · LoRA · TRL · GRPO · RAG · Hybrid Retrieval · AWS SageMaker · scikit-learn · pydicom · Git

## Scope

Independent research and engineering demonstrations. Not intended for clinical use or medical decision-making. Clinical-trial simulation findings are conditional estimates, not demonstrated clinical benefits.
