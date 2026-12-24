# Cortex AI — Project Description

## Problem

Radiology review workflows benefit from transparent, human-supervised tools that organize MRI slices and surface model evidence without presenting predictions as diagnosis.

## Solution

Cortex AI combines an approved-dataset workstation, a ResNet18 multiclass baseline, evidence-grounded summaries, human review and audit/history workflows.

## Architecture

Vanilla HTML/CSS/JavaScript connects to FastAPI. SQLite stores reviews and audit actions. PyTorch performs model training and inference. Optional Groq integration generates cautious summaries; deterministic offline fallback remains available.

## Dataset methodology

The official repository is used exclusively. It contains 5,712 JPG images in four folder labels. Exact duplicate copies are removed. The split is stratified at the image level because no patient identifiers or official split were available.

## Evaluation status

The quick one-epoch ResNet18 baseline was evaluated on 829 held-out image-level test samples:

- Accuracy: 0.9626
- Macro precision: 0.9632
- Macro recall: 0.9618
- Macro F1: 0.9622

The split and metric history are image-level, not patient-level, because no patient identifiers were available.

## Summary generation and judging

Groq summary generation is configured with `openai/gpt-oss-20b`. The summary judge uses the separate `openai/gpt-oss-120b` model. Both remain evidence-grounded and return to deterministic fallback behavior if the API is unavailable.

No human summary scores are currently claimed. The manual 0–5 interface and human-versus-LLM comparison endpoint are implemented but comparison data remains pending until reviewers submit actual scores.

## Dataset integrity

No duplicate file overlaps exist between train, validation and test splits. Exact duplicate copies within the source dataset were removed. Patient identifiers were not present, so image-level splitting is the documented limitation.

## Risks and limitations

- Image-level splits may cause leakage.
- MRI labels and metadata do not establish lesion segmentation.
- Grad-CAM represents model attention, not a lesion boundary.
- Offline summaries are templates.
- The prototype is not clinically validated.
