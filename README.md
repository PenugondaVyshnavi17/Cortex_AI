# Cortex AI

Cortex AI is a hackathon research prototype for intelligent brain MRI review. It provides a FastAPI backend, vanilla JavaScript workstation, ResNet18 training/evaluation and audit and PDF-report workflows.

## MRI review workflows

- Browse and search approved dataset images.
- Select one or multiple dataset images for batch analysis.
- Upload one or multiple JPG, PNG, BMP or TIFF MRI images.
- Run real model inference, generate summaries and create Grad-CAM heatmaps.
- Score summaries manually from 0–5 for each judge criterion.
- Compare human and LLM judge totals when both are available.

## Setup

```powershell
cd "C:\Users\User\Desktop\Cortex AI"
python -m pip install -r requirements.txt
copy .env.example .env
```

The project was analyzed with Python 3.12 in this environment. The prompt requests Python 3.11; this host did not provide a Python 3.11 interpreter.

## Train and evaluate

```powershell
python ml/train.py --quick
python ml/evaluate.py
```

Remove `--quick` for the configured full training run:

```powershell
python ml/train.py --epochs 10
python ml/evaluate.py
```

## Run

```powershell
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Open:

- http://127.0.0.1:8000/
- http://127.0.0.1:8000/docs

## Responsible use

Cortex AI is a research prototype for the Mars Shot X Hackathon. It is not clinically validated and must not be used for autonomous medical diagnosis. All AI findings require qualified human review.
