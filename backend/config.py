import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "data" / "official_dataset" / "Training"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
DATABASE_PATH = ROOT / "cortex.db"
FRONTEND_DIR = ROOT / "frontend"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_JUDGE_MODEL = os.getenv("GROQ_JUDGE_MODEL", "llama-3.1-8b-instant")
