import json
import threading
from pathlib import Path

import torch
from PIL import Image
from torchvision import models

from backend.config import MODEL_DIR
from ml.preprocessing import image_transform


class ModelService:
    def __init__(self):
        self.model = None
        self.metadata = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lock = threading.Lock()
        self.load()

    def load(self):
        checkpoint = MODEL_DIR / "cortex_resnet18.pt"
        metadata_path = MODEL_DIR / "model_metadata.json"
        if not checkpoint.exists() or not metadata_path.exists():
            return
        try:
            self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            class_count = len(self.metadata["class_to_idx"])
            model = models.resnet18(weights=None)
            model.fc = torch.nn.Linear(model.fc.in_features, class_count)
            model.load_state_dict(torch.load(checkpoint, map_location=self.device))
            model.eval()
            self.model = model.to(self.device)
        except Exception:
            self.model = None
            self.metadata = None

    def status(self):
        return {
            "available": self.model is not None,
            "device": str(self.device),
            "model_version": self.metadata.get("model_type", "none") if self.metadata else "none",
            "message": "Checkpoint loaded" if self.model is not None else "Evaluation pending: no trained checkpoint",
        }

    def predict_path(self, path: str):
        if self.model is None:
            return None
        image = Image.open(path).convert("RGB")
        tensor = image_transform(False)(image).unsqueeze(0).to(self.device)
        with self.lock, torch.no_grad():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0]
        values = probabilities.detach().cpu().numpy()
        idx_to_class = self.metadata["idx_to_class"]
        winner = int(values.argmax())
        classes = {idx_to_class[str(i)]: float(values[i]) for i in range(len(values))}
        predicted = idx_to_class[str(winner)]
        abnormal = predicted != "notumor"
        threshold = float(self.metadata.get("threshold", 0.5))
        return {
            "predicted_class": predicted,
            "abnormality_score": float(values[winner]),
            "flagged": abnormal and float(values[winner]) >= threshold,
            "confidence": float(values[winner]),
            "probabilities": classes,
            "uncertainty": "high" if float(values[winner]) < 0.65 else "low",
            "threshold": threshold,
            "model_version": self.metadata.get("model_type", "ResNet18"),
        }
