import json
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from torchvision import models
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.dataset import make_split, verify_dataset
from ml.train import MRIDataset


def main():
    model_dir = ROOT / "models"
    results_dir = ROOT / "results"
    checkpoint = model_dir / "cortex_resnet18.pt"
    metadata_path = model_dir / "model_metadata.json"
    if not checkpoint.exists() or not metadata_path.exists():
        print("Evaluation pending: trained checkpoint unavailable")
        return
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    verified = verify_dataset(ROOT / "data" / "official_dataset" / "Training")
    _, _, test = make_split(verified["records"])
    class_to_idx = metadata["class_to_idx"]
    idx_to_class = metadata["idx_to_class"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_to_idx))
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model = model.to(device)
    model.eval()
    loader = DataLoader(MRIDataset(test, class_to_idx), batch_size=32, shuffle=False, num_workers=0)
    y_true = []
    y_pred = []
    y_score = []
    image_ids = []
    for batch_index, (inputs, targets) in enumerate(loader):
        inputs = inputs.to(device)
        with torch.no_grad():
            probabilities = torch.softmax(model(inputs), dim=1)
        for row, (target, probability) in enumerate(zip(targets.tolist(), probabilities.cpu().tolist())):
            record_index = batch_index * loader.batch_size + row
            if record_index >= len(test):
                break
            predicted_idx = max(range(len(probability)), key=probability.__getitem__)
            y_true.append(target)
            y_pred.append(predicted_idx)
            y_score.append(max(probability))
            image_ids.append(test[record_index]["path"])

    labels = list(range(len(class_to_idx)))
    per_class = classification_report(
        y_true, y_pred, labels=labels, target_names=[idx_to_class[str(i)] for i in labels],
        output_dict=True, zero_division=0,
    )
    metrics = {
        "status": "available",
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "specificity": {},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "class_labels": [idx_to_class[str(i)] for i in labels],
        "per_class": per_class,
        "test_images": len(test),
    }
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    for i, label in enumerate(metrics["class_labels"]):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        metrics["specificity"][label] = float(tn / (tn + fp)) if (tn + fp) else 0.0

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame({
        "image_id": [str(Path(p).relative_to(ROOT)) for p in image_ids],
        "actual_class": [idx_to_class[str(i)] for i in y_true],
        "predicted_class": [idx_to_class[str(i)] for i in y_pred],
        "score": y_score,
    }).to_csv(results_dir / "predictions.csv", index=False)
    (results_dir / "evaluation_report.md").write_text(
        "# Evaluation Report\n\n"
        f"Test images: {len(test)}\n\n"
        f"Accuracy: {metrics['accuracy']:.4f}\n\n"
        f"Macro precision: {metrics['precision']:.4f}\n\n"
        f"Macro recall: {metrics['recall']:.4f}\n\n"
        f"Macro F1: {metrics['f1']:.4f}\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
