import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.dataset import make_split, verify_dataset
from ml.preprocessing import image_transform


class MRIDataset(Dataset):
    def __init__(self, records, class_to_idx, training=False):
        self.records = records
        self.class_to_idx = class_to_idx
        self.transform = image_transform(training)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = Image.open(record["path"]).convert("RGB")
        return self.transform(image), self.class_to_idx[record["label"]]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    set_seed(42)
    dataset_root = ROOT / "data" / "official_dataset" / "Training"
    verified = verify_dataset(dataset_root)
    train, val, test = make_split(verified["records"])
    class_to_idx = {name: i for i, name in enumerate(verified["classes"])}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = DataLoader(MRIDataset(train, class_to_idx, True), batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(MRIDataset(val, class_to_idx), batch_size=32, shuffle=False, num_workers=0)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(class_to_idx))
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    best_loss = float("inf")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    model_dir = ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    epochs = 1 if args.quick else args.epochs
    for epoch in range(epochs):
        model.train()
        train_loss = train_correct = 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * inputs.size(0)
            train_correct += (outputs.argmax(1) == targets).sum().item()
        train_loss /= len(train)
        train_acc = train_correct / len(train)

        model.eval()
        val_loss = val_correct = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)
                val_correct += (outputs.argmax(1) == targets).sum().item()
        val_loss /= len(val)
        val_acc = val_correct / len(val)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        print(f"epoch={epoch+1}/{epochs} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), model_dir / "cortex_resnet18.pt")

    (model_dir / "model_metadata.json").write_text(json.dumps({
        "model_type": "ResNet18",
        "class_to_idx": class_to_idx,
        "idx_to_class": {str(v): k for k, v in class_to_idx.items()},
        "preprocessing": {"size": 224, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "seed": 42,
        "epochs": epochs,
        "device": str(device),
        "split": {"train": len(train), "validation": len(val), "test": len(test)},
        "threshold": 0.5,
    }, indent=2), encoding="utf-8")
    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print("Training complete")


if __name__ == "__main__":
    main()
