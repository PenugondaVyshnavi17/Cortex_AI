import hashlib
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image
from sklearn.model_selection import train_test_split


def verify_dataset(root: Path) -> Dict:
    classes = sorted([p.name for p in root.iterdir() if p.is_dir()])
    records = []
    bad = []
    hashes = set()
    duplicate_count = 0
    for class_name in classes:
        for path in sorted((root / class_name).glob("*")):
            if not path.is_file():
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in hashes:
                duplicate_count += 1
                continue
            hashes.add(digest)
            try:
                with Image.open(path) as image:
                    image.verify()
                records.append({"path": str(path), "label": class_name})
            except Exception as exc:
                bad.append({"path": str(path), "error": str(exc)})
    return {
        "classes": classes,
        "records": records,
        "bad": bad,
        "duplicate_count": duplicate_count,
        "class_counts": dict(Counter(r["label"] for r in records)),
    }


def make_split(records: List[Dict], seed: int = 42) -> Tuple[List, List, List]:
    labels = [r["label"] for r in records]
    train_val, test = train_test_split(
        records, test_size=0.15, random_state=seed, stratify=labels
    )
    train_labels = [r["label"] for r in train_val]
    train, val = train_test_split(
        train_val, test_size=0.1765, random_state=seed, stratify=train_labels
    )
    return train, val, test
