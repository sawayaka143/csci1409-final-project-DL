"""Shared constants, seeding, metrics, and experiment logging utilities."""

from __future__ import annotations

import csv
import json
import os
import platform
import random
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

LABELS = [
    "positive",
    "delivery_problem",
    "quality_defect",
    "wrong_or_missing_item",
    "price_or_service",
]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}
LANGS = ["kazakh", "russian", "mixed"]

# Keeps Latin, Russian Cyrillic, Kazakh Cyrillic letters, and digits.
TOKEN_RE = re.compile(r"[a-zа-яёәіңғүұқөһ0-9]+", re.IGNORECASE)

LOG_COLUMNS = [
    "timestamp",
    "run_id",
    "model_type",
    "model_name",
    "seed",
    "max_len",
    "freeze_backbone",
    "class_weights",
    "lr",
    "batch_size",
    "epochs",
    "best_epoch",
    "val_macro_f1",
    "val_acc",
    "test_macro_f1",
    "test_acc",
    "duration_sec",
    "device",
    "status",
    "notes",
]


def tokenize_words(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_device_label(device: torch.device) -> str:
    if device.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(0)})"
    if device.type == "mps":
        return f"mps ({platform.machine()} Apple Silicon)"
    return f"cpu ({platform.processor() or platform.machine()})"


def load_split(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["review_text"] = df["review_text"].astype(str)
    df["label_id"] = df["label"].map(LABEL2ID)
    if df["label_id"].isna().any():
        bad = df.loc[df["label_id"].isna(), "label"].unique().tolist()
        raise ValueError(f"Unknown labels in {path}: {bad}")
    df["label_id"] = df["label_id"].astype(int)
    return df


def compute_class_weights(label_ids, mode: str = "sqrt_inv") -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = np.bincount(np.asarray(label_ids, dtype=int), minlength=len(LABELS)).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Zero-count class encountered: {counts}")
    total = counts.sum()
    if mode == "inv":
        weights = total / (len(LABELS) * counts)
    elif mode == "sqrt_inv":
        weights = np.sqrt(total / (len(LABELS) * counts))
    else:
        raise ValueError(f"Unknown class_weights mode: {mode}")
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def compute_metrics(y_true, y_pred, languages=None) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(range(len(LABELS))), average="macro", zero_division=0))
    per_class = f1_score(y_true, y_pred, labels=list(range(len(LABELS))), average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))))

    out = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_f1": {LABELS[i]: float(per_class[i]) for i in range(len(LABELS))},
        "confusion_matrix": cm.tolist(),
    }

    if languages is not None:
        langs = np.asarray(languages)
        per_lang = {}
        for lang in LANGS:
            mask = langs == lang
            n = int(mask.sum())
            if n == 0:
                continue
            yt_l = y_true[mask]
            yp_l = y_pred[mask]
            present = sorted(set(yt_l.tolist()) | set(yp_l.tolist()))
            per_lang[lang] = {
                "count": n,
                "accuracy": float(accuracy_score(yt_l, yp_l)),
                "macro_f1": float(f1_score(yt_l, yp_l, labels=list(range(len(LABELS))), average="macro", zero_division=0)),
                "macro_f1_present": float(f1_score(yt_l, yp_l, labels=present, average="macro", zero_division=0)),
            }
        out["per_language"] = per_lang

    return out


def upsert_experiment_log(row: dict, path: str = "results/experiment_log.csv") -> None:
    os.makedirs(Path(path).parent, exist_ok=True)
    rows = []
    if os.path.exists(path):
        with open(path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

    clean_row = {col: row.get(col, "") for col in LOG_COLUMNS}
    if not clean_row["timestamp"]:
        clean_row["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    updated = False
    for i, existing in enumerate(rows):
        if existing.get("run_id") == clean_row["run_id"]:
            for col in LOG_COLUMNS:
                if clean_row[col] != "":
                    existing[col] = clean_row[col]
            rows[i] = existing
            updated = True
            break
    if not updated:
        rows.append(clean_row)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def save_json(obj: dict, path: str) -> None:
    os.makedirs(Path(path).parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_predictions_csv(df: pd.DataFrame, probs: np.ndarray, out_path: str) -> None:
    os.makedirs(Path(out_path).parent, exist_ok=True)
    pred_ids = probs.argmax(axis=1)
    out = pd.DataFrame(
        {
            "id": df["id"].values,
            "language": df["language"].values,
            "true_label": df["label"].values,
            "pred_label": [ID2LABEL[i] for i in pred_ids],
        }
    )
    for idx, label in enumerate(LABELS):
        out[f"prob_{label}"] = np.round(probs[:, idx], 6)
    out.to_csv(out_path, index=False)
