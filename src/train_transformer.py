"""Fine-tune a pretrained multilingual Transformer for 5-class review classification.

Supports both full fine-tuning and frozen-backbone feature extraction (--freeze-backbone).
Model selection happens strictly on val.csv; test evaluation is run once in src/evaluate.py.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from utils import (
    ID2LABEL,
    LABEL2ID,
    LABELS,
    compute_class_weights,
    compute_metrics,
    get_device,
    get_device_label,
    load_split,
    save_json,
    save_predictions_csv,
    seed_everything,
    upsert_experiment_log,
)


class ReviewTransformerDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_len,
            padding=False,
        )
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def make_collate_fn(tokenizer):
    def collate(batch):
        labels = torch.tensor([x.pop("labels") for x in batch], dtype=torch.long)
        padded = tokenizer.pad(batch, padding=True, return_tensors="pt")
        padded["labels"] = labels
        return padded

    return collate


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_probs = []
    all_labels = []
    for batch in loader:
        labels = batch.pop("labels").to(device)
        inputs = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**inputs)
        logits = outputs.logits
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        total_n += labels.size(0)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.cpu().numpy())
    probs = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    y_pred = probs.argmax(axis=1)
    return total_loss / max(total_n, 1), y_true, y_pred, probs


def freeze_encoder(model: nn.Module) -> tuple[int, int]:
    for param in model.base_model.parameters():
        param.requires_grad = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def train_one_seed(args, seed: int, train_df, val_df, tokenizer, device: torch.device):
    seed_everything(seed)
    run_id = f"{args.run_prefix}_s{seed}"
    print(f"\n=== Starting {run_id} ({args.model_name}, freeze={args.freeze_backbone}) on {get_device_label(device)} ===")

    train_ds = ReviewTransformerDataset(train_df["review_text"].tolist(), train_df["label_id"].tolist(), tokenizer, args.max_len)
    val_ds = ReviewTransformerDataset(val_df["review_text"].tolist(), val_df["label_id"].tolist(), tokenizer, args.max_len)

    collate_fn = make_collate_fn(tokenizer)
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, generator=g)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collate_fn)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    if args.freeze_backbone:
        trainable, total = freeze_encoder(model)
        print(f"Frozen backbone: {trainable:,} / {total:,} parameters trainable ({100 * trainable / total:.2f}%)")
    else:
        total = sum(p.numel() for p in model.parameters())
        print(f"Full fine-tuning: {total:,} parameters trainable")

    weights = compute_class_weights(train_df["label_id"].values, mode=args.class_weights)
    if weights is not None:
        weights = weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    ckpt_dir = f"checkpoints/{run_id}"
    os.makedirs(ckpt_dir, exist_ok=True)

    history = {"train_loss": [], "val_loss": [], "val_macro_f1": [], "val_acc": []}
    best_f1 = -1.0
    best_acc = 0.0
    best_epoch = 0
    best_probs = None
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}

            optimizer.zero_grad()
            outputs = model(**inputs)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item() * labels.size(0)
            n_seen += labels.size(0)

        train_loss = running_loss / max(n_seen, 1)
        val_loss, y_true, y_pred, probs = evaluate_loader(model, val_loader, criterion, device)
        metrics = compute_metrics(y_true, y_pred, val_df["language"].values)
        val_f1 = metrics["macro_f1"]
        val_acc = metrics["accuracy"]

        history["train_loss"].append(round(train_loss, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_macro_f1"].append(round(val_f1, 5))
        history["val_acc"].append(round(val_acc, 5))

        print(
            f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} "
            f"| val_loss={val_loss:.4f} | val_macro_f1={val_f1:.4f} | val_acc={val_acc:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_acc = val_acc
            best_epoch = epoch
            best_probs = probs
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)
            save_json(
                {
                    "run_id": run_id,
                    "model_type": "transformer",
                    "model_name": args.model_name,
                    "seed": seed,
                    "max_len": args.max_len,
                    "freeze_backbone": args.freeze_backbone,
                    "class_weights": args.class_weights,
                    "lr": args.lr,
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": best_f1,
                    "best_val_acc": best_acc,
                },
                os.path.join(ckpt_dir, "run_meta.json"),
            )

    duration = round(time.time() - t0, 1)
    save_json(
        {
            "run_id": run_id,
            "model_type": "transformer",
            "model_name": args.model_name,
            "seed": seed,
            "freeze_backbone": args.freeze_backbone,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_f1,
            "best_val_acc": best_acc,
            "history": history,
        },
        f"results/histories/{run_id}.json",
    )
    save_predictions_csv(val_df, best_probs, f"results/val_predictions/{run_id}_val_preds.csv")

    status = "failed_collapse" if best_f1 < 0.25 else "completed"
    upsert_experiment_log(
        {
            "run_id": run_id,
            "model_type": "transformer",
            "model_name": args.model_name,
            "seed": seed,
            "max_len": args.max_len,
            "freeze_backbone": args.freeze_backbone,
            "class_weights": args.class_weights,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "best_epoch": best_epoch,
            "val_macro_f1": round(best_f1, 4),
            "val_acc": round(best_acc, 4),
            "duration_sec": duration,
            "device": get_device_label(device),
            "status": status,
            "notes": args.notes,
        }
    )
    print(f"Finished {run_id} in {duration}s | best_epoch={best_epoch} | val_macro_f1={best_f1:.4f} | val_acc={best_acc:.4f}")
    return best_f1, best_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--val", default="data/val.csv")
    ap.add_argument("--model-name", default="xlm-roberta-base")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--run-prefix", default="xlmr_ft")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--class-weights", choices=["sqrt_inv", "inv", "none"], default="sqrt_inv")
    ap.add_argument("--freeze-backbone", action="store_true")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    device = get_device()
    train_df = load_split(args.train)
    val_df = load_split(args.val)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    f1s, accs = [], []
    for seed in args.seeds:
        f1, acc = train_one_seed(args, seed, train_df, val_df, tokenizer, device)
        f1s.append(f1)
        accs.append(acc)

    if len(f1s) > 1:
        print(
            f"\nSummary ({args.run_prefix}, {len(f1s)} seeds): "
            f"val_macro_f1 = {np.mean(f1s):.4f} ± {np.std(f1s, ddof=1):.4f} | "
            f"val_acc = {np.mean(accs):.4f} ± {np.std(accs, ddof=1):.4f}"
        )


if __name__ == "__main__":
    main()
