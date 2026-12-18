"""Train an LSTM text classifier from scratch on Kazakh, Russian, and mixed reviews.

All vocabulary building and model selection happen strictly on train.csv and val.csv.
Test set evaluation is deferred to src/evaluate.py.
"""

from __future__ import annotations

import argparse
import os
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from utils import (
    LABELS,
    compute_class_weights,
    compute_metrics,
    get_device,
    get_device_label,
    load_split,
    save_json,
    save_predictions_csv,
    seed_everything,
    tokenize_words,
    upsert_experiment_log,
)

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def build_vocab(texts: list[str], min_freq: int = 2, max_vocab: int = 20000) -> dict[str, int]:
    counter = Counter()
    for text in texts:
        counter.update(tokenize_words(text))
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for tok, freq in counter.most_common(max_vocab):
        if freq < min_freq:
            break
        vocab[tok] = len(vocab)
    return vocab


def encode_text(text: str, vocab: dict[str, int], max_len: int) -> list[int]:
    tokens = tokenize_words(text)[:max_len]
    unk_id = vocab[UNK_TOKEN]
    ids = [vocab.get(tok, unk_id) for tok in tokens]
    if not ids:
        ids = [unk_id]
    return ids


class ReviewWordDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], vocab: dict[str, int], max_len: int):
        self.encoded = [encode_text(t, vocab, max_len) for t in texts]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.encoded[idx], self.labels[idx]


def collate_batch(batch):
    seqs, labels = zip(*batch)
    max_len = max(len(s) for s in seqs)
    padded = torch.zeros((len(seqs), max_len), dtype=torch.long)
    mask = torch.zeros((len(seqs), max_len), dtype=torch.bool)
    for i, s in enumerate(seqs):
        padded[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, : len(s)] = True
    return padded, mask, torch.tensor(labels, dtype=torch.long)


class ReviewLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        emb_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.35,
        bidirectional: bool = True,
        num_classes: int = len(LABELS),
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.emb_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            emb_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(out_dim * 2, num_classes),
        )

    def forward(self, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.emb_drop(self.embedding(input_ids))
        h, _ = self.lstm(x)

        mask_f = mask.unsqueeze(-1).float()
        lengths = mask_f.sum(dim=1).clamp(min=1.0)
        mean_pool = (h * mask_f).sum(dim=1) / lengths

        h_masked = h.masked_fill(~mask.unsqueeze(-1), -1e9)
        max_pool = h_masked.max(dim=1).values

        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        return self.head(pooled)


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_probs = []
    all_labels = []
    for input_ids, mask, labels in loader:
        input_ids = input_ids.to(device)
        mask = mask.to(device)
        labels = labels.to(device)
        logits = model(input_ids, mask)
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


def train_one_seed(args, seed: int, train_df, val_df, device: torch.device):
    seed_everything(seed)
    run_id = f"{args.run_prefix}_s{seed}"
    print(f"\n=== Starting {run_id} on {get_device_label(device)} ===")

    vocab = build_vocab(train_df["review_text"].tolist(), min_freq=args.min_freq, max_vocab=args.max_vocab)
    print(f"Vocab size (built on train only, min_freq={args.min_freq}): {len(vocab)}")

    train_ds = ReviewWordDataset(train_df["review_text"].tolist(), train_df["label_id"].tolist(), vocab, args.max_len)
    val_ds = ReviewWordDataset(val_df["review_text"].tolist(), val_df["label_id"].tolist(), vocab, args.max_len)

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch, generator=g)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collate_batch)

    bidirectional = not args.unidirectional
    model = ReviewLSTM(
        vocab_size=len(vocab),
        emb_dim=args.emb_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        bidirectional=bidirectional,
    ).to(device)

    weights = compute_class_weights(train_df["label_id"].values, mode=args.class_weights)
    if weights is not None:
        weights = weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-5
    )

    os.makedirs("checkpoints", exist_ok=True)
    ckpt_path = f"checkpoints/{run_id}.pt"

    history = {"train_loss": [], "val_loss": [], "val_macro_f1": [], "val_acc": []}
    best_f1 = -1.0
    best_acc = 0.0
    best_epoch = 0
    best_probs = None
    no_improve = 0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for input_ids, mask, labels in train_loader:
            input_ids = input_ids.to(device)
            mask = mask.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(input_ids, mask)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            n_seen += labels.size(0)

        train_loss = running_loss / max(n_seen, 1)
        val_loss, y_true, y_pred, probs = evaluate_loader(model, val_loader, criterion, device)
        metrics = compute_metrics(y_true, y_pred, val_df["language"].values)
        val_f1 = metrics["macro_f1"]
        val_acc = metrics["accuracy"]

        scheduler.step(val_f1)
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
            no_improve = 0
            torch.save(
                {
                    "run_id": run_id,
                    "model_type": "lstm",
                    "state_dict": model.state_dict(),
                    "vocab": vocab,
                    "config": {
                        "vocab_size": len(vocab),
                        "emb_dim": args.emb_dim,
                        "hidden_dim": args.hidden_dim,
                        "num_layers": args.num_layers,
                        "dropout": args.dropout,
                        "bidirectional": bidirectional,
                        "max_len": args.max_len,
                    },
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": best_f1,
                    "best_val_acc": best_acc,
                },
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, val_macro_f1={best_f1:.4f})")
                break

    duration = round(time.time() - t0, 1)
    save_json(
        {
            "run_id": run_id,
            "model_type": "lstm",
            "seed": seed,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_f1,
            "best_val_acc": best_acc,
            "history": history,
        },
        f"results/histories/{run_id}.json",
    )
    save_predictions_csv(val_df, best_probs, f"results/val_predictions/{run_id}_val_preds.csv")

    upsert_experiment_log(
        {
            "run_id": run_id,
            "model_type": "lstm",
            "model_name": f"{'BiLSTM' if bidirectional else 'UniLSTM'}-{args.num_layers}L-h{args.hidden_dim}",
            "seed": seed,
            "max_len": args.max_len,
            "freeze_backbone": False,
            "class_weights": args.class_weights,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "best_epoch": best_epoch,
            "val_macro_f1": round(best_f1, 4),
            "val_acc": round(best_acc, 4),
            "duration_sec": duration,
            "device": get_device_label(device),
            "status": "completed",
            "notes": args.notes,
        }
    )
    print(f"Finished {run_id} in {duration}s | best_epoch={best_epoch} | val_macro_f1={best_f1:.4f} | val_acc={best_acc:.4f}")
    return best_f1, best_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--val", default="data/val.csv")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--run-prefix", default="lstm_bilstm")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--min-freq", type=int, default=2)
    ap.add_argument("--max-vocab", type=int, default=20000)
    ap.add_argument("--emb-dim", type=int, default=128)
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.35)
    ap.add_argument("--unidirectional", action="store_true")
    ap.add_argument("--class-weights", choices=["sqrt_inv", "inv", "none"], default="sqrt_inv")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    device = get_device()
    train_df = load_split(args.train)
    val_df = load_split(args.val)

    f1s, accs = [], []
    for seed in args.seeds:
        f1, acc = train_one_seed(args, seed, train_df, val_df, device)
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
