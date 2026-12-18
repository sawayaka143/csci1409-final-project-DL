"""Run inference on arbitrary Kazakh, Russian, or mixed reviews using a trained checkpoint.

Supports --trace to print tokenization, token IDs, raw logits, and softmax probabilities
for live defense walkthroughs.
"""

from __future__ import annotations

import argparse
import json
import os

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train_lstm import ReviewLSTM, encode_text
from utils import ID2LABEL, LABELS, get_device, tokenize_words


@torch.no_grad()
def predict_transformer(ckpt_dir: str, texts: list[str], trace: bool = False):
    device = get_device()
    with open(os.path.join(ckpt_dir, "run_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(device)
    model.eval()

    for text in texts:
        enc = tokenizer(text, truncation=True, max_length=meta["max_len"], return_tensors="pt")
        logits = model(**{k: v.to(device) for k, v in enc.items()}).logits.squeeze(0).cpu()
        probs = torch.softmax(logits, dim=-1)
        pred_id = int(probs.argmax().item())

        print(f"\nText: {text}")
        if trace:
            tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())
            print(f"Tokens ({len(tokens)}): {tokens}")
            print(f"Input IDs: {enc['input_ids'][0].tolist()}")
            print("Raw logits:", {LABELS[i]: round(float(logits[i]), 4) for i in range(len(LABELS))})
        print(f"Predicted: {ID2LABEL[pred_id]} ({probs[pred_id].item():.1%})")
        print("Probabilities:", {LABELS[i]: round(float(probs[i]), 4) for i in range(len(LABELS))})


@torch.no_grad()
def predict_lstm(ckpt_path: str, texts: list[str], trace: bool = False):
    device = get_device()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = ReviewLSTM(
        vocab_size=cfg["vocab_size"],
        emb_dim=cfg["emb_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
        bidirectional=cfg["bidirectional"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    vocab = ckpt["vocab"]
    for text in texts:
        ids = encode_text(text, vocab, cfg["max_len"])
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        mask = torch.ones_like(input_ids, dtype=torch.bool)
        logits = model(input_ids, mask).squeeze(0).cpu()
        probs = torch.softmax(logits, dim=-1)
        pred_id = int(probs.argmax().item())

        print(f"\nText: {text}")
        if trace:
            print(f"Word tokens: {tokenize_words(text)[:cfg['max_len']]}")
            print(f"Vocab IDs: {ids}")
            print("Raw logits:", {LABELS[i]: round(float(logits[i]), 4) for i in range(len(LABELS))})
        print(f"Predicted: {ID2LABEL[pred_id]} ({probs[pred_id].item():.1%})")
        print("Probabilities:", {LABELS[i]: round(float(probs[i]), 4) for i in range(len(LABELS))})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="Path to Transformer checkpoint dir or LSTM .pt file")
    ap.add_argument("--text", nargs="+", required=True, help="One or more review texts to classify")
    ap.add_argument("--trace", action="store_true", help="Show tokens, IDs, and raw logits")
    args = ap.parse_args()

    if os.path.isdir(args.checkpoint):
        predict_transformer(args.checkpoint, args.text, trace=args.trace)
    elif os.path.isfile(args.checkpoint):
        predict_lstm(args.checkpoint, args.text, trace=args.trace)
    else:
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")


if __name__ == "__main__":
    main()
