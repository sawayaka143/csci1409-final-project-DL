"""One-time test set evaluation and standalone metric recomputation from saved predictions.

Usage:
  # Run saved checkpoints once on frozen data/test.csv:
  python src/evaluate.py --run-test --runs lstm_bilstm_s42 ...

  # Recompute all reported metrics and figures purely from saved prediction CSVs (no model loading):
  python src/evaluate.py --recompute --lstm-prefix lstm_bilstm --transformer-prefix xlmr_ft
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train_lstm import ReviewLSTM, ReviewWordDataset, collate_batch
from train_transformer import ReviewTransformerDataset
from utils import (
    ID2LABEL,
    LABEL2ID,
    LABELS,
    LANGS,
    compute_metrics,
    get_device,
    load_split,
    save_json,
    save_predictions_csv,
    upsert_experiment_log,
)

SHORT_LABELS = ["positive", "delivery", "quality", "wrong/miss", "price/svc"]


@torch.no_grad()
def predict_lstm(ckpt_path: str, df: pd.DataFrame, device: torch.device) -> np.ndarray:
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

    ds = ReviewWordDataset(df["review_text"].tolist(), df["label_id"].tolist(), ckpt["vocab"], cfg["max_len"])
    loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate_batch)
    all_probs = []
    for input_ids, mask, _ in loader:
        logits = model(input_ids.to(device), mask.to(device))
        all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(all_probs, axis=0)


@torch.no_grad()
def predict_transformer(ckpt_dir: str, df: pd.DataFrame, device: torch.device) -> np.ndarray:
    with open(os.path.join(ckpt_dir, "run_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(device)
    model.eval()

    ds = ReviewTransformerDataset(df["review_text"].tolist(), df["label_id"].tolist(), tokenizer, meta["max_len"])
    loader = DataLoader(ds, batch_size=64, shuffle=False)
    all_probs = []
    for batch in loader:
        batch.pop("labels")
        inputs = {k: v.to(device) for k, v in batch.items()}
        logits = model(**inputs).logits
        all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(all_probs, axis=0)


def run_test_evaluation(run_ids: list[str], test_path: str, preds_dir: str) -> None:
    device = get_device()
    test_df = load_split(test_path)
    print(f"Running ONE-TIME test evaluation on {test_path} ({len(test_df)} rows) using {device}...")

    for run_id in run_ids:
        lstm_ckpt = f"checkpoints/{run_id}.pt"
        tf_ckpt = f"checkpoints/{run_id}"
        if os.path.isfile(lstm_ckpt):
            probs = predict_lstm(lstm_ckpt, test_df, device)
        elif os.path.isdir(tf_ckpt):
            probs = predict_transformer(tf_ckpt, test_df, device)
        else:
            raise FileNotFoundError(f"No checkpoint found for run_id={run_id}")

        out_csv = os.path.join(preds_dir, f"{run_id}_test_preds.csv")
        save_predictions_csv(test_df, probs, out_csv)

        y_true = test_df["label_id"].values
        y_pred = probs.argmax(axis=1)
        m = compute_metrics(y_true, y_pred, test_df["language"].values)
        upsert_experiment_log(
            {
                "run_id": run_id,
                "test_macro_f1": round(m["macro_f1"], 4),
                "test_acc": round(m["accuracy"], 4),
            }
        )
        print(f"  {run_id:30s} | test_macro_f1={m['macro_f1']:.4f} | test_acc={m['accuracy']:.4f}")


def plot_loss_curves(histories_dir: str, lstm_prefix: str, tf_prefix: str, seeds: list[int], out_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=200)
    plt.style.use("seaborn-v0_8-whitegrid")

    for ax, prefix, title in [
        (axes[0], lstm_prefix, "LSTM from Scratch (3 seeds)"),
        (axes[1], tf_prefix, "Fine-tuned Transformer (3 seeds)"),
    ]:
        train_curves, val_curves, f1_curves = [], [], []
        for s in seeds:
            p = os.path.join(histories_dir, f"{prefix}_s{s}.json")
            if not os.path.exists(p):
                continue
            with open(p, "r", encoding="utf-8") as f:
                h = json.load(f)["history"]
            train_curves.append(h["train_loss"])
            val_curves.append(h["val_loss"])
            f1_curves.append(h["val_macro_f1"])

        if not train_curves:
            continue
        for idx, (tc, vc) in enumerate(zip(train_curves, val_curves)):
            ep = np.arange(1, len(tc) + 1)
            ax.plot(ep, tc, color="#1f77b4", alpha=0.35, lw=1.2, label="Train loss (per seed)" if idx == 0 else None)
            ax.plot(ep, vc, color="#d62728", alpha=0.35, lw=1.2, ls="--", label="Val loss (per seed)" if idx == 0 else None)

        min_len = min(len(c) for c in train_curves)
        ep_m = np.arange(1, min_len + 1)
        mean_t = np.mean([c[:min_len] for c in train_curves], axis=0)
        mean_v = np.mean([c[:min_len] for c in val_curves], axis=0)
        ax.plot(ep_m, mean_t, color="#1f77b4", lw=2.3, label="Train loss (mean)")
        ax.plot(ep_m, mean_v, color="#d62728", lw=2.3, ls="--", label="Val loss (mean)")

        ax2 = ax.twinx()
        mean_f1 = np.mean([c[:min_len] for c in f1_curves], axis=0)
        ax2.plot(ep_m, mean_f1, color="#2ca02c", lw=2.0, ls=":", marker="o", ms=3.5, label="Val macro-F1 (mean)")
        ax2.set_ylabel("Val Macro-F1", color="#2ca02c", fontsize=10)
        ax2.set_ylim(0.0, 1.0)
        ax2.tick_params(axis="y", labelcolor="#2ca02c")

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=10)
        ax.set_ylabel("Cross-Entropy Loss", fontsize=10)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.8, loc="lower left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    os.makedirs(Path(out_path).parent, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(cm_lstm: np.ndarray, cm_tf: np.ndarray, lstm_title: str, tf_title: str, out_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=200)
    for ax, cm, title in [(axes[0], cm_lstm, lstm_title), (axes[1], cm_tf, tf_title)]:
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        annot = np.empty_like(cm, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]:.0%})"
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            xticklabels=SHORT_LABELS,
            yticklabels=SHORT_LABELS,
            cbar=False,
            ax=ax,
            annot_kws={"fontsize": 8.5},
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted label", fontsize=10)
        ax.set_ylabel("True label", fontsize=10)
        ax.tick_params(axis="x", rotation=25)
        ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    os.makedirs(Path(out_path).parent, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_per_language(per_lang_summary: dict, out_path: str) -> None:
    langs = [l for l in LANGS if l in per_lang_summary["lstm"] and l in per_lang_summary["transformer"]]
    x = np.arange(len(langs))
    width = 0.34

    lstm_means = [per_lang_summary["lstm"][l]["mean_f1"] for l in langs]
    lstm_stds = [per_lang_summary["lstm"][l]["std_f1"] for l in langs]
    tf_means = [per_lang_summary["transformer"][l]["mean_f1"] for l in langs]
    tf_stds = [per_lang_summary["transformer"][l]["std_f1"] for l in langs]
    counts = [per_lang_summary["transformer"][l]["count"] for l in langs]

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    b1 = ax.bar(x - width / 2, lstm_means, width, yerr=lstm_stds, capsize=4, label="LSTM (from scratch)", color="#7f9bb8")
    b2 = ax.bar(x + width / 2, tf_means, width, yerr=tf_stds, capsize=4, label="Fine-tuned Transformer", color="#1f6feb")

    for bars, stds in ((b1, lstm_stds), (b2, tf_stds)):
        for bar, std in zip(bars, stds):
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                (bar.get_x() + bar.get_width() / 2, h + std + 0.02),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{l.capitalize()}\n(n={c}{', 4 cls' if l == 'mixed' else ''})" for l, c in zip(langs, counts)],
        fontsize=10,
    )
    ax.set_ylabel("Test Macro-F1 (3-seed mean ± std)", fontsize=10)
    ax.set_ylim(0.0, 1.08)
    ax.set_title("Per-Language Test Macro-F1 on Kaspi Reviews", fontsize=11, fontweight="bold")
    ax.legend(frameon=True, fontsize=9, loc="upper right")
    ax.grid(axis="y", alpha=0.35)
    fig.tight_layout()
    os.makedirs(Path(out_path).parent, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def recompute_from_predictions(
    preds_dir: str,
    test_path: str,
    histories_dir: str,
    lstm_prefix: str,
    tf_prefix: str,
    seeds: list[int],
) -> None:
    test_df = load_split(test_path)
    pred_files = sorted(glob.glob(os.path.join(preds_dir, "*_test_preds.csv")))
    if not pred_files:
        raise FileNotFoundError(f"No prediction CSVs found in {preds_dir}")

    all_results = {}
    print("\n=== Recomputed Test Metrics (Directly from Saved Predictions) ===")
    print(f"{'Run ID':32s} | {'Macro-F1':>8s} | {'Acc':>8s} | {'KZ F1':>7s} | {'RU F1':>7s} | {'MIX F1':>7s}")
    print("-" * 82)

    for pf in pred_files:
        run_id = Path(pf).name.replace("_test_preds.csv", "")
        pdf = pd.read_csv(pf)
        merged = test_df[["id", "label", "language", "review_text"]].merge(
            pdf[["id", "pred_label"] + [f"prob_{l}" for l in LABELS]], on="id", how="inner"
        )
        assert len(merged) == len(test_df), f"ID mismatch in {pf}: {len(merged)} vs {len(test_df)}"

        y_true = merged["label"].map(LABEL2ID).values
        y_pred = merged["pred_label"].map(LABEL2ID).values
        m = compute_metrics(y_true, y_pred, merged["language"].values)
        all_results[run_id] = m

        kz_f1 = m["per_language"]["kazakh"]["macro_f1_present"]
        ru_f1 = m["per_language"]["russian"]["macro_f1_present"]
        mx_f1 = m["per_language"]["mixed"]["macro_f1_present"]
        print(f"{run_id:32s} | {m['macro_f1']:8.4f} | {m['accuracy']:8.4f} | {kz_f1:7.4f} | {ru_f1:7.4f} | {mx_f1:7.4f}")

    summary = {"per_run": all_results, "groups": {}}
    print("\n=== 3-Seed Mean ± Std Summary ===")
    per_lang_summary = {"lstm": {}, "transformer": {}}

    for group_key, prefix in [("lstm", lstm_prefix), ("transformer", tf_prefix)]:
        run_ids = [f"{prefix}_s{s}" for s in seeds if f"{prefix}_s{s}" in all_results]
        if not run_ids:
            continue
        f1s = [all_results[r]["macro_f1"] for r in run_ids]
        accs = [all_results[r]["accuracy"] for r in run_ids]
        mean_f1, std_f1 = float(np.mean(f1s)), float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0
        mean_acc, std_acc = float(np.mean(accs)), float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
        print(
            f"{group_key.upper():12s} ({prefix}, n={len(run_ids)}): "
            f"Macro-F1 = {mean_f1:.4f} ± {std_f1:.4f} | Acc = {mean_acc:.4f} ± {std_acc:.4f}"
        )

        lang_stats = {}
        for lang in LANGS:
            lf1s = [all_results[r]["per_language"][lang]["macro_f1_present"] for r in run_ids]
            laccs = [all_results[r]["per_language"][lang]["accuracy"] for r in run_ids]
            cnt = all_results[run_ids[0]]["per_language"][lang]["count"]
            lang_stats[lang] = {
                "count": cnt,
                "mean_f1": float(np.mean(lf1s)),
                "std_f1": float(np.std(lf1s, ddof=1)) if len(lf1s) > 1 else 0.0,
                "mean_acc": float(np.mean(laccs)),
                "std_acc": float(np.std(laccs, ddof=1)) if len(laccs) > 1 else 0.0,
            }
            print(
                f"    {lang:8s} (n={cnt:2d}): Macro-F1 = {lang_stats[lang]['mean_f1']:.4f} ± {lang_stats[lang]['std_f1']:.4f} "
                f"| Acc = {lang_stats[lang]['mean_acc']:.4f} ± {lang_stats[lang]['std_acc']:.4f}"
            )
        per_lang_summary[group_key] = lang_stats

        # Select representative seed strictly by highest validation macro-F1 from saved histories
        def _val_f1(rid):
            hp = os.path.join(histories_dir, f"{rid}.json")
            if os.path.exists(hp):
                with open(hp, "r", encoding="utf-8") as fh:
                    return float(json.load(fh).get("best_val_macro_f1", 0.0))
            return 0.0

        best_val_r = max(run_ids, key=_val_f1)
        summary["groups"][group_key] = {
            "prefix": prefix,
            "run_ids": run_ids,
            "macro_f1_mean": mean_f1,
            "macro_f1_std": std_f1,
            "accuracy_mean": mean_acc,
            "accuracy_std": std_acc,
            "per_language": lang_stats,
            "best_val_run_id": best_val_r,
        }

    save_json(summary, "results/summary_metrics.json")

    # Figures
    plot_loss_curves(histories_dir, lstm_prefix, tf_prefix, seeds, "results/figures/loss_curves.png")
    if "lstm" in summary["groups"] and "transformer" in summary["groups"]:
        lstm_r = summary["groups"]["lstm"]["best_val_run_id"]
        tf_r = summary["groups"]["transformer"]["best_val_run_id"]
        cm_lstm = np.array(all_results[lstm_r]["confusion_matrix"])
        cm_tf = np.array(all_results[tf_r]["confusion_matrix"])
        plot_confusion_matrices(
            cm_lstm,
            cm_tf,
            f"Best-Val LSTM ({lstm_r.split('_')[-1]}, Test F1={all_results[lstm_r]['macro_f1']:.3f})",
            f"Best-Val Transformer ({tf_r.split('_')[-1]}, Test F1={all_results[tf_r]['macro_f1']:.3f})",
            "results/figures/confusion_matrix.png",
        )
        plot_per_language(per_lang_summary, "results/figures/per_language_f1.png")

        # Export all errors of best-val Transformer run for manual error analysis
        pdf = pd.read_csv(os.path.join(preds_dir, f"{tf_r}_test_preds.csv"))
        merged = test_df.merge(pdf.drop(columns=["language", "true_label"]), on="id", how="inner")
        prob_cols = [f"prob_{l}" for l in LABELS]
        merged["pred_conf"] = merged[prob_cols].max(axis=1)
        errors = merged[merged["label"] != merged["pred_label"]].copy()
        errors = errors.sort_values(["language", "pred_conf"], ascending=[True, False])
        errors.to_csv("results/error_analysis.csv", index=False)
        print(
            f"\nExported {len(errors)} errors from {tf_r} to results/error_analysis.csv "
            f"(by language: {errors['language'].value_counts().to_dict()})"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--preds-dir", default="results/predictions")
    ap.add_argument("--histories-dir", default="results/histories")
    ap.add_argument("--run-test", action="store_true", help="Run saved checkpoints once on data/test.csv")
    ap.add_argument("--runs", nargs="+", default=[], help="List of run_ids to evaluate on data/test.csv")
    ap.add_argument("--recompute", action="store_true", help="Recompute all metrics and plots from saved predictions")
    ap.add_argument("--lstm-prefix", default="lstm_bilstm")
    ap.add_argument("--transformer-prefix", default="xlmr_ft")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    args = ap.parse_args()

    if args.run_test:
        if not args.runs:
            raise SystemExit("Provide --runs <run_id ...> with --run-test")
        run_test_evaluation(args.runs, args.test, args.preds_dir)

    if args.recompute:
        recompute_from_predictions(
            args.preds_dir,
            args.test,
            args.histories_dir,
            args.lstm_prefix,
            args.transformer_prefix,
            args.seeds,
        )


if __name__ == "__main__":
    main()
