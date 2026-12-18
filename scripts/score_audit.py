"""Score the original labels against the human audit and fold verified labels back into val.csv.

Usage: python scripts/score_audit.py [--audit data/val_audit_sample.csv] [--val data/val.csv]

- The original labels are frozen once in data/val_original.csv, so re-running is idempotent.
- Only audited rows with a non-empty human_label/human_language are counted. For audited rows, val.csv gets the
  human values and label_source = "human_verified" (language is only overwritten when human_language is filled).
"""
import argparse, os
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

LABELS = ["positive", "delivery_problem", "quality_defect", "wrong_or_missing_item", "price_or_service"]
LANGS = ["kazakh", "russian", "mixed"]


def agreement_table(y_h, y_m, classes):
    rows = []
    for c in classes:
        n = int((y_h == c).sum())
        rows.append((c, n, int(((y_h == c) & (y_m == c)).sum()), int((y_m == c).sum())))
    return pd.DataFrame(rows, columns=["class(human)", "n_human", "agree", "n_original"]).assign(
        agreement=lambda t: (t.agree / t.n_human.where(t.n_human > 0)).round(3))


def score(name, y_h, y_m, classes):
    print(f"\n=== {name} (n={len(y_h)}) ===")
    print(f"accuracy        {accuracy_score(y_h, y_m):.3f}")
    present = [c for c in classes if c in set(y_h) | set(y_m)]  # absent classes would only drag macro-F1 to 0
    print(f"macro-F1        {f1_score(y_h, y_m, labels=present, average='macro', zero_division=0):.3f}")
    print(f"Cohen's kappa   {cohen_kappa_score(y_h, y_m, labels=classes):.3f}")
    print("per-class agreement (recall of original vs human):")
    print(agreement_table(y_h, y_m, classes).to_string(index=False))
    print("confusion (rows=human, cols=original):")
    print(pd.crosstab(pd.Categorical(y_h, classes), pd.Categorical(y_m, classes), dropna=False).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", default="data/val_audit_sample.csv")
    ap.add_argument("--val", default="data/val.csv")
    ap.add_argument("--original", default="data/val_original.csv")
    a = ap.parse_args()

    if not os.path.exists(a.original):  # freeze the pre-audit labels exactly once
        pd.read_csv(a.val).to_csv(a.original, index=False)
    original_df = pd.read_csv(a.original)

    aud = pd.read_csv(a.audit, dtype=str, keep_default_na=False)
    for c in ("human_label", "human_language"):
        aud[c] = aud[c].str.strip().str.lower()
    bad_l = set(aud.human_label[aud.human_label != ""]) - set(LABELS)
    bad_g = set(aud.human_language[aud.human_language != ""]) - set(LANGS)
    assert not bad_l and not bad_g, f"invalid human values: labels {bad_l}, languages {bad_g}"
    assert aud.id.is_unique and set(aud.id) <= set(original_df.id), "audit ids not found in val"

    done = aud[aud.human_label != ""]
    print(f"audit rows: {len(aud)}; labelled by human: {len(done)}; unlabelled: {len(aud) - len(done)}")
    if done.empty:
        raise SystemExit("nothing filled in yet -- fill human_label / human_language first")

    m = done.merge(original_df[["id", "label", "language"]], on="id", how="left")
    score("LABEL", m.human_label, m.label, LABELS)
    ml = m[m.human_language != ""]
    if len(ml):
        score("LANGUAGE", ml.human_language, ml.language, LANGS)
    else:
        print("\n(no human_language filled in; language metrics skipped)")

    val = original_df.copy()
    idx = val.id.isin(done.id)
    hl = done.set_index("id").human_label
    val.loc[idx, "label"] = val.loc[idx, "id"].map(hl)
    hg = done[done.human_language != ""].set_index("id").human_language
    gi = val.id.isin(hg.index)
    val.loc[gi, "language"] = val.loc[gi, "id"].map(hg)
    val.loc[idx, "label_source"] = "human_verified"
    val.to_csv(a.val, index=False)
    flipped = int((val.label != original_df.label).sum())
    print(f"\nupdated {a.val}: {int(idx.sum())} rows human_verified; {flipped} labels changed, "
          f"{int((val.language != original_df.language).sum())} languages changed")
    print(val.label_source.value_counts().to_dict())


if __name__ == "__main__":
    main()
