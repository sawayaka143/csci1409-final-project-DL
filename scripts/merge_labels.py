"""Merge data/labeled_chunks/{chunk,topup_chunk}_*.jsonl onto data/unlabeled_pool.csv (+ data/topup_pool.csv) -> data/labeled_pool.csv."""
import glob, json
import pandas as pd

LABELS = {"positive", "delivery_problem", "quality_defect", "wrong_or_missing_item", "price_or_service"}
LANGS = {"kazakh", "russian", "mixed"}

import os
pool = pd.read_csv("data/unlabeled_pool.csv").assign(sampling_source="initial_pool")
for f in ("data/topup_pool.csv", "data/topup2_pool.csv"):
    if os.path.exists(f):
        pool = pd.concat([pool, pd.read_csv(f).assign(sampling_source="keyword_topup")], ignore_index=True)
assert pool.id.is_unique, "duplicate ids across initial and top-up pools"
rows = []
for p in sorted(glob.glob("data/labeled_chunks/chunk_*.jsonl") + glob.glob("data/labeled_chunks/topup_chunk_*.jsonl") + glob.glob("data/labeled_chunks/topup2_chunk_*.jsonl")):
    for ln, line in enumerate(open(p, encoding="utf-8"), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                raise SystemExit(f"bad JSON {p}:{ln}")
lab = pd.DataFrame(rows)
assert list(lab.columns) and {"id", "label", "language"} <= set(lab.columns), "missing keys"
assert lab["id"].is_unique, f"duplicate ids: {lab[lab.id.duplicated()].id.tolist()[:5]}"
missing, extra = set(pool.id) - set(lab.id), set(lab.id) - set(pool.id)
assert not missing and not extra, f"missing={len(missing)} extra={len(extra)} e.g. {list(missing)[:3]} {list(extra)[:3]}"
bad_l, bad_g = set(lab.label) - LABELS, set(lab.language) - LANGS
assert not bad_l and not bad_g, f"bad label {bad_l} bad language {bad_g}"

out = pool.merge(lab[["id", "label", "language"]], on="id", how="left", validate="1:1")
assert out[["label", "language"]].notna().all().all()
out["label_source"] = "original"
out.to_csv("data/labeled_pool.csv", index=False)
print(f"saved data/labeled_pool.csv {out.shape}; coverage 100%")
print(pd.crosstab(out.label, out.language, margins=True))
print(pd.crosstab(out.label, [out.sampling_source, out.language]))
print(pd.crosstab(out.label, out.rating))
