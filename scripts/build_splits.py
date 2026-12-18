"""Grouped split with fixed per-class val targets, drawn 100% from initial_pool.

Rules
- Every group_id that appears in keyword_topup is locked into train (cross-pool group leakage guard).
- val groups come only from initial_pool group_ids not present in keyword_topup.
- Whole groups move together; allocation is greedy + deterministic (seed 42) toward per-(class, script) targets.
- data/test.csv is read ONLY for the zero-overlap assertion.
"""
import re

import numpy as np
import pandas as pd

SEED = 42
# (label, bucket) -> val target. bucket "kz" = kazakh + mixed (Kazakh-script), "ru" = russian.
TARGETS = {
    ("delivery_problem", "kz"): 11, ("delivery_problem", "ru"): 24,          # 35
    ("price_or_service", "kz"): 12, ("price_or_service", "ru"): 28,          # 40
    ("wrong_or_missing_item", "kz"): 17, ("wrong_or_missing_item", "ru"): 28,  # 45
    ("quality_defect", "kz"): 45, ("quality_defect", "ru"): 45,              # 90
    ("positive", "kz"): 54, ("positive", "ru"): 36,                          # 90
}
LABELS = {"positive", "delivery_problem", "quality_defect", "wrong_or_missing_item", "price_or_service"}
LANGS = {"kazakh", "russian", "mixed"}
COLS = ["id", "source", "pool", "group_id", "language", "label", "label_source", "review_text"]


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def main():
    rng = np.random.RandomState(SEED)
    d = pd.read_csv("data/labeled_pool.csv").rename(columns={"sampling_source": "pool"})
    d["bucket"] = np.where(d.language == "russian", "ru", "kz")

    topup_groups = set(d[d.pool == "keyword_topup"].group_id)
    eligible = d[(d.pool == "initial_pool") & ~d.group_id.isin(topup_groups)]
    print(f"initial rows {int((d.pool == 'initial_pool').sum())}; eligible for val {len(eligible)} "
          f"({eligible.group_id.nunique()} groups); locked to train by topup-group rule "
          f"{int(((d.pool == 'initial_pool') & d.group_id.isin(topup_groups)).sum())} initial rows")

    # per-group contribution to each (label, bucket) cell
    cells = list(TARGETS)
    gc = (eligible.groupby(["group_id", "label", "bucket"]).size().unstack(["label", "bucket"], fill_value=0)
          .reindex(columns=pd.MultiIndex.from_tuples(cells), fill_value=0))
    groups = list(gc.index)
    mat = gc.values
    tgt = np.array([TARGETS[c] for c in cells])
    avail = mat.sum(0)
    order = np.argsort(avail / tgt)            # scarcest cell first
    group_order = rng.permutation(len(groups))
    cur = np.zeros(len(cells), dtype=int)
    chosen = []
    for ci in order:
        for gi in group_order:
            if cur[ci] >= tgt[ci]:
                break
            if gi in chosen or mat[gi, ci] == 0:
                continue
            if np.all(cur + mat[gi] <= tgt):   # never overshoot any cell
                cur += mat[gi]
                chosen.append(gi)
    val_groups = {groups[i] for i in chosen}

    val = d[(d.pool == "initial_pool") & d.group_id.isin(val_groups)]
    train = d.drop(val.index)

    # ---- hard assertions ----
    tn, vn = set(train.review_text.map(norm)), set(val.review_text.map(norm))
    test_norm = set(pd.read_csv("data/test.csv").review_text.map(norm))
    assert not (tn & vn), "LEAK: train/val text overlap"
    assert not (tn & test_norm), "LEAK: train/test text overlap"
    assert not (vn & test_norm), "LEAK: val/test text overlap"
    assert train.review_text.map(norm).is_unique and val.review_text.map(norm).is_unique, "duplicate text inside a split"
    assert not (set(train.group_id) & set(val.group_id)), "LEAK: group_id in both train and val"
    assert (val.pool == "initial_pool").all(), "keyword_topup row in val"
    assert not (set(val.group_id) & topup_groups), "val group also present in keyword_topup"
    assert set(d.id) == set(train.id) | set(val.id) and not (set(train.id) & set(val.id)), "rows lost or duplicated"
    for n, s in (("train", train), ("val", val)):
        assert "rating" not in s.columns  # dropped below; verified on the saved files
        assert s[COLS].notna().all().all(), f"nulls in {n}"
        assert set(s.label) <= LABELS and set(s.language) <= LANGS, f"bad enum in {n}"

    train, val = train[COLS], val[COLS]
    train.to_csv("data/train.csv", index=False)
    val.to_csv("data/val.csv", index=False)
    for n in ("train", "val"):
        assert "rating" not in pd.read_csv(f"data/{n}.csv").columns
    print("ASSERTIONS PASSED: 0 text overlap (train/val/test), 0 group overlap, 0 topup rows in val, 0 nulls, "
          "no rating column, valid enums\n")

    for n, s in (("TRAIN", train), ("VAL", val)):
        print(f"== {n} ({len(s)} rows, {s.group_id.nunique()} groups) ==")
        print(pd.crosstab(s.label, s.language, margins=True))
        print()
    print("val vs target (kz = kazakh+mixed):")
    vb = val.assign(b=np.where(val.language == "russian", "ru", "kz"))
    for (lab, b), t in TARGETS.items():
        print(f"  {lab:24s} {b}  got {int(((vb.label == lab) & (vb.b == b)).sum()):3d} / target {t}")
    print("train pool mix:", train.pool.value_counts().to_dict())

    # ---- audit sample: all minority classes + stratified quality/positive to 200 ----
    must = val[val.label.isin(["delivery_problem", "price_or_service", "wrong_or_missing_item"])]
    rest_n = 200 - len(must)
    assert rest_n > 0, f"minority rows already exceed 200 ({len(must)})"
    rest = val[val.label.isin(["quality_defect", "positive"])]
    parts = []
    for lab, k in (("quality_defect", rest_n // 2), ("positive", rest_n - rest_n // 2)):
        pool_ = rest[rest.label == lab]
        k = min(k, len(pool_))
        parts.append(pool_.groupby("language", group_keys=False)
                     .apply(lambda g: g.sample(max(1, round(k * len(g) / len(pool_))), random_state=SEED)))
    aud = pd.concat([must] + parts)
    if len(aud) > 200:                       # rounding overshoot: trim from the stratified part only
        extra = aud[~aud.id.isin(must.id)].sample(len(aud) - 200, random_state=SEED).id
        aud = aud[~aud.id.isin(extra)]
    elif len(aud) < 200:                     # top up from remaining quality/positive rows
        left = rest[~rest.id.isin(aud.id)].sample(200 - len(aud), random_state=SEED)
        aud = pd.concat([aud, left])
    aud = aud.sample(frac=1, random_state=SEED)
    assert len(aud) == 200 and aud.id.is_unique
    # blind to the model's labels on purpose, so the human is not anchored
    out = aud[["id", "source", "review_text"]].assign(human_label="", human_language="")
    out.to_csv("data/val_audit_sample.csv", index=False)
    print("\naudit sample: 200 rows ->", aud.label.value_counts().to_dict())


if __name__ == "__main__":
    main()
