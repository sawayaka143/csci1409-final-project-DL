"""Build data/unlabeled_pool.csv (~2000 rows) from KazSAnDRA (market) + WB reviews. Seed 42.

data/test.csv is read ONLY for the zero-overlap leakage assertion.
"""
import re
import pandas as pd

SEED = 42
N_PER_SOURCE = 1000
N_5STAR = 250          # 25% of each source
N_NEG = 750            # 75% from ratings 1-3
MIN_LEN, MAX_LEN = 10, 1000

KAZ = "raw_data/kazsandra/full/full.csv"
WB = "raw_data/wb_review_dataset/filtered.csv"
TEST = "data/test.csv"
OUT = "data/unlabeled_pool.csv"

URL = re.compile(r"(https?://\S+|www\.\S+|\b[\w.-]+\.(?:com|ru|kz|org|net|io|me)\b/?\S*)", re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"(?<!\d)(?:\+?\d[\s\-().]*){10,13}(?!\d)")
ORDER = re.compile(r"(?i)(?:заказ|тапсырыс|order|№|#)\s*(?:№|#|номер|нөмір\w*)?\s*[:\-]?\s*\d{5,}")
LONGNUM = re.compile(r"(?<!\d)\d{8,}(?!\d)")


def redact(s: str) -> str:
    s = EMAIL.sub("[EMAIL]", s)
    s = URL.sub("[URL]", s)
    s = ORDER.sub("[ORDER_ID]", s)
    s = PHONE.sub("[PHONE]", s)
    s = LONGNUM.sub("[ORDER_ID]", s)
    return re.sub(r"\s+", " ", s).strip()


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def load_kaz() -> pd.DataFrame:
    d = pd.read_csv(KAZ)
    d = d[d["domain"].str.lower() == "market"].copy()
    d["source"] = "kazsandra"
    d["rating"] = d["label"].astype(int)
    d["review_text"] = d["text"].fillna("").astype(str)
    d["id"] = "kaz_" + d["custom_id"].astype(str)
    d["group_id"] = d["id"]  # KazSAnDRA has no product/user IDs -> unique row id
    return d[["id", "source", "group_id", "rating", "review_text"]]


def load_wb() -> pd.DataFrame:
    d = pd.read_csv(WB, encoding="utf-8-sig")

    def join(r):
        parts = [str(r[c]).strip() for c in ("text", "pros", "cons") if pd.notna(r[c]) and str(r[c]).strip()]
        return " ".join(parts)

    d["review_text"] = d.apply(join, axis=1)
    d["source"] = "wb"
    d["rating"] = d["rating"].astype(int)
    d["id"] = "wb_" + d["review_id"].astype(str)
    d["group_id"] = "wbp_" + d["product_id"].astype(str)
    return d[["id", "source", "group_id", "rating", "review_text"]]


def clean(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["review_text"] = d["review_text"].map(redact)
    d = d[d["review_text"].str.len().between(MIN_LEN, MAX_LEN)]
    d["_n"] = d["review_text"].map(norm)
    return d.drop_duplicates("_n")  # within-source dedup


def sample(d: pd.DataFrame) -> pd.DataFrame:
    five = d[d.rating == 5].sample(N_5STAR, random_state=SEED)
    neg = d[d.rating.isin([1, 2, 3])].sample(N_NEG, random_state=SEED)
    return pd.concat([five, neg])


def main():
    test = pd.read_csv(TEST)
    test_norm = set(test["review_text"].map(norm))

    kaz, wb = clean(load_kaz()), clean(load_wb())
    # cross-source dedup (keep first = kazsandra), then drop any test overlap
    wb = wb[~wb["_n"].isin(set(kaz["_n"]))]
    kaz = kaz[~kaz["_n"].isin(test_norm)]
    wb = wb[~wb["_n"].isin(test_norm)]

    pool = pd.concat([sample(kaz), sample(wb)]).sample(frac=1, random_state=SEED).reset_index(drop=True)

    assert pool["_n"].is_unique, "duplicates in pool"
    assert pool["id"].is_unique
    assert not (set(pool["_n"]) & test_norm), "LEAK: overlap with data/test.csv"
    assert pool["review_text"].notna().all() and (pool["review_text"].str.len() > 0).all()

    pool.drop(columns="_n").to_csv(OUT, index=False)
    print(f"saved {OUT}: {pool.shape}")
    print(pool.groupby("source").rating.value_counts().unstack().fillna(0).astype(int))
    print("5-star share:", round((pool.rating == 5).mean(), 3), "| 1-3 share:", round(pool.rating.isin([1, 2, 3]).mean(), 3))
    print("redactions:", {t: int(pool.review_text.str.contains(t, regex=False).sum()) for t in ("[PHONE]", "[EMAIL]", "[URL]", "[ORDER_ID]")})
    print("WB distinct groups:", pool[pool.source == "wb"].group_id.nunique(), "| test overlap: 0 (asserted)")


if __name__ == "__main__":
    main()
