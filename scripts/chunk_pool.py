"""Split data/unlabeled_pool.csv into 50-row text-only JSONL chunks (NO rating) + a 20-row sanity file."""
import json, os, re
import pandas as pd

SEED, SIZE = 42, 50
KZ = re.compile(r"[әғқңөұүһі]", re.I)

pool = pd.read_csv("data/unlabeled_pool.csv")
os.makedirs("data/chunks", exist_ok=True)
os.makedirs("data/labeled_chunks", exist_ok=True)


def dump(df, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in df.itertuples():
            f.write(json.dumps({"id": r.id, "review_text": r.review_text}, ensure_ascii=False) + "\n")


for i in range(0, len(pool), SIZE):
    dump(pool.iloc[i:i + SIZE], f"data/chunks/chunk_{i // SIZE + 1:02d}.jsonl")

# sanity: 10 Kazakh (>=2 Kazakh-specific letters) + 10 Russian (WB), 9 rated 1-3 + 1 five-star each
short = pool[pool.review_text.str.len() <= 300]
kz = short[(short.source == "kazsandra") & (short.review_text.map(lambda s: len(KZ.findall(s))) >= 2)]
ru = short[short.source == "wb"]
pick = []
for d in (kz, ru):
    pick += [d[d.rating <= 3].sample(9, random_state=SEED), d[d.rating == 5].sample(1, random_state=SEED)]
dump(pd.concat(pick).sample(frac=1, random_state=SEED), "data/chunks/sanity_check.jsonl")
print(len(pool) // SIZE, "chunks; sanity rows:", sum(map(len, pick)))
