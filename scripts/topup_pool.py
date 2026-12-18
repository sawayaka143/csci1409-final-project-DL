"""Keyword-recall top-up for minority classes (delivery_problem, price_or_service). Seed 42.

Writes data/topup_pool.csv (same columns as unlabeled_pool.csv). Keywords only decide WHICH rows get
labeled; labels still come from text-only labeling. These rows are train-only (sampling_source=keyword_topup).
Test file is read only for the zero-overlap assertion.
"""
import json, os, re, sys
import pandas as pd
sys.path.insert(0, "scripts")
from prepare_pool import load_kaz, load_wb, clean, norm, TEST, SEED

ROUND = 2 if "--round2" in sys.argv else 1
N_KZ, N_RU = 600, 400
N_RU2 = 330  # round 2: delivery-focused WB sample
RU_DELIVERY_STRONG = r"опозда|долго\s+(?:ждал|ехал|шл)|(?:неделю|две недели|месяц)\s+(?:ждал|ехал|шл|не\s+привез)|не\s+привез|задерж|разбит|разбил|раздавлен|пролил|протек|вмят|помят|разлил|пришл[ао]\s+(?:разбит|сломан|помят|вскрыт|без\s+упаков)|треснул[аио]?\s+при"
KZ_LETTERS = re.compile(r"[әғқңөұүһі]", re.I)

KZ_DELIVERY = r"кеш(?:ік|ке|ти|ті|ігіп|ікті|келді)|жеткізу|жеткізіл|жеткізб|курьер|апта(?:дан|да|ға)?\s*(?:кейін|бойы|күт)|күт(?:іп|ті|тім)|сын(?:ып|ған|бай)|жарыл|бұзылып\s*кел|төгіл|ақ(?:ып|қан)\s*кел|мылжың|тапсырыс\s*кеш|пошта|тасымал|орау|қорап"
KZ_SERVICE = r"қайтар|қайтып|ақша(?:м|мды|сын)?\s*(?:қайт|берм)|жауап\s*(?:бер|жоқ|қайт)|жауап\s*берм|сатушы|дүкен|менеджер|хабарлас|шағым|бас\s*тарт|алмады|қымбат|бағасы|баға|тиімсіз|ақшаға\s*тұрм|ақшасына\s*тұрм|айырбас|айырбаста|чек"
RU_DELIVERY = r"доставк|курьер|опозда|долго\s+(?:ждал|ехал|шл)|(?:неделю|две недели|месяц)\s+(?:ждал|ехал|шл|не\s+привез)|не\s+привез|задерж|разбит|разбил|раздавлен|пролил|протек|вмят|помят|сломан[ао]?\s+при|пришл[ао]\s+(?:разбит|сломан|помят|вскрыт|без\s+упаков)|разлил|треснул[аио]?\s+при|упаковк"
RU_SERVICE = r"возврат|вернуть|вернул|верните|не\s+отвеча|не\s+отвечает|игнор|отказал|отказываются|продавец\s+не|деньги\s+не|деньги\s+(?:вернули|вернуть)|дорого|переплат|цена|не\s+стоит\s+своих|не\s+стоит\s+этих|обман|жалоб|поддержк|пункт\s+выдачи|ПВЗ"

def bucket(text, lang):
    f = (RU_DELIVERY, RU_SERVICE) if lang == "ru" else (KZ_DELIVERY, KZ_SERVICE)
    d = bool(re.search(f[0], text, re.I)); s = bool(re.search(f[1], text, re.I))
    return d, s

def main():
    pool = pd.read_csv("data/unlabeled_pool.csv")
    if os.path.exists("data/topup_pool.csv") and ROUND == 2:
        pool = pd.concat([pool, pd.read_csv("data/topup_pool.csv")], ignore_index=True)
    used_ids = set(pool.id); used_norm = set(pool.review_text.map(norm))
    test_norm = set(pd.read_csv(TEST).review_text.map(norm))

    kaz, wb = clean(load_kaz()), clean(load_wb())
    wb = wb[~wb._n.isin(set(kaz._n))]
    out = []
    for name, d, lang in (("kazakh", kaz, "kz"), ("wb", wb, "ru")):
        d = d[~d.id.isin(used_ids) & ~d._n.isin(used_norm) & ~d._n.isin(test_norm)]
        # complaint-bearing reviews only; Kazakh also takes 4-star (scarce). Rating is used for candidate selection only.
        d = d[d.rating <= (4 if lang == "kz" else 3)]
        # require Kazakh-specific letters for KazSAnDRA rows to favour Kazakh text; Russian-in-Kaz rows stay possible but are rare
        flags = d.review_text.map(lambda t: bucket(t, lang))
        d = d.assign(hit_d=[f[0] for f in flags], hit_s=[f[1] for f in flags])
        d = d[d.hit_d | d.hit_s]
        print(name, "candidates:", len(d), "delivery-kw:", int(d.hit_d.sum()), "service-kw:", int(d.hit_s.sum()))
        out.append(d)
    kz, ru = out
    if ROUND == 2:
        kz_pick = kz[kz.hit_d]  # every remaining Kazakh delivery-keyword hit
        ru2 = ru[ru.review_text.str.contains(RU_DELIVERY_STRONG, case=False, regex=True)]
        print("round2 strong-delivery WB candidates:", len(ru2))
        pick = pd.concat([kz_pick, ru2.sample(min(N_RU2, len(ru2)), random_state=SEED)])
        pick = pick.sample(frac=1, random_state=SEED).reset_index(drop=True)
        return save(pick, used_ids, used_norm, test_norm, "data/topup2_pool.csv", "topup2_chunk")
    # Kazakh: all <=3-star hits, then fill with 4-star hits up to N_KZ
    kz_low = kz[kz.rating <= 3]
    kz_hi = kz[kz.rating == 4].sample(frac=1, random_state=SEED)
    kz_pick = pd.concat([kz_low, kz_hi.head(max(0, N_KZ - len(kz_low)))])
    # Russian: half delivery-keyword, half service-keyword hits
    ru_d = ru[ru.hit_d].sample(N_RU // 2, random_state=SEED)
    ru_s = ru[ru.hit_s & ~ru.id.isin(ru_d.id)].sample(N_RU // 2, random_state=SEED)
    pick = pd.concat([kz_pick, ru_d, ru_s])
    pick = pick.sample(frac=1, random_state=SEED).reset_index(drop=True)

    return save(pick, used_ids, used_norm, test_norm, "data/topup_pool.csv", "topup_chunk")

def save(pick, used_ids, used_norm, test_norm, out_csv, prefix):
    assert pick._n.is_unique and pick.id.is_unique
    assert not (set(pick.id) & used_ids) and not (set(pick._n) & used_norm), "overlaps initial pool"
    assert not (set(pick._n) & test_norm), "LEAK: overlap with data/test.csv"
    pick[["id", "source", "group_id", "rating", "review_text"]].to_csv(out_csv, index=False)
    print("saved", out_csv, pick.shape, pick.source.value_counts().to_dict())

    os.makedirs("data/chunks", exist_ok=True); os.makedirs("data/labeled_chunks", exist_ok=True)
    for i in range(0, len(pick), 50):
        with open(f"data/chunks/{prefix}_{i // 50 + 1:02d}.jsonl", "w", encoding="utf-8") as f:
            for r in pick.iloc[i:i + 50].itertuples():  # text only, no rating
                f.write(json.dumps({"id": r.id, "review_text": r.review_text}, ensure_ascii=False) + "\n")
    print("topup chunks:", -(-len(pick) // 50))

if __name__ == "__main__":
    main()
