# CSCI1409 Final Project (Option C): LSTM vs. Multilingual Transformer for Kazakh and Russian Product Reviews

## Task and Research Question
Can a fine-tuned pretrained multilingual Transformer classify real Kazakh, Russian, and mixed-language product reviews better than an LSTM trained from scratch?

Each review is classified from `review_text` alone into one of 5 categories:
`positive`, `delivery_problem`, `quality_defect`, `wrong_or_missing_item`, `price_or_service`.

## Dataset Summary and Sources

| Split | Rows | Sources | Kazakh | Russian | Mixed | Label Source |
|---|---|---|---|---|---|---|
| `data/train.csv` | 3,033 | `issai/kazsandra` (1,591), WB Review Dataset (1,442) | 1,555 | 1,442 | 36 | `original` |
| `data/val.csv` | 300 | `issai/kazsandra` (139), WB Review Dataset (161) | 139 | 161 | 0 | `original` (+ human audit) |
| `data/test.csv` | 139 | Kaspi.kz (12 products, 4 categories) | 59 | 54 | 26 | Hand-labeled by author |

- **Training/Validation Sources:**
  - `issai/kazsandra` (ISSAI, Nazarbayev University, CC BY 4.0): Kazakh and mixed product/service reviews.
  - WB Review Dataset (Kaggle): Russian e-commerce product reviews from Wildberries.
  - Train and validation splits have zero shared `group_id` values and zero exact text overlap with each other or with `data/test.csv`.
- **Test Set (`data/test.csv`):**
  - 139 public reviews collected by hand from 12 Kaspi.kz product pages on 2026-12-17 and pushed to GitHub before training.
  - `rating` is kept only in `raw_data/test_raw.csv` (gitignored) and excluded from `data/test.csv` because 5-star ratings determine `positive` directly.

## Labeling Rules

### Categories
- `positive`: satisfied buyer, including 5-star reviews with a minor remark.
- `delivery_problem`: late delivery, or goods that arrived broken, shattered, or spilled.
- `quality_defect`: defective, fake, or poor material, stopped working, scratches/chips without breakage, or not as described (e.g. a thin "winter" jacket).
- `wrong_or_missing_item`: wrong model or color, missing items/parts, or wrong sizing (including "маломерка").
- `price_or_service`: seller does not respond or refuses help, refund/return trouble, or overpriced.

### Multi-Complaint Priority (First Match Wins)
1. Seller non-response/refusal, or refund/return trouble -> `price_or_service` (blaming a seller without non-response/refusal does not trigger this).
2. Wrong or missing item, or wrong sizing -> `wrong_or_missing_item`.
3. Late delivery, broken on arrival, or spilled -> `delivery_problem`.
4. Product quality defect -> `quality_defect`.
5. Price only, with none of the above -> `price_or_service`.

### Language Rules
- `mixed`: Kazakh text with a Russian phrase of 2+ words (e.g. "Качество супер") or a Russian function word/verb (и, но, не, еще, как, лучше, стоит).
- Single borrowed nouns/adjectives (чехол, размер, качество, доставка) or fillers (нормально, супер, крч, вапше) alone remain `kazakh`.
- Kazakh typed without special letters (ә, қ, ү, etc.) remains `kazakh`.

### Labeled Examples (Test Set)
| id | review_text | label | why |
|---|---|---|---|
| 4 | Чехол күшті болып келді. | `positive` | Satisfied buyer. |
| 117 | Не рекомендую. Разбитая посуда, очень расстраивает. | `delivery_problem` | Arrived broken. |
| 40 | Сели после первой стирки. | `quality_defect` | Shrank after washing. |
| 6 | Здравствуйте, мы заказывали чехол на айфон 13, но нам пришёл другой чехол. | `wrong_or_missing_item` | Wrong model sent. |
| 89 | Цена выросла в 2 раза, и эффект точно такой же как другие шампуни. | `price_or_service` | Price complaint only. |
| 106 | Үлкен тарелкасының шеті сынған, сатушы ауыстырып берем деп уәде берген, бірақ телефонын көтермей қашып жүр. | `price_or_service` | Broken plate + seller non-response; Rule 1 overrides Rule 3. |
| 24 | басқасын беріп жібергенн, и то качествасы нашар. | `wrong_or_missing_item` | Wrong item + poor quality; Rule 2 overrides Rule 4. |

## Privacy and Limitations
- Reviewer names and dates were not collected. Seller, store, and blogger names in review text are replaced with `[SELLER]` or `[NAME]`.
- Most `delivery_problem` and many `price_or_service` test rows come from two products (a dinnerware set and glass jars), so models may associate product nouns with those classes.
- `val.csv` has 0 `mixed` reviews; mixed-language generalization is measured on `data/test.csv`.

## Environment and Reproducibility
- Python: 3.9 (`requirements.txt` pinned)
- Hardware: TODO (e.g. Google Colab T4 GPU / Apple Silicon CPU)
- Seeds: `42, 123, 456` (TODO: update with your exact seeds)
- Trained weights: TODO (add public Google Drive / Hugging Face link)

### Commands to Rerun
```bash
# Install dependencies
pip install -r requirements.txt

# Train LSTM baseline (3 seeds)
# TODO: python src/train_lstm.py --seeds 42 123 456

# Fine-tune multilingual Transformer (3 seeds)
# TODO: python src/train_transformer.py --seeds 42 123 456

# Evaluate and recompute metrics from saved test-set predictions
# TODO: python src/evaluate.py --predictions results/predictions/
```