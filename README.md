# CSCI1409 Final Project (Option C): LSTM vs. Multilingual Transformer for Kazakh and Russian Product Reviews

## Task and Research Question
Can a fine-tuned pretrained multilingual Transformer classify real Kazakh, Russian, and mixed-language e-commerce product reviews better than a bidirectional LSTM trained from scratch?

Each review is classified from `review_text` alone (no star rating) into one of 5 categories:
`positive`, `delivery_problem`, `quality_defect`, `wrong_or_missing_item`, `price_or_service`.

## Dataset Summary and Sources

| Split | Rows | Sources | Kazakh | Russian | Mixed | Label Source |
|---|---|---|---|---|---|---|
| `data/train.csv` | 3,033 | `issai/kazsandra` (1,591), WB Review Dataset (1,442) | 1,555 | 1,442 | 36 | `original` |
| `data/val.csv` | 300 | `issai/kazsandra` (139), WB Review Dataset (161) | 139 | 161 | 0 | `human_verified` (200) + `original` (100) |
| `data/test.csv` | 139 | Kaspi.kz (12 products, 4 categories) | 59 | 54 | 26 | Hand-labeled by author |

- **Training/Validation Sources:**
  - `issai/kazsandra` (ISSAI, Nazarbayev University, CC BY 4.0): Kazakh and mixed product/service reviews.
  - WB Review Dataset (Kaggle): Russian e-commerce product reviews from Wildberries.
  - `scripts/build_splits.py` enforces zero shared `group_id` values, zero keyword-topup rows in validation, and zero exact/normalized text overlap across `train.csv`, `val.csv`, and `test.csv`.
  - 200 of 300 validation rows (`data/val_audit_sample.csv`) were blind-audited by hand via `scripts/score_audit.py` (29 labels updated, 0 languages changed; pre-audit labels preserved in `data/val_original.csv`).
- **Frozen Test Set (`data/test.csv`):**
  - 139 public reviews collected by hand from 12 Kaspi.kz product pages on 2026-12-17 and pushed to GitHub (`0a61737`) **before training started**. Never modified afterward.
  - Class distribution: `positive` (60), `quality_defect` (34), `delivery_problem` (16), `price_or_service` (15), `wrong_or_missing_item` (14).
  - `rating` is kept only in `raw_data/test_raw.csv` (gitignored) and excluded from `data/test.csv`.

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

## Models and Experimental Setup
- **Baseline (LSTM from scratch):** 2-layer Bidirectional LSTM (`emb_dim=128`, `hidden_dim=128`, `dropout=0.35`) with masked mean+max pooling and linear head. Word vocabulary (6,002 tokens, `min_freq=2`) is built strictly on `data/train.csv` with a Cyrillic+Kazakh-aware tokenizer (`[a-zа-яёәіңғүұқөһ0-9]+`). Trained with AdamW (`lr=1e-3`), ReduceLROnPlateau, gradient clipping (`1.0`), early stopping on val macro-F1, and sqrt-inverse class-weighted CrossEntropyLoss.
- **Main Model (Fine-tuned Multilingual Transformer):** `xlm-roberta-base` (278M params, 250k SentencePiece vocab) selected over `distilbert-base-multilingual-cased` strictly on `data/val.csv` (`0.7452` vs `0.6252` val macro-F1 on seed 42). Fine-tuned for 6 epochs (`max_len=128`, `batch_size=32`, AdamW `lr=3e-5`, 10% linear warmup, weight decay `0.01`, sqrt-inverse class-weighted CrossEntropyLoss), keeping the best checkpoint by val macro-F1.
- **Required Tested Choice (1 seed):** Freezing the pretrained `xlm-roberta-base` encoder (`0.21%` trainable params, classification head trained at `lr=1e-3`) vs. full fine-tuning.
- **Negative / Failed Runs Logged:** Fine-tuning `xlm-roberta-base` with an LSTM-scale learning rate (`lr=5e-4`) caused complete representation collapse (`val_macro_f1=0.1094`, `test_macro_f1=0.0786`, predicting majority class `quality_defect` for 100% of inputs). Full run history is recorded in `results/experiment_log.csv`.

## Main Results (Frozen Kaspi.kz Test Set, n = 139)

| Model / Experiment | Seeds | Val Macro-F1 | Test Macro-F1 | Test Accuracy |
|---|---:|---:|---:|---:|
| **BiLSTM from scratch** (`lstm_bilstm`) | 3 (`42, 123, 456`) | `0.5896 ± 0.0253` | `0.5407 ± 0.0375` | `0.6331 ± 0.0288` |
| **Fine-tuned `xlm-roberta-base`** (`xlmr_ft`) | 3 (`42, 123, 456`) | **`0.7433 ± 0.0109`** | **`0.8013 ± 0.0175`** | **`0.8369 ± 0.0042`** |
| Frozen `xlm-roberta-base` (`xlmr_frozen`, tested choice) | 1 (`42`) | `0.4934` | `0.4845` | `0.6835` |
| Fine-tuned `distilbert-base-multilingual-cased` (`mdistilbert_ft`) | 1 (`42`) | `0.6252` | `0.5586` | `0.6331` |
| BiLSTM unweighted CE (`lstm_unweighted`) | 1 (`42`) | `0.5733` | `0.5771` | `0.6619` |
| `xlm-roberta-base` high LR (`lr=5e-4`, negative result) | 1 (`42`) | `0.1094` | `0.0786` | `0.2446` |

### Per-Language Test Results (3-Seed Mean ± Std)
Note: `mixed` contains 4 of 5 classes in `data/test.csv` (`price_or_service` has 0 mixed rows), so per-language macro-F1 is averaged over classes present in each language group.

| Language Group | Test Count | BiLSTM Macro-F1 | BiLSTM Acc | XLM-R Macro-F1 | XLM-R Acc |
|---|---:|---:|---:|---:|---:|
| Kazakh | 59 | `0.4787 ± 0.0658` | `0.6102 ± 0.0339` | **`0.8258 ± 0.0053`** | **`0.8362 ± 0.0098`** |
| Russian | 54 | `0.5635 ± 0.0189` | `0.6420 ± 0.0283` | **`0.8352 ± 0.0393`** | **`0.8889 ± 0.0185`** |
| Mixed (4 present classes) | 26 | `0.4730 ± 0.0859` | `0.6667 ± 0.0222` | **`0.6039 ± 0.0627`** | **`0.7308 ± 0.0000`** |

### Training Curves, Confusion Matrices, and Per-Language Breakdown
![Loss Curves](results/figures/loss_curves.png)
![Confusion Matrices](results/figures/confusion_matrix.png)
![Per-Language F1](results/figures/per_language_f1.png)

## Error Analysis Summary (`xlmr_ft_s123`, 22 total errors: 10 Kazakh, 7 Mixed, 5 Russian)
All 22 misclassifications are saved in `results/error_analysis.csv` and group into four clear causes:
1. **Multi-complaint priority overrides (6 errors — 2 KZ, 3 MIX, 1 RU):** When two issues co-occur (e.g., KZ #106 broken plate + seller dodging calls; MIX #24 wrong item + bad quality; MIX #49 wrong jacket + late delivery; RU #79 wrong formula + bad texture), the model predicts the lower-priority or majority-class issue (`quality_defect`) instead of applying the top priority rule.
2. **Mixed-polarity 5-star reviews with minor caveats (6 errors — 2 KZ, 4 MIX):** Without access to the star rating, text-only classification trips on sizing/thinness caveats inside positive reviews (e.g., MIX #44 *"Сапасы бәрі жақсы, но размер большемерка сияқты"*, MIX #52 *"Красовка өзі жақсы бірақ маломерка"*, KZ #25, KZ #94) and the converse (MIX #72 positive framing around a core product issue).
3. **Domain shift, Kazakh colloquial cues, and short price complaints (6 errors — 4 KZ, 2 RU):** Short Kaspi reviews using colloquial Kazakh praise (`күшті`, e.g., KZ #15, KZ #103, KZ #4) or neutral fit phrases (`Размері дәл келді`, KZ #34) get pulled toward complaint classes learned from `kazsandra` service reviews; short Russian price complaints (RU #139 *"Беспонтовый дорогой шампунь."*, RU #89) drift toward `quality_defect`.
4. **Transit breakage without explicit delivery keywords & implicit item cues (4 errors — 2 KZ, 2 RU):** Reviews reporting broken arrival without mentioning courier/delivery (KZ #128 *"сынып келді"*, RU #117 *"Разбитая посуда"*) are tagged as `quality_defect`; KZ #9 (*"13 про мах салып жіберген"*) lacks product-title context, and RU #97 (*"Внутри пусто"*) sits on the missing-content vs. defect boundary.

## Privacy and Limitations
- Reviewer names and dates were not collected. Seller, store, and blogger names in review text are replaced with `[SELLER]` or `[NAME]`.
- Most `delivery_problem` and many `price_or_service` test rows come from two products (a dinnerware set and glass jars), so models may partially associate product nouns with those classes.
- `data/val.csv` has 0 `mixed` rows and `data/train.csv` has only 36 `mixed` rows (1.2%), which explains why mixed-language macro-F1 (`0.604`) lags behind Kazakh (`0.826`) and Russian (`0.835`).

## Environment, Weights, and Reproducibility
- **Python:** 3.9 (`requirements.txt` pinned: `torch==2.8.0`, `transformers==4.57.6`, `scikit-learn==1.6.1`, `sentencepiece==0.2.2`)
- **Hardware:** Apple M5 Pro (24 GB unified memory) — PyTorch MPS (`mps`) for Transformer runs (~6 min/seed) and Apple Silicon CPU (`arm`) for LSTM runs (~1.4 min/seed). Code automatically selects `cuda -> mps -> cpu`.
- **Seeds:** `42, 123, 456`
- **Trained Weights (Public Release):** [v1.0-weights (`best_weights.tar.gz`)](https://github.com/sawayaka143/csci1409-final-project-DL/releases/tag/v1.0-weights) — contains best-val Transformer (`checkpoints/xlmr_ft_s123/`) and best-val BiLSTM (`checkpoints/lstm_bilstm_s123.pt`).
- **One-Cell Inference Demo:** Open and run [inference_demo.ipynb](inference_demo.ipynb).

### Exact Commands to Rerun

```bash
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Train BiLSTM baseline from scratch (3 seeds)
python src/train_lstm.py --seeds 42 123 456 --run-prefix lstm_bilstm --class-weights sqrt_inv

# 3. Fine-tune xlm-roberta-base (3 seeds)
python src/train_transformer.py --model-name xlm-roberta-base --seeds 42 123 456 \
  --run-prefix xlmr_ft --lr 3e-5 --epochs 6 --batch-size 32 --max-len 128 --class-weights sqrt_inv

# 4. Tested choice: frozen XLM-R backbone (1 seed)
python src/train_transformer.py --model-name xlm-roberta-base --seeds 42 \
  --run-prefix xlmr_frozen --freeze-backbone --lr 1e-3 --epochs 6 --batch-size 32 --max-len 128

# 5. Negative / diagnostic runs (1 seed each)
python src/train_transformer.py --model-name xlm-roberta-base --seeds 42 \
  --run-prefix xlmr_high_lr --lr 5e-4 --epochs 4 --batch-size 32 --max-len 128
python src/train_transformer.py --model-name distilbert-base-multilingual-cased --seeds 42 \
  --run-prefix mdistilbert_ft --lr 3e-5 --epochs 6 --batch-size 32 --max-len 128
python src/train_lstm.py --seeds 42 --run-prefix lstm_unweighted --class-weights none

# 6. Run single final test evaluation (saves results/predictions/*_test_preds.csv)
python src/evaluate.py --run-test --runs lstm_bilstm_s42 lstm_bilstm_s123 lstm_bilstm_s456 \
  lstm_unweighted_s42 xlmr_ft_s42 xlmr_ft_s123 xlmr_ft_s456 xlmr_frozen_s42 \
  mdistilbert_ft_s42 xlmr_high_lr_s42

# 7. Recompute ALL reported test metrics & figures purely from saved predictions (no model loading)
python src/evaluate.py --recompute --lstm-prefix lstm_bilstm --transformer-prefix xlmr_ft --seeds 42 123 456

# 8. Trace a single review from raw text -> tokens -> logits -> probabilities -> prediction
python src/predict.py --checkpoint checkpoints/xlmr_ft_s123 --trace \
  --text "Куртка жақсы, но басқа размер салып жіберген, маломерка екен."
```
