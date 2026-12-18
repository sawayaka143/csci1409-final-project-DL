# Labeling rules (text-only; synthetic examples, none taken from test data)

LABEL (exactly one):
- positive: satisfied buyer, including 5-star-style reviews with a minor remark.
- delivery_problem: late delivery, or goods that arrived broken, shattered, or spilled.
- quality_defect: defective, fake, poor material, stopped working, scratches/chips without breakage, or not as described (e.g. a thin "winter" jacket).
- wrong_or_missing_item: wrong model, wrong color, missing items/parts, or wrong sizing (including "маломерка").
- price_or_service: seller does not respond or refuses help, refund/return trouble, or overpriced.

PRIORITY when a review has several complaints (pick the FIRST that applies):
1. Seller non-response/refusal, or refund/return trouble -> price_or_service (merely blaming a seller without non-response/refusal does NOT trigger this)
2. Wrong or missing item, or wrong sizing -> wrong_or_missing_item
3. Late delivery, broken on arrival, or spilled -> delivery_problem
4. Product quality defect -> quality_defect
5. Price only, none of the above -> price_or_service

LANGUAGE (exactly one of kazakh, russian, mixed):
- mixed: Kazakh text containing (a) a Russian phrase of 2+ words, or (b) a Russian function word/verb (e.g. и, но, не, еще, как, лучше, стоит).
- Borrowed single nouns/adjectives (чехол, размер, качество, доставка) or fillers (нормально, супер, крч, вапше, прям) alone do NOT make Kazakh text mixed.
- Kazakh typed without special letters (ә, қ, ү, ...) is still kazakh.
- Fully Russian text -> russian.

Synthetic examples (invented, for calibration):
1. "Рахмет, тауар өте жақсы, өлшемі дәл келді" -> positive, kazakh
2. "Курьер три недели не привозил, заказ пришёл с опозданием" -> delivery_problem, russian
3. "Чайник сломался через неделю, крышка треснула сама" -> quality_defect, russian
4. "Прислали синий вместо чёрного, и одного комплекта не хватает" -> wrong_or_missing_item, russian
5. "Сатушы жауап бермейді, ақшамды қайтармады" -> price_or_service, kazakh
6. "Куртка жақсы, но размер маломерка, бір өлшем үлкен алу керек" -> wrong_or_missing_item, mixed
7. "Тапсырыс бір айдан кейін келді, қорабы жыртылған" -> delivery_problem, kazakh
8. "Ақшаны қайтарып бер деп жаздым, сатушы үндемейді" -> price_or_service, kazakh
