---
license: mit
library_name: sklearn
pipeline_tag: tabular-classification
tags:
  - churn
  - logistic-regression
  - tabular
  - scikit-learn
  - pipeline
metrics:
  - accuracy: 0.5896
  - f1: 0.35
  - recall: 0.64
---

# NeoStream Churn Classifier (v2)

Logistic regression pipeline for churn prediction of subscribers of a fictional streaming service (NeoStream) — academic Machine Learning course project (Instituto Infnet, DR3).

## About the model

Single Scikit-learn pipeline that takes raw data and returns churn probability: `ColumnTransformer` (StandardScaler on numeric features + OneHotEncoder with `handle_unknown="ignore"` on categorical) + `LogisticRegression` with `class_weight="balanced"`.

**Why v2?** The original version (v1) optimized accuracy — with ~17.5% churn, the model learned to predict "no churn" almost always (**1% recall** on the minority class, useless for retention decisions). v2 switches the optimization objective to F1 and balances class costs:

| Version | Optimization | Accuracy (test) | Precision (churn) | **Recall (churn)** | F1 (churn) |
|---|---|---|---|---|---|
| v1 | accuracy | 0.825 | 0.56 | **0.01** | 0.02 |
| **v2** | **F1 + class_weight balanced** | 0.590 | 0.24 | **0.64** | **0.35** |

*Stratified 80/20 split (random_state=42), 9,600 train / 2,400 test, GridSearchCV 5-fold for C ∈ {0.01, 0.1, 1, 10, 100}.*

## How to use

```python
import joblib
import pandas as pd

model = joblib.load("pipeline_final_churn_v2.joblib")

# raw data, exactly as in the training dataset
new_subscriber = pd.DataFrame([{
    "tempo_assinatura_meses": 8,
    "uso_medio_semanal_horas": 3.5,
    "numero_reclamacoes": 4,
    "plano": "Premium",
    "metodo_pagamento": "Pix",
    "dispositivo_principal": "Celular",
}])

churn_prob = model.predict_proba(new_subscriber)[:, 1]
classe = model.predict(new_subscriber)
print(f"Churn probability: {churn_prob[0]:.2%} | Class: {classe[0]}")
```

## Training data

- **Source:** synthetic dataset `assinantes_neostream.csv` (academic exercise; no real personal data)
- **Size:** 12,000 subscribers | **Churn:** ~17.5%
- **Features:** `tempo_assinatura_meses`, `uso_medio_semanal_horas`, `numero_reclamacoes` (numeric); `plano`, `metodo_pagamento`, `dispositivo_principal` (categorical)

## Design decisions

1. **Single pipeline:** preprocessing serialized together with the model — production calls `predict` on raw data, eliminating data-leakage risk and drift between environments.
2. **`handle_unknown="ignore"`:** unseen categories in production do not break inference.
3. **Stratified split:** guarantees the same churn proportion in train and test.
4. **`class_weight="balanced"` + `scoring="f1"`:** imbalance handled in the model's cost, not in the dataset.

## Limitations

- Synthetic data — metrics do not transfer to real datasets.
- Churn-class precision (0.24) is still low: for real use, calibrate the decision threshold via `precision_recall_curve` and prioritize recall or precision according to retention cost.
- Metrics from a single seed; confidence intervals would require nested cross-validation or multiple seeds.

## Author

Rene Francisco Ferreira Santos — Software Engineering student (Infnet) and Data Science student (UVV).
Full code repository: [github.com/renefranciscofs/neostream-churn-classifier](https://github.com/renefranciscofs/neostream-churn-classifier)
