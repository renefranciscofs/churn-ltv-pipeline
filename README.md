# Churn Pipeline — NeoStream (DR3)

Subscriber churn classification pipeline for a fictional streaming service (NeoStream) — Machine Learning course project (Instituto Infnet). The pipeline takes raw data and returns churn probability from a single serialized artifact, production-ready.

**Published model on Hugging Face:** https://huggingface.co/renefransfs/neostream-churn-classifier

## Results

| Version | Optimization | Accuracy (test) | Precision (churn) | Recall (churn) | F1 (churn) |
|---|---|---|---|---|---|
| v1 | accuracy | 0.825 | 0.56 | 0.01 | 0.02 |
| v2 | F1 + `class_weight="balanced"` | 0.590 | 0.24 | **0.64** | **0.35** |

Stratified 80/20 split (seed 42) · GridSearchCV 5-fold · C ∈ {0.01, 0.1, 1, 10, 100}

v1 shows the classic imbalance trap: optimizing accuracy with 17.5% churn produces a model that predicts "no churn" almost always (1% recall — useless for retention). v2 switches the optimization objective to F1 and balances class costs: 64% recall.

## TP2 — model evaluation, diagnosis and comparison

The second deliverable (`renefrancisco_ferreirasantos_DR3_TP2.ipynb`) evaluates and stress-tests the pipeline with 10 exercises: confusion-matrix cost analysis, precision × recall thresholds (0.3/0.5/0.7), ROC/AUC, a from-scratch sigmoid demonstration, multinomial logistic regression, learning curves with Ridge regularization (C ∈ {0.01, 1, 100}), maximum-margin SVM with decision-boundary plots, soft-margin tuning, RBF kernel comparison (0.8554 → 0.9404 test accuracy on the LTV task), and a final evidence-based LR × SVC decision — **conclusion: LogisticRegression stays in production**, with a recommended threshold of 0.3 (recall 0.957).

## Structure

```
├── assinantes_neostream.csv        # synthetic dataset (12,000 subscribers)
├── pipeline_final_churn.py         # v1 — optimizes accuracy
├── pipeline_final_churn_v2.py      # v2 — class_weight balanced + scoring f1
├── preprocessamento_heterogeneo.py # preprocessing analysis/experiments
├── pipeline_classificacao.py       # first classification experiments
├── renefrancisco_ferreirasantos_DR3_TP1.ipynb  # TP1 notebook (pipeline)
├── renefrancisco_ferreirasantos_DR3_TP2.ipynb  # TP2 notebook (evaluation)
├── model_card.md                   # Hugging Face model card
└── hf_push.py                      # publishes the model to the Hugging Face Hub
```

## How to run

```bash
pip install -r requirements.txt
python pipeline_final_churn_v2.py   # trains and serializes the artifact
```

Inference with the serialized pipeline:

```python
import joblib, pandas as pd

model = joblib.load('pipeline_final_churn_v2.joblib')
print(model.predict_proba(pd.DataFrame([{
    'tempo_assinatura_meses': 8, 'uso_medio_semanal_horas': 3.5,
    'numero_reclamacoes': 4, 'plano': 'Premium',
    'metodo_pagamento': 'Pix', 'dispositivo_principal': 'Celular'}]))[:, 1])
```

**Republish to Hugging Face** (when the artifact changes):

```bash
HF_TOKEN=your_token python hf_push.py
```

## Design decisions

1. **Single sklearn pipeline:** preprocessing serialized together with the model — production calls `predict` on raw data, eliminating data-leakage risk and drift between environments.
2. **`handle_unknown="ignore"`:** unseen categories in production do not break inference.
3. **Stratified split:** same churn proportion in train and test.
4. **Imbalance handled in cost, not data:** `class_weight="balanced"` + `scoring="f1"`.

## Limitations

- Synthetic data — metrics do not transfer to real datasets.
- Churn-class precision (0.24) is still low: in production, calibrate the decision threshold via `precision_recall_curve` according to retention cost (TP2 recommends 0.3).
- Metrics from a single seed; confidence intervals would require nested cross-validation or multiple seeds.

## Stack

Python · scikit-learn · pandas · numpy · joblib · matplotlib
