# Technical Documentation — Medical AI API

CS-oriented reference for the KKN village health ML system. Pair with [`PIPELINE.md`](PIPELINE.md) (medika / non-technical).

---

## 1. System overview

Single-file monolith (`app.py`) that does:

1. **Offline training** — 3 binary classifiers from separate CSV datasets
2. **Online inference** — FastAPI REST endpoints mapping 7 vitals → risk scores

```
┌─────────────────────────────────────────────────────────────────┐
│                         app.py                                  │
├──────────────────────┬──────────────────────────────────────────┤
│  Training (CLI)      │  Serving (FastAPI)                       │
│  train_and_save_     │  POST /predict/{cardio,stroke,diabetes}  │
│  models()            │  GET  /health, /metrics                  │
├──────────────────────┴──────────────────────────────────────────┤
│  Shared: feature engineering, data loaders, joblib I/O            │
└─────────────────────────────────────────────────────────────────┘
         │                              │
         ▼                              ▼
   models/*.joblib              JSON request/response
   training_metrics.json
```

**Stack:** Python 3.11+, FastAPI, XGBoost, scikit-learn, imbalanced-learn, pandas, joblib, pydantic.

---

## 2. Repository layout

```
ai medis/
├── app.py                          # Training + API (single entry point)
├── requirements.txt
├── model_evaluation.ipynb          # Interactive metrics / plots
├── PIPELINE.md                     # Medika-friendly doc
├── TECHNICAL.md                    # This file
├── models/
│   ├── cardio_model.joblib
│   ├── stroke_model.joblib
│   ├── diabetes_model.joblib
│   └── training_metrics.json
├── Jantung & Hipertensi/
│   └── cardio_data.csv             # sep=';', target: cardio
├── stroke/
│   └── stroke_data.csv             # target: stroke (~4.9% positive)
└── diabetes/
    └── diabetes_binary_5050split_health_indicators_BRFSS2015.csv
```

---

## 3. Problem formulation

Three **independent binary classification** tasks. No multi-task learning — each model has its own feature space derived from the same 7 frontline inputs.

| Model | Target | Train rows (approx) | Pos rate | Features (dim) |
|-------|--------|---------------------|----------|----------------|
| Cardio | `cardio` | 70,000 | ~50% | 6 |
| Stroke | `stroke` | 5,110 | ~4.9% | 3 |
| Diabetes | `Diabetes_binary` | 70,692 | ~50% | 3 |

**Constraint:** Frontline only collects 7 vitals. Models must be trainable and inferable using feature subsets derivable from those inputs.

---

## 4. Feature engineering

### 4.1 API input schema (`PatientInput`)

```python
class PatientInput(BaseModel):
    sistolik: int          # systolic BP, mmHg
    diastolik: int         # diastolic BP, mmHg
    gula_darah: float      # blood glucose, mg/dL (assumed fasting)
    kolesterol: float      # total cholesterol, mg/dL
    asam_urat: float | None  # collected but NOT used in any model
    tinggi_badan: float    # height, cm
    berat_badan: float     # weight, kg
```

Pydantic validates ranges at request time (422 on invalid input).

### 4.2 Derived helpers

| Function | Logic |
|----------|-------|
| `calc_bmi(h, w)` | `w / (h/100)²` |
| `hypertension_flag(sys, dia)` | `1 if sys≥140 or dia≥90` |
| `high_chol_flag(chol)` | `1 if chol≥200` |
| `encode_cholesterol(v)` | `<200→1, 200–239→2, ≥240→3` |
| `encode_glucose(v)` | `<100→1, 100–125→2, ≥126→3` (fasting) |

### 4.3 Per-model feature vectors

**Cardio** (`build_cardio_features`):
```text
[ap_hi, ap_lo, height, weight, cholesterol_1to3, gluc_1to3]
```

**Stroke** (`build_stroke_features`):
```text
[avg_glucose_level, bmi, hypertension_binary]
```

**Diabetes** (`build_diabetes_features`):
```text
[HighBP, HighChol, BMI]
```

### 4.4 Train/serve skew (important)

| Model | Training data | Inference |
|-------|---------------|-----------|
| Cardio | Raw BP, height, weight; chol/gluc already ordinal 1–3 in CSV | Same fields from API; chol/gluc encoded from mg/dL |
| Stroke | Uses precomputed `bmi`, `hypertension` columns (no raw BP in CSV) | BMI & hypertension **derived** from vitals |
| Diabetes | Uses precomputed `HighBP`, `HighChol`, `BMI` flags | Flags **derived** from vitals + BMI |

Stroke and diabetes have **distribution shift risk** between training columns and inference derivations.

---

## 5. Model: XGBoost

**Algorithm:** `xgboost.XGBClassifier` — gradient-boosted decision trees for tabular binary classification.

**Hyperparameters** (`_xgb_params`):

```python
{
    "n_estimators": 200,
    "max_depth": 5,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "logloss",
    "random_state": 42,
    "n_jobs": -1,
}
```

**Why XGBoost here:**
- Strong default performance on structured/tabular data
- Handles mixed numeric + low-cardinality ordinal features
- Fast to train on CPU, no GPU required
- `scale_pos_weight` for class imbalance (stroke)

**Not used (yet):** hyperparameter search (Optuna/grid), early stopping, feature importance in API.

---

## 6. Training pipeline (`_train_model_pipeline`)

```mermaid
flowchart TD
    A[Full dataset X, y] --> B[train_test_split 80/20 stratified]
    B --> C[train split]
    B --> D[test split - held out]
    C --> E[train/val split 80/20 stratified]
    E --> F[fit subset]
    E --> G[val subset]
    F --> H{use_smote?}
    H -->|yes| I[SMOTE on fit only]
    H -->|no| J[fit as-is]
    I --> K[fit XGBoost base_model]
    J --> K
    K --> L[CalibratedClassifierCV isotonic cv=3 on fit]
    G --> M[threshold search on val probs]
    L --> M
    M --> N[return calibrated model + threshold]
    C --> O[5-fold CV metrics on full train split]
```

### 6.1 Data splits

| Split | Fraction | Purpose |
|-------|----------|---------|
| Test | 20% | Final evaluation only |
| Train | 80% | Further split + CV |
| Fit (within train) | 64% of total | Model fitting (+ SMOTE) |
| Val (within train) | 16% of total | Threshold tuning |

All splits use `stratify=y` to preserve class ratios.

### 6.2 Class imbalance (stroke)

Stroke applies **two** techniques on the fit split:

1. **`scale_pos_weight`** = `n_negative / n_positive` ≈ 22.5
2. **SMOTE** — synthetic oversampling of minority class (fit split only)

SMOTE is **not** applied to val/test (avoids leakage).

### 6.3 Probability calibration

```python
CalibratedClassifierCV(base_model, method="isotonic", cv=3)
calibrated.fit(x_fit, y_fit)  # fit on NON-SMOTE data
```

- Wraps the XGBoost estimator
- **Isotonic regression** maps raw `predict_proba` to better-calibrated probabilities
- Calibrated on original `x_fit` (not SMOTE resample) so calibration reflects real class frequencies

### 6.4 Threshold tuning (`find_optimal_threshold`)

Grid search over `[0.05, 0.95]` step `0.01` on **validation** probabilities:

| Model | Optimized metric | Rationale |
|-------|------------------|-----------|
| Cardio | F1 | Balanced precision/recall |
| Diabetes | F1 | Balanced |
| Stroke | Recall | Screening: prefer catching positives |

Default `0.5` is kept in metrics as `default_threshold_metrics` for comparison.

**Saved artifact:**
```python
joblib.dump({
    "model": calibrated_model,
    "feature_columns": [...],
    "threshold": 0.34,  # example
}, path)
```

### 6.5 Cross-validation

Separate 5-fold stratified CV on the **80% train split** (not test). Reports mean ± std for accuracy, precision, recall, F1, ROC-AUC. Used for reporting only — does not select the final model.

---

## 7. Evaluation metrics

Computed on held-out **20% test set** with tuned threshold:

| Metric | Meaning |
|--------|---------|
| Accuracy | `(TP+TN) / all` — misleading on imbalanced data |
| Precision | `TP / (TP+FP)` |
| Recall | `TP / (TP+FN)` |
| F1 | Harmonic mean of precision & recall |
| ROC-AUC | Area under ROC; threshold-independent ranking quality |
| Confusion matrix | `[[TN, FP], [FN, TP]]` |

**Current test results (tuned threshold):**

| Model | Threshold | F1 | Recall | ROC-AUC |
|-------|-----------|-----|--------|---------|
| Cardiovascular | 0.34 | 0.719 | 0.751 | 0.779 |
| Stroke | 0.05 | 0.100 | 0.357 | 0.573 |
| Diabetes | 0.39 | 0.736 | 0.841 | 0.772 |

Stroke ROC-AUC ~0.57 is barely above random — only 3 features and severe imbalance.

Full curves + CV stats: `models/training_metrics.json` or `model_evaluation.ipynb`.

---

## 8. Inference path

```python
def _predict(bundle, features):
    prob = bundle["model"].predict_proba(features)[0, 1]
    label = int(prob >= bundle["threshold"])
    return {"prediction": label, "probability": prob, "threshold": ..., "risk_label": ...}
```

1. `PatientInput` validated by FastAPI/Pydantic
2. `build_*_features()` → single-row `DataFrame`
3. Column order enforced via saved `feature_columns`
4. `CalibratedClassifierCV.predict_proba` → calibrated P(y=1)
5. Compare to per-model `threshold` (not global 0.5)

Models loaded once at startup into `_models_cache` (lifespan handler). Missing models → 503 on predict, 200 on `/health` with `models_trained: false`.

---

## 9. API reference

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | `{"status": "ok", "models_trained": "true"}` |
| `GET` | `/metrics` | Full `training_metrics.json` |
| `POST` | `/predict/cardio` | Cardiovascular risk |
| `POST` | `/predict/stroke` | Stroke risk |
| `POST` | `/predict/diabetes` | Diabetes risk |
| `POST` | `/predict/all` | All three in one call |

**Swagger UI:** `http://127.0.0.1:8000/docs`

### Example

```bash
curl -X POST http://127.0.0.1:8000/predict/all \
  -H "Content-Type: application/json" \
  -d '{
    "sistolik": 140,
    "diastolik": 90,
    "gula_darah": 110,
    "kolesterol": 220,
    "tinggi_badan": 165,
    "berat_badan": 70
  }'
```

---

## 10. CLI

```bash
pip install -r requirements.txt

python app.py train          # train + write models/ + metrics JSON
python app.py serve          # uvicorn on 127.0.0.1:8000
python app.py serve --port 8080
```

Notebook path:
```bash
jupyter notebook model_evaluation.ipynb
```

---

## 11. Design decisions & tradeoffs

| Decision | Why | Downside |
|----------|-----|----------|
| Single `app.py` | KKN scope, easy deploy | Harder to test/mock at scale |
| 3 separate models | Different datasets, different feature sets | No shared representation |
| joblib not ONNX | Simple Python deploy | No edge/mobile without conversion |
| Isotonic calibration | Better probability semantics | Can overfit on small val sets |
| Stroke recall threshold | Clinical screening bias | Low precision (~6%) |
| No auth on API | Local/demo use | Must add JWT/API key for prod |
| `asam_urat` in schema but unused | Future-proofing | Confusing unless documented |

---

## 12. Known limitations (engineering)

1. **No model versioning** — overwriting `models/*.joblib` loses previous weights
2. **No input logging / monitoring** — no drift detection
3. **No integration tests** — manual curl / Swagger only
4. **Train/serve feature mismatch** on stroke & diabetes (see §4.4)
5. **Stroke model weak** — consider collecting age, smoking, etc. or dropping stroke until better data
6. **Calibration fit on small fit split** — stroke has few positives per fold
7. **SMOTE + scale_pos_weight together** — may over-compensate; ablation not done

---

## 13. Extension ideas

| Area | Suggestion |
|------|------------|
| **Structure** | Split into `train.py`, `api.py`, `features.py`, `config.py` |
| **Config** | YAML for paths, hyperparams, thresholds |
| **Serving** | Docker + `gunicorn` + uvicorn workers |
| **MLOps** | MLflow tracking, DVC for datasets |
| **Better stroke** | Add age if collected; try `HistGradientBoosting` + `class_weight` |
| **Thresholds** | Expose per-endpoint threshold override or cost-sensitive tuning |
| **Tests** | `pytest` for feature builders + API with `TestClient` |
| **Export** | ONNX / `skl2onnx` for non-Python clients |

---

## 14. Key code map (`app.py`)

| Lines (approx) | Module |
|----------------|--------|
| 39–59 | Paths, constants |
| 65–98 | Feature encoding helpers |
| 104–151 | CSV loaders (`usecols` for memory) |
| 157–348 | Training pipeline |
| 351–449 | `train_and_save_models()` |
| 484–528 | Pydantic schema + inference feature builders |
| 531–545 | `_predict`, `_load_model` |
| 551–633 | FastAPI app + routes |
| 638–665 | CLI (`argparse`) |

---

## 15. Quick mental model

```text
7 vitals → per-model feature engineering → calibrated XGBoost → P(risk)
                                              ↓
                                    compare to saved threshold
                                              ↓
                                    {prediction, probability, risk_label}
```

Three pipelines, one API contract, joblib artifacts, no database, no queue — intentionally minimal for a village health KKN deployment.
