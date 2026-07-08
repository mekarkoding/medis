"""
Medical AI API – XGBoost models for cardiovascular, stroke, and diabetes risk.

Usage:
    python app.py train          # train models and print evaluation metrics
    python app.py serve          # start FastAPI server on http://127.0.0.1:8000
    python app.py serve --port 8080
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any

import joblib
import numpy as np
import pandas as pd
import uvicorn
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from imblearn.over_sampling import SMOTE
from pydantic import BaseModel, Field
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

CARDIO_CSV = BASE_DIR / "Jantung & Hipertensi" / "cardio_data.csv"
STROKE_CSV = BASE_DIR / "stroke" / "stroke_data.csv"
DIABETES_CSV = (
    BASE_DIR / "diabetes" / "diabetes_binary_5050split_health_indicators_BRFSS2015.csv"
)

CARDIO_MODEL_PATH = MODELS_DIR / "cardio_model.joblib"
STROKE_MODEL_PATH = MODELS_DIR / "stroke_model.joblib"
DIABETES_MODEL_PATH = MODELS_DIR / "diabetes_model.joblib"
METRICS_PATH = MODELS_DIR / "training_metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
DEFAULT_THRESHOLD = 0.5


# ---------------------------------------------------------------------------
# Feature engineering (shared between training inference)
# ---------------------------------------------------------------------------
def encode_cholesterol(value: float) -> int:
    """Map mg/dL cholesterol to cardio-dataset codes: 1 <200, 2 = 200-239, 3 >= 240."""
    if value < 200:
        return 1
    if value < 240:
        return 2
    return 3


def encode_glucose(value: float) -> int:
    """Map mg/dL blood glucose: 1 normal, 2 prediabetes, 3 diabetes (fasting thresholds)."""
    if value < 100:
        return 1
    if value < 126:
        return 2
    return 3


def hypertension_flag(systolic: float, diastolic: float) -> int:
    """1 if systolic >= 140 or diastolic >= 90 (JNC-7 style)."""
    return int(systolic >= 140 or diastolic >= 90)


def high_chol_flag(cholesterol: float) -> int:
    """1 if total cholesterol >= 200 mg/dL."""
    return int(cholesterol >= 200)


def calc_bmi(height_cm: float, weight_kg: float) -> float:
    """BMI from height (cm) and weight (kg)."""
    if height_cm <= 0:
        raise ValueError("tinggi_badan must be greater than 0")
    height_m = height_cm / 100.0
    return weight_kg / (height_m ** 2)


# ---------------------------------------------------------------------------
# Dataset loaders (only required columns to save memory)
# ---------------------------------------------------------------------------
def load_cardio_data(path: Path = CARDIO_CSV) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(
        path,
        sep=";",
        usecols=["ap_hi", "ap_lo", "height", "weight", "cholesterol", "gluc", "cardio"],
    )
    df = df.dropna()
    # cholesterol & gluc are already coded 1-3 in this dataset
    for col in ["ap_hi", "ap_lo", "height", "weight", "cholesterol", "gluc", "cardio"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna()
    feature_cols = ["ap_hi", "ap_lo", "height", "weight", "cholesterol", "gluc"]
    return df[feature_cols], df["cardio"].astype(int)


def load_stroke_data(path: Path = STROKE_CSV) -> tuple[pd.DataFrame, pd.Series]:
    """
    Stroke CSV has no height/weight/BP columns.
    Training uses existing bmi and hypertension columns; at inference we derive them
    from the 7 frontline inputs.
    """
    df = pd.read_csv(
        path,
        usecols=["avg_glucose_level", "bmi", "hypertension", "stroke"],
    )
    df = df.dropna()
    for col in ["avg_glucose_level", "bmi", "hypertension", "stroke"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna()
    feature_cols = ["avg_glucose_level", "bmi", "hypertension"]
    return df[feature_cols], df["stroke"].astype(int)


def load_diabetes_data(path: Path = DIABETES_CSV) -> tuple[pd.DataFrame, pd.Series]:
    """
    Diabetes CSV stores HighBP/HighChol as binary flags (no raw BP/cholesterol).
    Training uses those flags; at inference we derive them from frontline inputs.
    """
    df = pd.read_csv(
        path,
        usecols=["HighBP", "HighChol", "BMI", "Diabetes_binary"],
    )
    df = df.dropna()
    for col in ["HighBP", "HighChol", "BMI", "Diabetes_binary"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna()
    feature_cols = ["HighBP", "HighChol", "BMI"]
    return df[feature_cols], df["Diabetes_binary"].astype(int)


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------
def _xgb_params(scale_pos_weight: float | None = None) -> dict[str, Any]:
    params: dict[str, Any] = {
        "n_estimators": 200,
        "max_depth": 5,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "logloss",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    if scale_pos_weight is not None:
        params["scale_pos_weight"] = scale_pos_weight
    return params


def find_optimal_threshold(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    *,
    metric: str = "f1",
) -> tuple[float, float]:
    """Search thresholds in [0.05, 0.95] and return the best score."""
    best_threshold = DEFAULT_THRESHOLD
    best_score = -1.0
    y_true = np.asarray(y_true)

    for threshold in np.arange(0.05, 0.96, 0.01):
        y_pred = (y_prob >= threshold).astype(int)
        if metric == "recall":
            score = recall_score(y_true, y_pred, zero_division=0)
        else:
            score = f1_score(y_true, y_pred, zero_division=0)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)

    return best_threshold, best_score


def cross_validate_model(
    model: xgb.XGBClassifier,
    x: pd.DataFrame,
    y: pd.Series,
    *,
    cv_folds: int = CV_FOLDS,
) -> dict[str, dict[str, float]]:
    """Stratified k-fold CV with out-of-fold probability predictions."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    y_prob = cross_val_predict(model, x, y, cv=skf, method="predict_proba")[:, 1]
    y_pred = (y_prob >= DEFAULT_THRESHOLD).astype(int)

    metrics: dict[str, dict[str, float]] = {
        "accuracy": {"value": float(accuracy_score(y, y_pred))},
        "precision": {"value": float(precision_score(y, y_pred, zero_division=0))},
        "recall": {"value": float(recall_score(y, y_pred, zero_division=0))},
        "f1": {"value": float(f1_score(y, y_pred, zero_division=0))},
    }
    try:
        metrics["roc_auc"] = {"value": float(roc_auc_score(y, y_prob))}
    except ValueError:
        metrics["roc_auc"] = {"value": None}

    fold_scores: dict[str, list[float]] = {
        "accuracy": [],
        "precision": [],
        "recall": [],
        "f1": [],
        "roc_auc": [],
    }
    for train_idx, val_idx in skf.split(x, y):
        x_train, x_val = x.iloc[train_idx], x.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        fold_model = xgb.XGBClassifier(**model.get_params())
        fold_model.fit(x_train, y_train)
        fold_prob = fold_model.predict_proba(x_val)[:, 1]
        fold_pred = (fold_prob >= DEFAULT_THRESHOLD).astype(int)
        fold_scores["accuracy"].append(accuracy_score(y_val, fold_pred))
        fold_scores["precision"].append(precision_score(y_val, fold_pred, zero_division=0))
        fold_scores["recall"].append(recall_score(y_val, fold_pred, zero_division=0))
        fold_scores["f1"].append(f1_score(y_val, fold_pred, zero_division=0))
        try:
            fold_scores["roc_auc"].append(roc_auc_score(y_val, fold_prob))
        except ValueError:
            pass

    for key, values in fold_scores.items():
        if values:
            metrics[key]["mean"] = float(np.mean(values))
            metrics[key]["std"] = float(np.std(values))

    return metrics


def _evaluate_model(
    name: str,
    model: CalibratedClassifierCV | xgb.XGBClassifier,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    y_prob = model.predict_proba(x_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    metrics: dict[str, Any] = {
        "model": name,
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, zero_division=0),
        "roc_curve": {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "thresholds": thresholds.tolist(),
        },
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_test, y_prob))
    except ValueError:
        metrics["roc_auc"] = None

    # Metrics at default 0.5 threshold for comparison
    y_pred_default = (y_prob >= DEFAULT_THRESHOLD).astype(int)
    metrics["default_threshold_metrics"] = {
        "threshold": DEFAULT_THRESHOLD,
        "accuracy": float(accuracy_score(y_test, y_pred_default)),
        "precision": float(precision_score(y_test, y_pred_default, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred_default, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred_default, zero_division=0)),
    }

    return metrics


def _train_model_pipeline(
    x: pd.DataFrame,
    y: pd.Series,
    *,
    use_smote: bool = False,
    scale_pos_weight: float | None = None,
    threshold_metric: str = "f1",
) -> tuple[CalibratedClassifierCV, float, dict[str, dict[str, float]], pd.DataFrame, pd.Series]:
    """
    Improved training pipeline:
    1. Train/val/test split
    2. Optional SMOTE on training data (stroke)
    3. XGBoost + isotonic probability calibration
    4. Threshold tuning on validation set
    5. Returns calibrated model, optimal threshold, CV metrics, test features/labels
    """
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train,
        y_train,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    x_fit_train, y_fit_train = x_fit.copy(), y_fit.copy()
    if use_smote and y_fit.nunique() > 1:
        smote = SMOTE(random_state=RANDOM_STATE)
        x_fit_train, y_fit_train = smote.fit_resample(x_fit, y_fit)
        if isinstance(x_fit_train, np.ndarray):
            x_fit_train = pd.DataFrame(x_fit_train, columns=x_fit.columns)
        if isinstance(y_fit_train, np.ndarray):
            y_fit_train = pd.Series(y_fit_train, name=y_fit.name)

    base_model = xgb.XGBClassifier(**_xgb_params(scale_pos_weight))
    base_model.fit(x_fit_train, y_fit_train)

    calibrated = CalibratedClassifierCV(base_model, method="isotonic", cv=3)
    calibrated.fit(x_fit, y_fit)

    val_prob = calibrated.predict_proba(x_val)[:, 1]
    optimal_threshold, _ = find_optimal_threshold(y_val, val_prob, metric=threshold_metric)

    cv_model = xgb.XGBClassifier(**_xgb_params(scale_pos_weight))
    cv_metrics = cross_validate_model(cv_model, x_train, y_train)

    return calibrated, optimal_threshold, cv_metrics, x_test, y_test


def train_and_save_models() -> dict[str, Any]:
    """Train 3 calibrated XGBoost models with threshold tuning and save with joblib."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    all_metrics: dict[str, Any] = {}

    # --- Cardio ---
    print("Training cardiovascular model (calibrated + threshold tuning)...")
    x_cardio, y_cardio = load_cardio_data()
    cardio_model, cardio_threshold, cardio_cv, x_cardio_test, y_cardio_test = _train_model_pipeline(
        x_cardio, y_cardio, threshold_metric="f1"
    )
    joblib.dump(
        {
            "model": cardio_model,
            "feature_columns": list(x_cardio.columns),
            "threshold": cardio_threshold,
        },
        CARDIO_MODEL_PATH,
    )
    cardio_metrics = _evaluate_model(
        "cardiovascular", cardio_model, x_cardio_test, y_cardio_test, threshold=cardio_threshold
    )
    cardio_metrics["cv_metrics"] = cardio_cv
    cardio_metrics["improvements"] = ["isotonic_calibration", "threshold_tuning", "stratified_cv"]
    all_metrics["cardiovascular"] = cardio_metrics
    print(
        f"  ROC-AUC: {cardio_metrics['roc_auc']:.4f} | F1: {cardio_metrics['f1']:.4f} "
        f"(threshold={cardio_threshold:.2f})"
    )

    # --- Stroke (imbalanced: SMOTE + recall-focused threshold) ---
    print("Training stroke model (SMOTE + calibration + recall threshold)...")
    x_stroke, y_stroke = load_stroke_data()
    neg, pos = (y_stroke == 0).sum(), (y_stroke == 1).sum()
    stroke_weight = neg / pos if pos > 0 else 1.0
    stroke_model, stroke_threshold, stroke_cv, x_stroke_test, y_stroke_test = _train_model_pipeline(
        x_stroke,
        y_stroke,
        use_smote=True,
        scale_pos_weight=stroke_weight,
        threshold_metric="recall",
    )
    joblib.dump(
        {
            "model": stroke_model,
            "feature_columns": list(x_stroke.columns),
            "threshold": stroke_threshold,
        },
        STROKE_MODEL_PATH,
    )
    stroke_metrics = _evaluate_model(
        "stroke", stroke_model, x_stroke_test, y_stroke_test, threshold=stroke_threshold
    )
    stroke_metrics["cv_metrics"] = stroke_cv
    stroke_metrics["scale_pos_weight"] = stroke_weight
    stroke_metrics["positive_rate"] = float(pos / len(y_stroke))
    stroke_metrics["improvements"] = [
        "smote",
        "scale_pos_weight",
        "isotonic_calibration",
        "recall_threshold_tuning",
        "stratified_cv",
    ]
    all_metrics["stroke"] = stroke_metrics
    print(
        f"  ROC-AUC: {stroke_metrics['roc_auc']:.4f} | Recall: {stroke_metrics['recall']:.4f} "
        f"(threshold={stroke_threshold:.2f})"
    )

    # --- Diabetes ---
    print("Training diabetes model (calibrated + threshold tuning)...")
    x_diabetes, y_diabetes = load_diabetes_data()
    diabetes_model, diabetes_threshold, diabetes_cv, x_diabetes_test, y_diabetes_test = (
        _train_model_pipeline(x_diabetes, y_diabetes, threshold_metric="f1")
    )
    joblib.dump(
        {
            "model": diabetes_model,
            "feature_columns": list(x_diabetes.columns),
            "threshold": diabetes_threshold,
        },
        DIABETES_MODEL_PATH,
    )
    diabetes_metrics = _evaluate_model(
        "diabetes", diabetes_model, x_diabetes_test, y_diabetes_test, threshold=diabetes_threshold
    )
    diabetes_metrics["cv_metrics"] = diabetes_cv
    diabetes_metrics["improvements"] = ["isotonic_calibration", "threshold_tuning", "stratified_cv"]
    all_metrics["diabetes"] = diabetes_metrics
    print(
        f"  ROC-AUC: {diabetes_metrics['roc_auc']:.4f} | F1: {diabetes_metrics['f1']:.4f} "
        f"(threshold={diabetes_threshold:.2f})"
    )

    METRICS_PATH.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    print(f"\nModels saved to: {MODELS_DIR}")
    print(f"Metrics saved to: {METRICS_PATH}")
    _print_metrics_summary(all_metrics)
    return all_metrics


def _print_metrics_summary(metrics: dict[str, Any]) -> None:
    print("\n" + "=" * 60)
    print("EVALUATION METRICS (held-out 20% test split, tuned threshold)")
    print("=" * 60)
    for name, m in metrics.items():
        print(f"\n--- {name.upper()} ---")
        print(f"  Threshold: {m['threshold']:.2f}")
        print(f"  Accuracy : {m['accuracy']:.4f}")
        print(f"  Precision: {m['precision']:.4f}")
        print(f"  Recall   : {m['recall']:.4f}")
        print(f"  F1       : {m['f1']:.4f}")
        auc = m.get("roc_auc")
        print(f"  ROC-AUC  : {auc:.4f}" if auc is not None else "  ROC-AUC  : N/A")
        default = m.get("default_threshold_metrics", {})
        if default:
            print(
                f"  (at 0.5 threshold: F1={default['f1']:.4f}, "
                f"recall={default['recall']:.4f})"
            )
        cv = m.get("cv_metrics", {})
        if cv.get("f1", {}).get("mean") is not None:
            print(
                f"  CV F1: {cv['f1']['mean']:.4f} +/- {cv['f1']['std']:.4f} | "
                f"CV ROC-AUC: {cv['roc_auc']['mean']:.4f} +/- {cv['roc_auc']['std']:.4f}"
            )
        print(f"  Confusion matrix: {m['confusion_matrix']}")
        print(m["classification_report"])


# ---------------------------------------------------------------------------
# Inference feature builders (from 7 frontline inputs)
# ---------------------------------------------------------------------------
class PatientInput(BaseModel):
    sistolik: int = Field(..., ge=50, le=300, description="Systolic BP (mmHg)")
    diastolik: int = Field(..., ge=30, le=200, description="Diastolic BP (mmHg)")
    gula_darah: float = Field(..., ge=0, description="Blood glucose (mg/dL)")
    kolesterol: float = Field(..., ge=0, description="Total cholesterol (mg/dL)")
    asam_urat: float | None = Field(None, ge=0, description="Uric acid – not used by models")
    tinggi_badan: float = Field(..., ge=50, le=250, description="Height (cm)")
    berat_badan: float = Field(..., ge=10, le=300, description="Weight (kg)")


def build_cardio_features(p: PatientInput) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ap_hi": p.sistolik,
                "ap_lo": p.diastolik,
                "height": p.tinggi_badan,
                "weight": p.berat_badan,
                "cholesterol": encode_cholesterol(p.kolesterol),
                "gluc": encode_glucose(p.gula_darah),
            }
        ]
    )


def build_stroke_features(p: PatientInput) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "avg_glucose_level": p.gula_darah,
                "bmi": calc_bmi(p.tinggi_badan, p.berat_badan),
                "hypertension": hypertension_flag(p.sistolik, p.diastolik),
            }
        ]
    )


def build_diabetes_features(p: PatientInput) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "HighBP": hypertension_flag(p.sistolik, p.diastolik),
                "HighChol": high_chol_flag(p.kolesterol),
                "BMI": calc_bmi(p.tinggi_badan, p.berat_badan),
            }
        ]
    )


def _predict(bundle: dict, features: pd.DataFrame) -> dict[str, Any]:
    model = bundle["model"]
    cols: list[str] = bundle["feature_columns"]
    threshold: float = bundle.get("threshold", DEFAULT_THRESHOLD)
    x = features[cols]
    prob = float(model.predict_proba(x)[0, 1])
    label = int(prob >= threshold)
    return {
        "prediction": label,
        "probability": round(prob, 4),
        "threshold": threshold,
        "risk_label": "high" if label else "low",
    }


def _load_model(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}. Run `python app.py train` first."
        )
    return joblib.load(path)


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
_models_cache: dict[str, dict] = {}


def get_models() -> dict[str, dict]:
    if not _models_cache:
        _models_cache["cardio"] = _load_model(CARDIO_MODEL_PATH)
        _models_cache["stroke"] = _load_model(STROKE_MODEL_PATH)
        _models_cache["diabetes"] = _load_model(DIABETES_MODEL_PATH)
    return _models_cache


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        get_models()
    except FileNotFoundError:
        pass
    yield


app = FastAPI(
    title="Medical AI API – KKN Village Health Program",
    description="Cardiovascular, stroke, and diabetes risk prediction from 7 vital inputs.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    trained = CARDIO_MODEL_PATH.exists()
    return {"status": "ok", "models_trained": str(trained).lower()}


@app.get("/metrics")
def get_training_metrics() -> dict[str, Any]:
    if not METRICS_PATH.exists():
        raise HTTPException(404, "No training metrics found. Run `python app.py train` first.")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.post("/predict/cardio")
def predict_cardio(patient: PatientInput) -> dict[str, Any]:
    try:
        models = get_models()
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    result = _predict(models["cardio"], build_cardio_features(patient))
    return {"disease": "cardiovascular", **result}


@app.post("/predict/stroke")
def predict_stroke(patient: PatientInput) -> dict[str, Any]:
    try:
        models = get_models()
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    result = _predict(models["stroke"], build_stroke_features(patient))
    return {"disease": "stroke", **result}


@app.post("/predict/diabetes")
def predict_diabetes(patient: PatientInput) -> dict[str, Any]:
    try:
        models = get_models()
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    result = _predict(models["diabetes"], build_diabetes_features(patient))
    return {"disease": "diabetes", **result}


@app.post("/predict/all")
def predict_all(patient: PatientInput) -> dict[str, Any]:
    try:
        models = get_models()
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    return {
        "cardiovascular": _predict(models["cardio"], build_cardio_features(patient)),
        "stroke": _predict(models["stroke"], build_stroke_features(patient)),
        "diabetes": _predict(models["diabetes"], build_diabetes_features(patient)),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Medical AI – train models or serve API")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("train", help="Train XGBoost models and save evaluation metrics")

    serve_parser = sub.add_parser("serve", help="Start FastAPI server")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.command == "train":
        train_and_save_models()
    elif args.command == "serve":
        uvicorn.run("app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
