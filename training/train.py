"""
CardioSuraksha — training pipeline for the 10-year cardiac-risk classifier.

What it does
------------
1. Loads the Framingham Heart Study cohort (downloads it on first run).
2. Cleans + imputes the Tier-1 / Tier-1.5 / Tier-2 features named in the spec.
3. Trains and cross-validates three models (Logistic Regression, Random Forest,
   Gradient Boosting), all inside a scaling + imputation Pipeline.
4. Reports ROC-AUC / PR-AUC / a full classification report at a tuned threshold.
5. Deploys a *calibrated logistic-regression* model as the primary scorer
   (interpretable, portable) and saves the best-AUC model alongside it.
6. Exports artifacts used by the backend and the (offline-capable) frontend:
       backend/models/best_model.pkl     - highest-CV-AUC model, kept for reference/comparison
       backend/models/model_meta.json    - LR coefficients + isotonic calibration knots,
                                            metrics, feature spec, thresholds
       frontend/assets/model.js          - the SAME coefficients + calibration knots,
                                            embedded for in-browser scoring

   The deployed scorer is a plain Logistic Regression + a separately-fit
   isotonic calibration step. Both are exported as plain numbers (weights,
   scaler stats, and a small monotonic lookup table) rather than a pickled
   sklearn object, so the backend (model_service.py) and the browser
   (assets/app.js) run the IDENTICAL arithmetic and always agree — the
   frontend does not need the backend running to produce the same result.

Run:  python training/train.py
"""

import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_curve,
)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from feature_config import (  # noqa: E402
    FEATURES,
    TARGET,
    FEATURE_LABELS,
    FEATURE_DRIVER,
    CUTOFFS,
    PLAUSIBILITY,
)

DATA_PATH = os.path.join(HERE, "data", "framingham.csv")
DATA_URL = (
    "https://raw.githubusercontent.com/GauravPadawe/"
    "Framingham-Heart-Study/master/framingham.csv"
)
MODELS_DIR = os.path.join(ROOT, "backend", "models")
FRONTEND_ASSETS = os.path.join(ROOT, "frontend", "assets")

RANDOM_STATE = 42

# Clinically meaningful 10-year CHD risk bands (fraction).
RISK_BANDS = {"moderate": 0.10, "high": 0.20}


def load_data() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        print(f"[data] downloading Framingham cohort -> {DATA_PATH}")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    # The raw file uses "NA" strings; coerce everything numeric.
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    print(f"[data] loaded {len(df)} rows, {df[TARGET].mean():.1%} positive (TenYearCHD)")
    return df


def build_pipeline(estimator) -> Pipeline:
    pre = ColumnTransformer(
        [("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), FEATURES)],
        remainder="drop",
    )
    return Pipeline([("pre", pre), ("clf", estimator)])


def tuned_threshold(y_true, y_prob):
    """Pick the threshold maximising Youden's J (sensitivity + specificity - 1).

    Screening tools favour sensitivity, so J is a reasonable operating point;
    the deployed *categories* use absolute-risk bands instead (see RISK_BANDS).
    """
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    j = tpr - fpr
    return float(thr[int(np.argmax(j))])


def evaluate(name, pipe, X_tr, y_tr, X_te, y_te, cv):
    cv_auc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
    pipe.fit(X_tr, y_tr)
    prob = pipe.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, prob)
    ap = average_precision_score(y_te, prob)
    thr = tuned_threshold(y_te, prob)
    pred = (prob >= thr).astype(int)
    print(f"\n=== {name} ===")
    print(f"  CV ROC-AUC : {cv_auc.mean():.3f} +/- {cv_auc.std():.3f}")
    print(f"  Test ROC-AUC: {auc:.3f} | PR-AUC: {ap:.3f} | thr*: {thr:.3f}")
    print("  Confusion matrix @thr*:")
    print(confusion_matrix(y_te, pred))
    print(classification_report(y_te, pred, digits=3, zero_division=0))
    return {"cv_auc": float(cv_auc.mean()), "test_auc": float(auc),
            "pr_auc": float(ap), "threshold": thr, "pipeline": pipe}


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FRONTEND_ASSETS, exist_ok=True)

    df = load_data()
    X = df[FEATURES]
    y = df[TARGET].fillna(0).astype(int)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)

    candidates = {
        "LogisticRegression": build_pipeline(LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
        "RandomForest": build_pipeline(RandomForestClassifier(
            n_estimators=400, max_depth=6, class_weight="balanced_subsample",
            random_state=RANDOM_STATE, n_jobs=-1)),
        "GradientBoosting": build_pipeline(GradientBoostingClassifier(
            random_state=RANDOM_STATE)),
    }

    results = {name: evaluate(name, pipe, X_tr, y_tr, X_te, y_te, cv)
               for name, pipe in candidates.items()}

    best_name = max(results, key=lambda k: results[k]["cv_auc"])
    print(f"\n[select] best CV ROC-AUC model: {best_name}")

    # ---- Deploy a Logistic Regression + isotonic calibration as the primary
    # scorer. ----
    # Calibration is fit as a SEPARATE, deterministic step (rather than the
    # cv-averaged CalibratedClassifierCV) specifically so it reduces to a small
    # monotonic lookup table (`X_thresholds_` / `y_thresholds_`) that can be
    # exported as plain numbers and re-applied with linear interpolation in
    # JavaScript. This lets the browser (frontend/assets/model.js) reproduce
    # the backend's calibrated probability EXACTLY — no server required.
    X_fit, X_cal, y_fit, y_cal = train_test_split(
        X_tr, y_tr, test_size=0.25, stratify=y_tr, random_state=RANDOM_STATE
    )
    lr_pipe = build_pipeline(LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE))
    lr_pipe.fit(X_fit, y_fit)

    raw_cal = lr_pipe.predict_proba(X_cal)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(raw_cal, y_cal)

    raw_test = lr_pipe.predict_proba(X_te)[:, 1]
    cal_test = iso.predict(raw_test)
    print(f"\n[deploy] LR+isotonic test ROC-AUC: {roc_auc_score(y_te, cal_test):.3f} "
          f"(ROC-AUC is rank-invariant to monotonic calibration, so this matches "
          f"the raw LR's AUC — calibration only reshapes the probabilities used "
          f"for the LOW/MODERATE/HIGH bands)")

    joblib.dump(results[best_name]["pipeline"],
                os.path.join(MODELS_DIR, "best_model.pkl"))

    # ---- Export LR coefficients + isotonic knots for explainability & JS. ----
    scaler = lr_pipe.named_steps["pre"].named_transformers_["num"].named_steps["scale"]
    imputer = lr_pipe.named_steps["pre"].named_transformers_["num"].named_steps["impute"]
    clf = lr_pipe.named_steps["clf"]

    coef = clf.coef_[0].tolist()
    intercept = float(clf.intercept_[0])
    means = scaler.mean_.tolist()
    stds = scaler.scale_.tolist()
    medians = imputer.statistics_.tolist()
    isotonic = {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}

    meta = {
        "model_name": "CardioSuraksha 10-year CHD risk classifier",
        "version": "1.0",
        "trained_on": "Framingham Heart Study cohort (public)",
        "label": "TenYearCHD (10-year coronary heart disease event)",
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "positive_rate": float(y.mean()),
        "features": FEATURES,
        "feature_labels": FEATURE_LABELS,
        "feature_driver": FEATURE_DRIVER,
        "cutoffs": CUTOFFS,
        "plausibility": PLAUSIBILITY,
        "risk_bands": RISK_BANDS,
        "metrics": {n: {k: r[k] for k in ("cv_auc", "test_auc", "pr_auc", "threshold")}
                    for n, r in results.items()},
        "deployed": "LogisticRegression+IsotonicCalibration",
        "logreg": {
            "coef": coef,
            "intercept": intercept,
            "means": means,
            "stds": stds,
            "medians": medians,
        },
        "isotonic": isotonic,
    }
    with open(os.path.join(MODELS_DIR, "model_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[export] {os.path.join(MODELS_DIR, 'model_meta.json')}")

    # ---- Emit an embeddable JS module so the frontend runs with no backend. ----
    # Pull the Ayurvedic knowledge base from the backend so there is a single
    # source of truth shared by the API and the offline browser fallback.
    sys.path.insert(0, os.path.join(ROOT, "backend"))
    from ayurveda import KNOWLEDGE, NON_MODIFIABLE, DISCLAIMER  # noqa: E402

    js = (
        "// AUTO-GENERATED by training/train.py — do not edit by hand.\n"
        "// In-browser logistic-regression scorer + explainability for CardioSuraksha.\n"
        "window.CARDIAC_MODEL = " + json.dumps({
            "features": FEATURES,
            "feature_labels": FEATURE_LABELS,
            "feature_driver": FEATURE_DRIVER,
            "cutoffs": CUTOFFS,
            "plausibility": PLAUSIBILITY,
            "risk_bands": RISK_BANDS,
            "coef": coef,
            "intercept": intercept,
            "means": means,
            "stds": stds,
            "medians": medians,
            "isotonic": isotonic,
            "metrics": meta["metrics"],
            "deployed": meta["deployed"],
            "knowledge": KNOWLEDGE,
            "non_modifiable": NON_MODIFIABLE,
            "disclaimer": DISCLAIMER,
        }, indent=2) + ";\n"
    )
    with open(os.path.join(FRONTEND_ASSETS, "model.js"), "w") as f:
        f.write(js)
    print(f"[export] {os.path.join(FRONTEND_ASSETS, 'model.js')}")
    print("\n[done] training complete.")


if __name__ == "__main__":
    main()
