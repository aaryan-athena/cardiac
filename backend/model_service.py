"""
Model service: loads the trained artifacts and turns a user's inputs into a
calibrated risk probability, a risk category, ranked risk drivers, and the
active-driver list that the Ayurvedic engine consumes.

Scoring is done with plain numpy arithmetic (standardize -> logistic-regression
dot product -> isotonic-calibration lookup) rather than by loading a pickled
sklearn object. This is deliberate: frontend/assets/model.js embeds the exact
same coefficients, scaler stats and isotonic knots and reimplements this same
arithmetic in JavaScript, so the browser reproduces this service's output
exactly, with no backend required. If you change the math here, mirror the
change in assets/app.js's offlinePredict().
"""

import json
import math
import os
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, "models")


class ModelService:
    def __init__(self) -> None:
        with open(os.path.join(MODELS_DIR, "model_meta.json")) as f:
            self.meta = json.load(f)
        self.features: List[str] = self.meta["features"]
        self.driver_map: Dict[str, str] = self.meta["feature_driver"]
        self.cutoffs: Dict[str, float] = self.meta["cutoffs"]
        self.bands = self.meta["risk_bands"]
        lr = self.meta["logreg"]
        self.coef = np.array(lr["coef"], dtype=float)
        self.intercept = float(lr["intercept"])
        self.means = np.array(lr["means"], dtype=float)
        self.stds = np.array(lr["stds"], dtype=float)
        self.medians = np.array(lr["medians"], dtype=float)
        iso = self.meta["isotonic"]
        # X_thresholds_/y_thresholds_ from sklearn's IsotonicRegression: a
        # small monotonic lookup table. np.interp clips to the edge y-values
        # for out-of-range x, matching IsotonicRegression(out_of_bounds="clip").
        self.iso_x = np.array(iso["x"], dtype=float)
        self.iso_y = np.array(iso["y"], dtype=float)

    # ---- input assembly ----------------------------------------------------
    def _row(self, inputs: Dict) -> np.ndarray:
        """Build a feature row, imputing missing optional (Tier-1.5/2) fields
        with the training medians (matches the pipeline's imputer)."""
        row = []
        for i, feat in enumerate(self.features):
            v = inputs.get(feat, None)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                v = self.medians[i]
            row.append(float(v))
        return np.array(row, dtype=float)

    # ---- scoring -----------------------------------------------------------
    def category(self, prob: float) -> str:
        if prob >= self.bands["high"]:
            return "HIGH"
        if prob >= self.bands["moderate"]:
            return "MODERATE"
        return "LOW"

    def contributions(self, row: np.ndarray) -> List[Dict]:
        """Per-feature log-odds contribution: coef * (x - mean) / std.
        Positive => pushes risk up. Ranked by magnitude of upward push."""
        z = (row - self.means) / self.stds
        contrib = self.coef * z
        out = []
        for i, feat in enumerate(self.features):
            out.append({
                "feature": feat,
                "label": self.meta["feature_labels"][feat],
                "driver": self.driver_map[feat],
                "value": float(row[i]),
                "contribution": float(contrib[i]),
            })
        out.sort(key=lambda d: d["contribution"], reverse=True)
        return out

    def active_drivers(self, contribs: List[Dict], lifestyle: Optional[Dict]) -> List[str]:
        """Ordered, de-duplicated driver keys: strongest positive model drivers
        first, then lifestyle flags derived from self-logged data."""
        drivers: List[str] = []
        for c in contribs:
            if c["contribution"] > 0.05:  # meaningful upward push only
                d = c["driver"]
                if d not in drivers:
                    drivers.append(d)
        for d in self._lifestyle_drivers(lifestyle or {}):
            if d not in drivers:
                drivers.append(d)
        return drivers

    @staticmethod
    def _lifestyle_drivers(ls: Dict) -> List[str]:
        """Map optional self-logged lifestyle data to driver keys."""
        out = []
        # sleep_hours < 6 or self-reported poor sleep quality
        sh = ls.get("sleep_hours")
        if (sh is not None and sh < 6) or ls.get("sleep_quality") == "poor":
            out.append("sleep")
        if ls.get("stress_level") in ("high", "severe"):
            out.append("stress")
        if ls.get("phys_activity") == "sedentary":
            out.append("physical_inactivity")
        if ls.get("diet_fried") in ("often", "daily"):
            out.append("diet_fried")
        if ls.get("alcohol_use") in ("moderate", "heavy"):
            out.append("alcohol")
        return out

    def flags(self, inputs: Dict) -> List[Dict]:
        """Asian-Indian-cutoff banded flags for the fields the user provided."""
        flags = []
        for feat, cut in self.cutoffs.items():
            v = inputs.get(feat)
            if v is None:
                continue
            if feat == "age":
                continue  # age cutoff is a screening entry point, not a "flag"
            if float(v) >= cut:
                flags.append({
                    "feature": feat,
                    "label": self.meta["feature_labels"].get(feat, feat),
                    "value": float(v),
                    "cutoff": cut,
                })
        return flags

    def raw_probability(self, row: np.ndarray) -> float:
        """Uncalibrated logistic-regression probability (sigmoid of the logit)."""
        z = (row - self.means) / self.stds
        logit = self.intercept + float(np.dot(self.coef, z))
        return 1.0 / (1.0 + math.exp(-logit))

    def calibrate(self, raw_prob: float) -> float:
        """Apply the isotonic calibration lookup (same knots as model.js)."""
        return float(np.interp(raw_prob, self.iso_x, self.iso_y))

    def predict(self, inputs: Dict, lifestyle: Optional[Dict] = None) -> Dict:
        row = self._row(inputs)
        prob = self.calibrate(self.raw_probability(row))
        contribs = self.contributions(row)
        drivers = self.active_drivers(contribs, lifestyle)
        # Any feature over its Asian-Indian cutoff should surface its guidance
        # even if the linear model weights it lightly (e.g. BMI in Framingham).
        flags = self.flags(inputs)
        for fl in flags:
            d = self.driver_map.get(fl["feature"])
            if d and d not in drivers:
                drivers.append(d)
        return {
            "probability": prob,
            "percent": round(prob * 100, 1),
            "category": self.category(prob),
            "contributions": contribs,
            "top_drivers": drivers,
            "flags": flags,
            "bands": self.bands,
        }
