"""
CardioSuraksha backend API (FastAPI).

Endpoints
    GET  /api/meta               -> model card: metrics, feature spec, risk bands
    POST /api/predict            -> risk score + drivers + Ayurvedic suggestions
    POST /api/log                -> save a user's profile snapshot (tailoring)
    GET  /api/history/{user_id}  -> that user's logged snapshots (trend)
The frontend (../frontend) is served as static files at /.

The frontend can ALSO run fully offline using frontend/assets/model.js; this
backend is the production path and adds persistence + server-side scoring.
"""

import json
import os
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ayurveda import get_suggestions
from model_service import ModelService

HERE = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(os.path.dirname(HERE), "frontend")
DATA_DIR = os.path.join(HERE, "user_data")
os.makedirs(DATA_DIR, exist_ok=True)

app = FastAPI(title="CardioSuraksha API", version="1.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

svc = ModelService()


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class Lifestyle(BaseModel):
    sleep_hours: Optional[float] = None
    sleep_quality: Optional[str] = None      # good | fair | poor
    stress_level: Optional[str] = None       # low | moderate | high | severe
    phys_activity: Optional[str] = None      # sedentary | moderate | active
    diet_fried: Optional[str] = None         # rare | sometimes | often | daily
    diet_fruitveg: Optional[str] = None      # low | medium | high
    alcohol_use: Optional[str] = None        # none | moderate | heavy
    family_history_cvd: Optional[bool] = None


class PredictRequest(BaseModel):
    # Tier-1 core (BMI derived on the client from height/weight or sent directly)
    age: float
    male: int = Field(ge=0, le=1)
    BMI: float
    sysBP: float
    diaBP: float
    heartRate: float
    currentSmoker: int = Field(0, ge=0, le=1)
    cigsPerDay: float = 0
    diabetes: int = Field(0, ge=0, le=1)
    prevalentHyp: int = Field(0, ge=0, le=1)
    BPMeds: int = Field(0, ge=0, le=1)
    # Tier 1.5 / Tier 2 optional refinements
    totChol: Optional[float] = None
    glucose: Optional[float] = None
    # Routing flag (spec §5): a prior event bypasses primary screening
    prior_cvd_event: bool = False
    # Optional self-logged context for tailored Ayurvedic suggestions
    lifestyle: Optional[Lifestyle] = None

    def features(self) -> Dict:
        return {f: getattr(self, f) for f in svc.features}


class LogRequest(BaseModel):
    user_id: str
    inputs: PredictRequest
    percent: Optional[float] = None
    category: Optional[str] = None
    note: Optional[str] = None
    timestamp: str  # ISO timestamp supplied by the client


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate(inputs: Dict) -> None:
    for feat, (lo, hi) in svc.meta["plausibility"].items():
        v = inputs.get(feat)
        if v is None:
            continue
        if not (lo <= float(v) <= hi):
            raise HTTPException(
                status_code=422,
                detail=f"{svc.meta['feature_labels'].get(feat, feat)} "
                       f"value {v} is outside the plausible range {lo}–{hi}.",
            )


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/api/meta")
def meta():
    m = svc.meta
    return {
        "model_name": m["model_name"],
        "version": m["version"],
        "trained_on": m["trained_on"],
        "label": m["label"],
        "deployed": m["deployed"],
        "metrics": m["metrics"],
        "risk_bands": m["risk_bands"],
        "features": m["features"],
        "feature_labels": m["feature_labels"],
        "cutoffs": m["cutoffs"],
    }


@app.post("/api/predict")
def predict(req: PredictRequest):
    feats = req.features()
    validate(feats)

    # Routing flag: known prior event -> secondary prevention, skip scoring.
    if req.prior_cvd_event:
        return {
            "routed": True,
            "category": "SECONDARY-PREVENTION",
            "message": (
                "You reported a prior cardiac event (heart attack, stroke or "
                "angina). Primary-screening scoring does not apply — you should be "
                "in a secondary-prevention pathway. Please consult your physician "
                "for ongoing management."
            ),
            "suggestions": get_suggestions(["stress", "sleep"]),
        }

    lifestyle = req.lifestyle.dict() if req.lifestyle else {}
    # family history nudges the driver list even though it is not a model feature
    result = svc.predict(feats, lifestyle)
    drivers = list(result["top_drivers"])
    if lifestyle.get("family_history_cvd"):
        drivers.append("stress")  # emphasise controllable levers alongside genetics
    result["suggestions"] = get_suggestions(drivers)
    result["routed"] = False
    return result


@app.post("/api/log")
def log(entry: LogRequest):
    path = os.path.join(DATA_DIR, f"{_safe(entry.user_id)}.json")
    history: List[Dict] = []
    if os.path.exists(path):
        with open(path) as f:
            history = json.load(f)
    history.append(entry.dict())
    with open(path, "w") as f:
        json.dump(history, f, indent=2, default=str)
    return {"ok": True, "count": len(history)}


@app.get("/api/history/{user_id}")
def history(user_id: str):
    path = os.path.join(DATA_DIR, f"{_safe(user_id)}.json")
    if not os.path.exists(path):
        return {"user_id": user_id, "history": []}
    with open(path) as f:
        return {"user_id": user_id, "history": json.load(f)}


def _safe(user_id: str) -> str:
    return "".join(c for c in user_id if c.isalnum() or c in ("-", "_", "@", ".")) or "anon"


# Serve the frontend (mounted last so /api/* wins).
if os.path.isdir(FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
