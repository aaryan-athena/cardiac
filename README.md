# ❤️ CardioSuraksha

**An ML-powered cardiac-risk screening platform with an Ayurvedic wellness angle.**

CardioSuraksha estimates a person's **10-year risk of a coronary heart-disease
(CHD) event** from a handful of field-collectable measurements, explains *which
factors are driving that risk*, and maps each driver to **matched Ayurvedic
herbs, diet and lifestyle guidance** — e.g. poor sleep → *Ashwagandha / Jatamansi
+ sleep hygiene*, high BP → *Arjuna + Anulom-Vilom*, high sugar → *Gurmar / Methi*.

The parameter design follows the project's screening-parameter specification
(INTERHEART-derived, Asian-Indian cutoffs per Misra 2009, tiered by field
collectability).

---

## What's inside

```
cardiac/
├── training/            # ML training pipeline
│   ├── feature_config.py    # single source of truth for features/cutoffs/mapping
│   ├── train.py             # download → clean → train → evaluate → export
│   ├── data/framingham.csv  # dataset (auto-downloaded on first run)
│   └── requirements.txt
├── backend/             # FastAPI service
│   ├── main.py              # /api/predict, /api/meta, /api/log, /api/history
│   ├── model_service.py     # scoring + explainability (per-feature contributions)
│   ├── ayurveda.py          # Ayurvedic knowledge base + suggestion engine
│   ├── models/              # trained artifacts (model_meta.json is the one that matters;
│   │                         #   best_model.pkl is kept only for offline comparison)
│   └── requirements.txt
├── frontend/            # polished web platform (served by the backend)
│   ├── index.html           # landing page: what it is + how it works (marketing/explainer)
│   ├── app.html              # the tool: assessment form + results
│   └── assets/ styles.css · app.js · model.js (auto-generated)
├── run.ps1              # one-shot: install → train (if needed) → serve
└── README.md
```

---

## The dataset

**Framingham Heart Study cohort** (public, 4,240 records, ~15% positive), whose
columns map almost 1:1 onto the specified Tier-1 / Tier-1.5 / Tier-2 parameters
and carry the exact **`TenYearCHD`** outcome label the spec names.

| Spec parameter | Framingham column | Tier |
|---|---|---|
| age, sex | `age`, `male` | 1 |
| BMI (from height/weight) | `BMI` | 1 |
| systolic / diastolic BP, resting HR | `sysBP`, `diaBP`, `heartRate` | 1 |
| tobacco status / quantity | `currentSmoker`, `cigsPerDay` | 1 |
| diabetes, hypertension, on BP meds | `diabetes`, `prevalentHyp`, `BPMeds` | 1 |
| prior CVD event (**routing flag**) | `prevalentStroke` | 1 |
| total cholesterol | `totChol` | 2 |
| blood glucose | `glucose` | 1.5 |

Spec parameters absent from Framingham (waist circumference, physical activity,
diet, alcohol, family history, psychosocial stress, HbA1c, HDL) are still
collected by the platform and **drive the Ayurvedic / lifestyle engine** — they
just aren't fed to the trained classifier. This mirrors the spec's own tiered,
field-collectable philosophy.

---

## The model

`train.py` cross-validates three models and reports full metrics:

| Model | CV ROC-AUC |
|---|---|
| **Logistic Regression** (deployed) | **≈ 0.73** |
| Random Forest | ≈ 0.72 |
| Gradient Boosting | ≈ 0.71 |

A **Logistic Regression + isotonic calibration** is deployed as the primary
scorer: the LR coefficients give clean per-feature risk contributions (used for
the "what's driving your risk" panel and the Ayurvedic mapping), and a
separately-fit isotonic step reshapes the raw sigmoid into a well-calibrated
probability. (~0.73 AUC is in line with published Framingham benchmarks; note
ROC-AUC is rank-invariant to monotonic calibration, so it's identical before
and after — calibration only reshapes the probabilities used for the bands.)

**No separate backend deployment required.** Both the LR weights/scaler stats
*and* the isotonic calibration knots are exported as plain numbers into
`backend/models/model_meta.json` **and** `frontend/assets/model.js`. The
backend (`model_service.py`) and the browser (`assets/app.js`) run the
identical three-step arithmetic — standardize → LR logit → sigmoid → isotonic
lookup — so the frontend reproduces the backend's score byte-for-byte with the
API offline. (Verified: several test profiles score identically, including a
100% match on a high-risk case, via both paths.) Only fall back to running the
FastAPI backend if you want persistent multi-user history logging
(`/api/log`, `/api/history`) — scoring itself needs no server.

Risk categories use clinically meaningful absolute-risk bands:
**LOW < 10% · MODERATE 10–20% · HIGH ≥ 20%.**

Design choices carried over from the spec: screening from **age 30**, **Asian-Indian
cutoffs** (BMI ≥ 23, waist, etc.), and `prior_cvd_event` as a **routing flag** — a
prior event bypasses primary scoring and routes to a secondary-prevention message.

---

## Quick start

### Option A — one command (Windows PowerShell)
```powershell
cd cardiac
./run.ps1        # installs deps, trains if needed, serves at http://127.0.0.1:8077
```

### Option B — manual
```bash
# 1. Train (downloads the dataset, writes artifacts) — optional, artifacts are included
python -m pip install -r training/requirements.txt
python training/train.py

# 2. Serve the API + web app
python -m pip install -r backend/requirements.txt
python -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8077
```

Then open **http://127.0.0.1:8077** — it opens on the landing page; click
"Start assessment" to reach the tool.

> Offline demo: you can also just open `frontend/index.html` (or jump straight
> to `frontend/app.html`) directly in a browser, no server needed — it detects
> the missing API and scores using the embedded model. (Persistent history
> logging needs the backend.)

---

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET`  | `/api/meta` | model card: metrics, features, risk bands |
| `POST` | `/api/predict` | risk score + drivers + Ayurvedic suggestions |
| `POST` | `/api/log` | save a user's profile snapshot |
| `GET`  | `/api/history/{user_id}` | that user's saved snapshots (trend) |

```bash
curl -X POST http://127.0.0.1:8077/api/predict -H "Content-Type: application/json" -d '{
  "age":58,"male":1,"BMI":29.5,"sysBP":165,"diaBP":98,"heartRate":92,
  "currentSmoker":1,"cigsPerDay":20,"diabetes":1,"prevalentHyp":1,"BPMeds":1,
  "totChol":260,"glucose":180,
  "lifestyle":{"sleep_hours":5,"stress_level":"high","phys_activity":"sedentary"}
}'
```

---

## The platform (frontend)

Two pages:

- **`index.html` — landing page.** Explains what the platform is and how it
  works: a 5-step walkthrough (log your profile → ML risk score → ranked risk
  drivers → matched Ayurvedic guidance → track your trend), the model's
  three-filter methodology (INTERHEART evidence → Asian-Indian applicability →
  field-collectability), key stats (ROC-AUC, dataset size, offline capability),
  and a preview of the Ayurvedic mapping. Ends with a CTA into the tool.
- **`app.html` — the tool.** Clean, responsive, light/dark UI with an animated
  risk gauge.
  - Sectioned form: demographics, body measurements (auto-BMI), vitals,
    behaviour/history, optional lab values, and an optional **lifestyle log**
    (sleep, stress, activity, diet, alcohol) that tailors the advice.
  - Results: risk gauge + category, ranked **risk-driver bars**, Asian-Indian
    **cutoff flags**, and **Ayurvedic guidance cards** (herbs with botanical
    name, traditional use, and an honest evidence note; plus diet, lifestyle
    and yoga/pranayama chips).
  - **Health log**: save snapshots under a personal ID and view your trend
    over time for tailored follow-up.

**Design system:** a teal + indigo duotone (`--teal`/`--indigo` in
`assets/styles.css`), with amber/red/green reserved strictly for the
functional risk bands (LOW/MODERATE/HIGH) rather than decoration. Both pages
adapt to the system/user light or dark theme via the ◐ toggle.

---

## ⚠️ Disclaimer

This is an **educational screening aid, not a medical diagnosis**. The Ayurvedic
suggestions are complementary and traditional in nature; several herbs interact
with cardiac, blood-pressure or blood-sugar medications. **Do not start, stop or
change any medication or herb without consulting a qualified physician or
registered Ayurvedic practitioner.** Any model trained on a non-Indian cohort
(as here) should be **recalibrated on local data** before real-world deployment.

## References
- Yusuf S, et al. INTERHEART. *Lancet* 2004;364:937–952.
- Joshi P, et al. INTERHEART South Asian. *JAMA* 2007.
- McGorrian C, et al. INTERHEART Modifiable Risk Score. *Eur Heart J* 2011.
- Misra A, et al. Consensus statement for Asian Indians. *JAPI* 2009;57:163–170.
- WHO/ISH cardiovascular risk prediction charts (non-laboratory versions).
- Framingham Heart Study cohort (public dataset).
