"""
Single source of truth for the CardioSuraksha model features.

The parameter design follows the project's screening-parameter specification
(INTERHEART-derived, Asian-Indian cutoffs per Misra 2009). The publicly
available Framingham Heart Study cohort is used for training because its columns
map almost 1:1 onto the specified Tier-1 / Tier-1.5 / Tier-2 parameters and it
carries the exact 10-year-CHD outcome label the spec names.

Mapping (spec parameter  ->  Framingham column):
    age                 -> age
    sex                 -> male            (1 = male, 0 = female)
    bmi                 -> BMI
    systolic_bp         -> sysBP
    diastolic_bp        -> diaBP
    resting_hr          -> heartRate
    tobacco_status      -> currentSmoker   (0/1)
    tobacco_qty         -> cigsPerDay
    diabetes_known      -> diabetes
    hypertension_known  -> prevalentHyp
    on_bp_meds          -> BPMeds
    prior_cvd_event     -> prevalentStroke (routing flag, NOT a model feature)
    total_cholesterol   -> totChol         (Tier-2 optional refinement)
    glucose             -> glucose         (Tier-1.5 optional refinement)

Parameters in the spec that are absent from the Framingham cohort
(waist circumference, physical activity, diet, alcohol, family history,
psychosocial stress, HbA1c, HDL) are still collected by the platform and drive
the Ayurvedic / lifestyle insight engine, but are not fed to the trained
classifier. This mirrors the spec's own tiered, field-collectable philosophy.
"""

# The label column in the Framingham CSV.
TARGET = "TenYearCHD"

# Routing flag: anyone with a prior event bypasses primary-screening scoring.
ROUTING_FLAG = "prevalentStroke"

# Model features, in a fixed order. Each entry is the raw Framingham column name.
# Order matters: the exported coefficient vector is aligned to this list.
FEATURES = [
    "age",
    "male",
    "BMI",
    "sysBP",
    "diaBP",
    "heartRate",
    "currentSmoker",
    "cigsPerDay",
    "diabetes",
    "prevalentHyp",
    "BPMeds",
    "totChol",
    "glucose",
]

# Human-facing labels (used in explanations and the UI) keyed by raw column.
FEATURE_LABELS = {
    "age": "Age",
    "male": "Sex (male)",
    "BMI": "Body-mass index",
    "sysBP": "Systolic blood pressure",
    "diaBP": "Diastolic blood pressure",
    "heartRate": "Resting heart rate",
    "currentSmoker": "Current smoker",
    "cigsPerDay": "Cigarettes per day",
    "diabetes": "Diabetes",
    "prevalentHyp": "Diagnosed hypertension",
    "BPMeds": "On blood-pressure medication",
    "totChol": "Total cholesterol",
    "glucose": "Blood glucose",
}

# Which risk "driver" bucket each feature belongs to. These keys are the join
# key into the Ayurvedic knowledge base (see backend/ayurveda.py).
FEATURE_DRIVER = {
    "age": "age",
    "male": "sex",
    "BMI": "adiposity",
    "sysBP": "blood_pressure",
    "diaBP": "blood_pressure",
    "heartRate": "heart_rate",
    "currentSmoker": "tobacco",
    "cigsPerDay": "tobacco",
    "diabetes": "glycemic",
    "prevalentHyp": "blood_pressure",
    "BPMeds": "blood_pressure",
    "totChol": "cholesterol",
    "glucose": "glycemic",
}

# Asian-Indian-specific "elevated" cutoffs (Misra 2009 / spec §3), used for the
# banded flags shown to the user. Not all are used by the classifier directly.
CUTOFFS = {
    "age": 30,          # screen from 30, not 40 (earlier South-Asian onset)
    "BMI": 23,          # overweight >= 23 (Asian Indian)
    "sysBP": 130,       # elevated
    "diaBP": 90,
    "heartRate": 90,
    "totChol": 200,     # mg/dL
    "glucose": 126,     # fasting-equivalent flag
}

# Plausibility ranges for hard input validation (spec §6).
PLAUSIBILITY = {
    "age": (18, 100),
    "sysBP": (70, 260),
    "diaBP": (40, 160),
    "BMI": (12, 60),
    "heartRate": (30, 200),
    "cigsPerDay": (0, 90),
    "totChol": (80, 600),
    "glucose": (40, 500),
}
