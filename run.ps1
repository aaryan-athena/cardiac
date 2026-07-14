# CardioSuraksha - one-shot launcher (Windows PowerShell)
# 1) installs backend deps  2) trains the model if artifacts are missing  3) serves the app
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "==> Installing dependencies..." -ForegroundColor Cyan
python -m pip install --quiet -r backend/requirements.txt

if (-not (Test-Path "backend/models/model_meta.json")) {
    Write-Host "==> No trained model found - running the training pipeline..." -ForegroundColor Cyan
    python training/train.py
}

Write-Host "==> Starting CardioSuraksha at http://127.0.0.1:8077 (landing page)" -ForegroundColor Green
python -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8077
