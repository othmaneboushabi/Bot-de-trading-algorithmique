@echo off
chcp 65001 > nul
title omBootAI v3.0 — Demarrage

echo.
echo ============================================================
echo    omBootAI v3.0 — Demarrage automatique
echo    %date% %time%
echo ============================================================
echo.

cd /d "C:\Users\othma\OneDrive\Desktop\New folder\BOOT"

call venv\Scripts\activate.bat

echo [1/5] Mise a jour des donnees...
python src/update_today.py
if %errorlevel% neq 0 (
    echo ERREUR update_today.py — arret
    pause
    exit /b 1
)

echo.
echo [2/5] Feature engineering...
python src/features.py
if %errorlevel% neq 0 (
    echo ERREUR features.py — arret
    pause
    exit /b 1
)

echo.
echo [3/5] Features sequentielles...
python src/features_sequence.py
if %errorlevel% neq 0 (
    echo ERREUR features_sequence.py — arret
    pause
    exit /b 1
)

echo.
echo [4/5] Filtre news macro...
python src/news_calendar.py
if %errorlevel% neq 0 (
    echo ERREUR news_calendar.py — arret
    pause
    exit /b 1
)

echo.
echo [5/5] Lancement du trader...
echo.
echo ============================================================
echo    Bot demarre — Ctrl+C pour arreter
echo ============================================================
echo.

python src/trader.py

echo.
echo ============================================================
echo    Bot arrete — %date% %time%
echo ============================================================
pause