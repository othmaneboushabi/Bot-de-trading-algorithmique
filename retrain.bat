@echo off
chcp 65001 > nul
title omBootAI v3.0 — Retraining Mensuel

cd /d "C:\Users\othma\OneDrive\Desktop\New folder\BOOT"

call venv\Scripts\activate.bat

echo.
echo ============================================================
echo    omBootAI v3.0 — Retraining Mensuel
echo    A lancer le 1er de chaque mois
echo    %date% %time%
echo ============================================================
echo.

python src/adaptive_learning.py

echo.
echo Retraining termine — %date% %time%
pause