@echo off
chcp 65001 > nul
title omBootAI v3.0 — Rapport

cd /d "C:\Users\othma\OneDrive\Desktop\New folder\BOOT"

call venv\Scripts\activate.bat

python src/rapport.py

pause