# ============================================================
# omBootAI v3.0 — News Calendar Filter
# Filtre les evenements macro High Impact NASDAQ
# 3 etats : NORMAL / PRE_NEWS / POST_NEWS
# Othmane Boushabi - 2026
# ============================================================

import pandas as pd
import numpy as np
import os
import logging
from datetime import datetime, timedelta

os.makedirs("data/calendar", exist_ok=True)
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)
log = logging.getLogger("omBootAI.news")

CALENDAR_PATH = "data/calendar/news_events.csv"

# ============================================================
# CALENDRIER HISTORIQUE MANUEL 2018-2026
# Evenements High Impact pour le NASDAQ
# Format : date, heure UTC, type, impact
# ============================================================

# FOMC Meeting Dates (Federal Reserve Interest Rate Decision)
FOMC_DATES = [
    # 2018
    "2018-01-31", "2018-03-21", "2018-05-02", "2018-06-13",
    "2018-08-01", "2018-09-26", "2018-11-08", "2018-12-19",
    # 2019
    "2019-01-30", "2019-03-20", "2019-05-01", "2019-06-19",
    "2019-07-31", "2019-09-18", "2019-10-30", "2019-12-11",
    # 2020
    "2020-01-29", "2020-03-03", "2020-03-15", "2020-04-29",
    "2020-06-10", "2020-07-29", "2020-09-16", "2020-11-05",
    "2020-12-16",
    # 2021
    "2021-01-27", "2021-03-17", "2021-04-28", "2021-06-16",
    "2021-07-28", "2021-09-22", "2021-11-03", "2021-12-15",
    # 2022
    "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15",
    "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
    # 2023
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14",
    "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
    # 2024
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12",
    "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    # 2025
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18",
    "2025-07-30", "2025-09-17", "2025-11-05", "2025-12-17",
    # 2026
    "2026-01-28", "2026-03-18", "2026-05-06",
]
FOMC_HOUR_UTC = 18  # 14h00 ET = 18h00 UTC

# CPI Release Dates (Consumer Price Index)
CPI_DATES = [
    # 2022
    "2022-01-12", "2022-02-10", "2022-03-10", "2022-04-12",
    "2022-05-11", "2022-06-10", "2022-07-13", "2022-08-10",
    "2022-09-13", "2022-10-13", "2022-11-10", "2022-12-13",
    # 2023
    "2023-01-12", "2023-02-14", "2023-03-14", "2023-04-12",
    "2023-05-10", "2023-06-13", "2023-07-12", "2023-08-10",
    "2023-09-13", "2023-10-12", "2023-11-14", "2023-12-12",
    # 2024
    "2024-01-11", "2024-02-13", "2024-03-12", "2024-04-10",
    "2024-05-15", "2024-06-12", "2024-07-11", "2024-08-14",
    "2024-09-11", "2024-10-10", "2024-11-13", "2024-12-11",
    # 2025
    "2025-01-15", "2025-02-12", "2025-03-12", "2025-04-10",
    "2025-05-13", "2025-06-11", "2025-07-15", "2025-08-12",
    "2025-09-10", "2025-10-15", "2025-11-12", "2025-12-10",
    # 2026
    "2026-01-14", "2026-02-11", "2026-03-11", "2026-04-09",
]
CPI_HOUR_UTC = 12  # 8h30 ET = 12h30 UTC

# NFP Release Dates (Non-Farm Payrolls - premier vendredi du mois)
NFP_DATES = [
    # 2022
    "2022-01-07", "2022-02-04", "2022-03-04", "2022-04-01",
    "2022-05-06", "2022-06-03", "2022-07-08", "2022-08-05",
    "2022-09-02", "2022-10-07", "2022-11-04", "2022-12-02",
    # 2023
    "2023-01-06", "2023-02-03", "2023-03-10", "2023-04-07",
    "2023-05-05", "2023-06-02", "2023-07-07", "2023-08-04",
    "2023-09-01", "2023-10-06", "2023-11-03", "2023-12-08",
    # 2024
    "2024-01-05", "2024-02-02", "2024-03-08", "2024-04-05",
    "2024-05-03", "2024-06-07", "2024-07-05", "2024-08-02",
    "2024-09-06", "2024-10-04", "2024-11-01", "2024-12-06",
    # 2025
    "2025-01-10", "2025-02-07", "2025-03-07", "2025-04-04",
    "2025-05-02", "2025-06-06", "2025-07-03", "2025-08-01",
    "2025-09-05", "2025-10-03", "2025-11-07", "2025-12-05",
    # 2026
    "2026-01-09", "2026-02-06", "2026-03-06", "2026-04-03",
]
NFP_HOUR_UTC = 12  # 8h30 ET = 12h30 UTC

# GDP Release (trimestriel)
GDP_DATES = [
    "2022-01-27", "2022-04-28", "2022-07-28", "2022-10-27",
    "2023-01-26", "2023-04-27", "2023-07-27", "2023-10-26",
    "2024-01-25", "2024-04-25", "2024-07-25", "2024-10-30",
    "2025-01-30", "2025-04-30", "2025-07-30", "2025-10-29",
    "2026-01-29", "2026-04-29",
]
GDP_HOUR_UTC = 12

# PCE (Fed favorite inflation indicator)
PCE_DATES = [
    "2022-01-28", "2022-02-25", "2022-03-31", "2022-04-29",
    "2022-05-27", "2022-06-30", "2022-07-29", "2022-08-26",
    "2022-09-30", "2022-10-28", "2022-11-30", "2022-12-23",
    "2023-01-27", "2023-02-24", "2023-03-31", "2023-04-28",
    "2023-05-26", "2023-06-30", "2023-07-28", "2023-08-31",
    "2023-09-29", "2023-10-27", "2023-11-30", "2023-12-22",
    "2024-01-26", "2024-02-29", "2024-03-29", "2024-04-26",
    "2024-05-31", "2024-06-28", "2024-07-26", "2024-08-30",
    "2024-09-27", "2024-10-31", "2024-11-27", "2024-12-20",
    "2025-01-31", "2025-02-28", "2025-03-28", "2025-04-30",
    "2025-05-30", "2025-06-27",
]
PCE_HOUR_UTC = 12


# ============================================================
# CONSTRUCTION DU CALENDRIER
# ============================================================
def build_calendar():
    log.info("Construction du calendrier economique...")

    events = []

    for date_str in FOMC_DATES:
        events.append({
            'datetime': pd.Timestamp(f"{date_str} {FOMC_HOUR_UTC:02d}:00:00"),
            'type':     'FOMC',
            'impact':   'HIGH',
            'pre_min':  60,   # 60 min avant
            'post_min': 30,   # 30 min apres
        })

    for date_str in CPI_DATES:
        events.append({
            'datetime': pd.Timestamp(f"{date_str} {CPI_HOUR_UTC:02d}:30:00"),
            'type':     'CPI',
            'impact':   'HIGH',
            'pre_min':  30,
            'post_min': 20,
        })

    for date_str in NFP_DATES:
        events.append({
            'datetime': pd.Timestamp(f"{date_str} {NFP_HOUR_UTC:02d}:30:00"),
            'type':     'NFP',
            'impact':   'HIGH',
            'pre_min':  30,
            'post_min': 20,
        })

    for date_str in GDP_DATES:
        events.append({
            'datetime': pd.Timestamp(f"{date_str} {GDP_HOUR_UTC:02d}:30:00"),
            'type':     'GDP',
            'impact':   'MEDIUM',
            'pre_min':  20,
            'post_min': 15,
        })

    for date_str in PCE_DATES:
        events.append({
            'datetime': pd.Timestamp(f"{date_str} {PCE_HOUR_UTC:02d}:30:00"),
            'type':     'PCE',
            'impact':   'HIGH',
            'pre_min':  20,
            'post_min': 15,
        })

    df_cal = pd.DataFrame(events)
    df_cal = df_cal.sort_values('datetime').reset_index(drop=True)

    df_cal.to_csv(CALENDAR_PATH, index=False)
    log.info(f"Calendrier : {len(df_cal)} evenements -> {CALENDAR_PATH}")

    by_type = df_cal.groupby('type').size()
    for t, c in by_type.items():
        log.info(f"  {t:<8} : {c} evenements")

    return df_cal


# ============================================================
# APPLICATION SUR LE DATASET
# 3 etats : 0=NORMAL, 1=PRE_NEWS, 2=POST_NEWS
# ============================================================
def apply_news_filter(df_features, df_cal):
    log.info("Application du filtre news sur le dataset...")

    n = len(df_features)
    news_state   = np.zeros(n, dtype=int)
    news_type    = np.array(['NORMAL'] * n, dtype=object)
    news_minutes = np.full(n, 999, dtype=int)

    idx = df_features.index

    for _, event in df_cal.iterrows():
        evt_time = event['datetime']
        pre_min  = event['pre_min']
        post_min = event['post_min']
        evt_type = event['type']

        pre_start = evt_time - pd.Timedelta(minutes=pre_min)
        post_end  = evt_time + pd.Timedelta(minutes=post_min)

        # PRE_NEWS
        pre_mask = (idx >= pre_start) & (idx < evt_time)
        if pre_mask.any():
            news_state[pre_mask]   = 1
            news_type[pre_mask]    = f'PRE_{evt_type}'
            mins = np.abs((idx[pre_mask] - evt_time).total_seconds().values / 60).astype(int)
            news_minutes[pre_mask] = mins

        # POST_NEWS
        post_mask = (idx >= evt_time) & (idx < post_end)
        if post_mask.any():
            news_state[post_mask]   = 2
            news_type[post_mask]    = f'POST_{evt_type}'
            mins = ((idx[post_mask] - evt_time).total_seconds().values / 60).astype(int)
            news_minutes[post_mask] = mins

    df_features['news_state']      = news_state
    df_features['news_type']       = news_type
    df_features['news_minutes_to'] = news_minutes

    state_dist  = pd.Series(news_state).value_counts()
    normal_pct  = state_dist.get(0, 0) / n * 100
    pre_pct     = state_dist.get(1, 0) / n * 100
    post_pct    = state_dist.get(2, 0) / n * 100

    log.info(f"Distribution des etats :")
    log.info(f"  NORMAL    : {state_dist.get(0,0):>6} bougies ({normal_pct:.1f}%)")
    log.info(f"  PRE_NEWS  : {state_dist.get(1,0):>6} bougies ({pre_pct:.1f}%)")
    log.info(f"  POST_NEWS : {state_dist.get(2,0):>6} bougies ({post_pct:.1f}%)")

    return df_features


# ============================================================
# ANALYSE IMPACT DES NEWS SUR LE WR
# ============================================================
def analyze_news_impact(df_features):
    log.info("\nAnalyse impact des news sur le WR :")

    for regime in ['BULLISH', 'BEARISH', 'RANGE', 'EXPLOSION']:
        target_col = f"target_{regime.lower()}"
        if target_col not in df_features.columns:
            continue

        df_r = df_features[df_features['regime'] == regime].copy()
        df_r = df_r[df_r[target_col].notna()]

        if len(df_r) < 10:
            continue

        log.info(f"\n  [{regime}]")
        for state, label in [(0, 'NORMAL'), (1, 'PRE_NEWS'), (2, 'POST_NEWS')]:
            mask = df_r['news_state'] == state
            n    = mask.sum()
            if n < 5:
                continue
            wr = df_r[mask][target_col].mean() * 100
            log.info(f"    {label:<12} : {wr:.1f}% WR | {n} trades")


# ============================================================
# INTEGRATION DANS LES FEATURES
# ============================================================
def integrate_into_features():
    log.info("=" * 60)
    log.info("   omBootAI v3.0 — News Calendar Integration")
    log.info("=" * 60)

    # 1. Construire le calendrier
    df_cal = build_calendar()

    # 2. Charger les features
    features_path = "data/raw/nasdaq_features_v2.csv"
    if not os.path.exists(features_path):
        log.error(f"Fichier manquant : {features_path}")
        return None

    log.info("Chargement des features...")
    df = pd.read_csv(features_path, index_col='time', parse_dates=True)
    log.info(f"Total : {len(df)} lignes")

    # 3. Appliquer le filtre
    df = apply_news_filter(df, df_cal)

    # 4. Analyser l'impact
    analyze_news_impact(df)

    # 5. Sauvegarder
    df.to_csv(features_path)
    log.info(f"\nFeatures mises a jour -> {features_path}")
    log.info("3 nouvelles colonnes : news_state, news_type, news_minutes_to")

    return df


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    df = integrate_into_features()

    if df is not None:
        log.info("\n" + "=" * 60)
        log.info("   Prochaine etape :")
        log.info("   Modifier backtest.py pour utiliser news_state")
        log.info("   Dans run_backtest_period : skip si news_state == 1")
        log.info("   Activer EXPLOSION si news_state == 2")
        log.info("=" * 60)