# ============================================================
# omBootAI v3.0 — Mise a jour bougies du jour
# Telecharge les bougies M5 depuis MT5 et met a jour le dataset
# A lancer chaque matin avant de demarrer trader.py
# ============================================================

import MetaTrader5 as mt5
import pandas as pd
import os
import sys
import logging
from datetime import datetime
import pytz

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger("omBootAI.update")

# ============================================================
# CONFIGURATION
# ============================================================
MT5_LOGIN    = 1301426557     # Compte de donnees historiques
MT5_PASSWORD = "Othmane123@"
MT5_SERVER   = "XMGlobal-MT5 6"
SYMBOL       = "US100Cash"    # Sans # pour le compte de donnees
TIMEFRAME    = mt5.TIMEFRAME_M5

RAW_PATH = "data/raw/nasdaq_combined_full.csv"

# NASDAQ ouvert Lu-Ve 13h30-20h00 UTC
MARKET_OPEN_HOUR  = 13
MARKET_OPEN_MIN   = 30
MARKET_CLOSE_HOUR = 20
MARKET_CLOSE_MIN  = 0


# ============================================================
# VERIFIER SI LE MARCHE EST OUVERT
# ============================================================
def check_market_open():
    utc = pytz.utc
    now = datetime.now(utc)
    day = now.weekday()   # 0=Lundi ... 4=Vendredi, 5=Sam, 6=Dim

    if day >= 5:
        log.warning(f"Marche FERME — {now.strftime('%A')} (weekend)")
        return False

    open_mins  = MARKET_OPEN_HOUR  * 60 + MARKET_OPEN_MIN
    close_mins = MARKET_CLOSE_HOUR * 60 + MARKET_CLOSE_MIN
    now_mins   = now.hour * 60 + now.minute

    if now_mins < open_mins or now_mins >= close_mins:
        log.info(f"Marche FERME — {now.strftime('%H:%M')} UTC "
                 f"(ouvert 13h30-20h00 UTC)")
        return False

    log.info(f"Marche OUVERT — {now.strftime('%H:%M')} UTC")
    return True


# ============================================================
# CONNEXION MT5
# ============================================================
def connect():
    mt5.initialize()
    if not mt5.login(MT5_LOGIN, MT5_PASSWORD, MT5_SERVER):
        log.error(f"Login echoue : {mt5.last_error()}")
        return False
    info = mt5.account_info()
    log.info(f"Connecte : {info.login} | {info.server}")
    return True


# ============================================================
# TELECHARGER BOUGIES RECENTES
# ============================================================
def download_recent():
    """
    Telecharge les 1500 dernieres bougies M5 (~5 jours).
    Assure qu'on capture toutes les bougies depuis le dernier update.
    """
    rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, 1500)
    if rates is None:
        log.error(f"Erreur telechargement : {mt5.last_error()}")
        return None

    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True)
    df.rename(columns={
        'open':        'Open',
        'high':        'High',
        'low':         'Low',
        'close':       'Close',
        'tick_volume': 'Volume'
    }, inplace=True)
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]

    log.info(f"Bougies telecharge : {len(df)}")
    log.info(f"Periode            : {df.index[0]} -> {df.index[-1]}")
    return df


# ============================================================
# FUSIONNER AVEC DATASET EXISTANT
# ============================================================
def merge_and_save(df_new):
    if not os.path.exists(RAW_PATH):
        log.error(f"Dataset existant introuvable : {RAW_PATH}")
        return 0

    log.info(f"Chargement dataset : {RAW_PATH}")
    df_old = pd.read_csv(RAW_PATH, index_col='time', parse_dates=True)
    log.info(f"Dataset existant   : {len(df_old)} bougies | jusqu'au {df_old.index[-1]}")

    # Fusion et deduplication
    df_merged = pd.concat([df_old, df_new])
    df_merged = df_merged[~df_merged.index.duplicated(keep='last')]
    df_merged.sort_index(inplace=True)

    nouvelles = len(df_merged) - len(df_old)
    log.info(f"Nouvelles bougies  : {nouvelles}")
    log.info(f"Dataset final      : {len(df_merged)} bougies | jusqu'au {df_merged.index[-1]}")

    df_merged.to_csv(RAW_PATH)
    log.info(f"Sauvegarde         -> {RAW_PATH}")
    return nouvelles


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    utc = pytz.utc
    now = datetime.now(utc)
    log.info("=" * 55)
    log.info("   omBootAI v3.0 — Mise a jour dataset")
    log.info(f"   {now.strftime('%A %d/%m/%Y %H:%M')} UTC")
    log.info("=" * 55)

    # Connexion MT5
    if not connect():
        sys.exit(1)

    # Telecharger bougies
    df_new = download_recent()
    if df_new is None:
        mt5.shutdown()
        sys.exit(1)

    mt5.shutdown()

    # Fusionner et sauvegarder
    nouvelles = merge_and_save(df_new)

    if nouvelles == 0:
        log.info("\nDataset deja a jour — aucune nouvelle bougie")
    else:
        log.info(f"\n✅ {nouvelles} bougies ajoutees")

    # Instructions suivantes
    log.info("\n" + "=" * 55)
    log.info("   Prochaines etapes :")
    log.info("   python src/features.py")
    log.info("   python src/features_sequence.py")
    log.info("   python src/news_calendar.py")
    log.info("   python src/trader.py")
    log.info("=" * 55)