# ============================================================
# omBootAI v3.0 — Sequence Features pour XGBoost
# Resumes statistiques des 50 dernieres bougies
# Remplace le LSTM par des features temporelles robustes
# Othmane Boushabi - 2026
# ============================================================

import pandas as pd
import numpy as np
import os
import logging
from datetime import date

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(f"logs/features_seq_{date.today()}.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger("omBootAI.features_seq")

FEATURES_PATH = "data/raw/nasdaq_features.csv"
OUTPUT_PATH   = "data/raw/nasdaq_features_v2.csv"
SEQ_LEN       = 50  # 50 bougies = ~4h de contexte


# ============================================================
# 1. MOMENTUM SEQUENTIEL
# Direction et force du mouvement sur la fenetre
# ============================================================
def add_sequential_momentum(df, n=SEQ_LEN):
    log.info("Calcul momentum sequentiel...")

    close = df['Close']

    # Slope lineaire de la close sur n bougies
    # Positive = montee, Negative = descente
    def rolling_slope(series, window):
        slopes = []
        arr = series.values
        for i in range(len(arr)):
            if i < window - 1:
                slopes.append(np.nan)
            else:
                y = arr[i - window + 1: i + 1]
                x = np.arange(window)
                slope = np.polyfit(x, y, 1)[0]
                slopes.append(slope / (arr[i] + 1e-10))  # normalise par le prix
        return pd.Series(slopes, index=series.index)

    # Slope sur 50 bougies (contexte long)
    df['seq_slope_50']  = rolling_slope(close, 50)
    # Slope sur 20 bougies (contexte moyen)
    df['seq_slope_20']  = rolling_slope(close, 20)
    # Slope sur 10 bougies (contexte court)
    df['seq_slope_10']  = rolling_slope(close, 10)

    # Acceleration : difference des slopes (acceleration du mouvement)
    df['seq_acceleration'] = df['seq_slope_10'] - df['seq_slope_20']

    # Ratio de momentum : est-ce que le mouvement accelere ou decelere ?
    df['seq_momentum_ratio'] = df['seq_slope_10'] / (df['seq_slope_50'].abs() + 1e-10)

    return df


# ============================================================
# 2. VOLATILITE SEQUENTIELLE
# Etat du marche : calme, normal, agite, explosif
# ============================================================
def add_sequential_volatility(df, n=SEQ_LEN):
    log.info("Calcul volatilite sequentielle...")

    returns = df['Close'].pct_change()

    # Volatilite realisee sur n bougies
    df['seq_vol_realized'] = returns.rolling(n).std()

    # Ratio volatilite actuelle / volatilite longue
    # > 1.5 = explosion, < 0.5 = squeeze
    vol_long = returns.rolling(200).std()
    df['seq_vol_ratio'] = df['seq_vol_realized'] / (vol_long + 1e-10)

    # Max drawdown sur n bougies
    def rolling_max_dd(series, window):
        result = []
        arr = series.values
        for i in range(len(arr)):
            if i < window - 1:
                result.append(np.nan)
            else:
                window_data = arr[i - window + 1: i + 1]
                peak = np.maximum.accumulate(window_data)
                dd   = (window_data - peak) / (peak + 1e-10)
                result.append(dd.min())
        return pd.Series(result, index=series.index)

    df['seq_max_drawdown'] = rolling_max_dd(df['Close'], n)

    # Range normalise sur n bougies
    high_n = df['High'].rolling(n).max()
    low_n  = df['Low'].rolling(n).min()
    df['seq_range_n']    = (high_n - low_n) / (df['Close'] + 1e-10)

    # Position dans le range n bougies (0 = bas, 1 = haut)
    df['seq_pos_in_range_n'] = (df['Close'] - low_n) / (high_n - low_n + 1e-10)

    return df


# ============================================================
# 3. SENTIMENT SEQUENTIEL
# Ratio bulls/bears sur la fenetre
# ============================================================
def add_sequential_sentiment(df, n=SEQ_LEN):
    log.info("Calcul sentiment sequentiel...")

    is_bull = (df['Close'] > df['Open']).astype(float)

    # Ratio bougies haussières sur n bougies (0 = full bear, 1 = full bull)
    df['seq_bull_ratio'] = is_bull.rolling(n).mean()
    df['seq_bear_ratio'] = 1 - df['seq_bull_ratio']

    # Dominance : est-ce les bulls ou les bears qui controlent ?
    df['seq_sentiment'] = df['seq_bull_ratio'] - 0.5  # positif = bull, negatif = bear

    # Streak : combien de bougies consecutives dans la meme direction ?
    def consecutive_streak(series):
        streaks = []
        count = 0
        prev  = None
        for val in series:
            if val == prev:
                count += 1
            else:
                count = 1
                prev  = val
            streaks.append(count if val == 1 else -count)
        return pd.Series(streaks, index=series.index)

    df['seq_streak'] = consecutive_streak(is_bull)

    # Volume sentiment : est-ce que le volume confirme la direction ?
    bull_vol = (df['Volume'] * is_bull).rolling(n).sum()
    bear_vol = (df['Volume'] * (1 - is_bull)).rolling(n).sum()
    df['seq_vol_sentiment'] = (bull_vol - bear_vol) / (bull_vol + bear_vol + 1e-10)

    return df


# ============================================================
# 4. STRUCTURE DE MARCHE SEQUENTIELLE
# Support, resistance, zones de liquidite
# ============================================================
def add_sequential_structure(df, n=SEQ_LEN):
    log.info("Calcul structure sequentielle...")

    # Distance aux extremes recents (support/resistance naturels)
    high_n = df['High'].rolling(n).max()
    low_n  = df['Low'].rolling(n).min()

    df['seq_dist_to_high'] = (high_n - df['Close']) / (df['Close'] + 1e-10)
    df['seq_dist_to_low']  = (df['Close'] - low_n)  / (df['Close'] + 1e-10)

    # Ratio : proche du haut ou du bas ?
    df['seq_high_low_ratio'] = df['seq_dist_to_low'] / (
        df['seq_dist_to_high'] + df['seq_dist_to_low'] + 1e-10
    )

    # Nombre de nouveaux highs/lows sur n bougies
    df['seq_new_highs'] = (
        df['High'] == df['High'].rolling(n).max()
    ).rolling(n).sum() / n

    df['seq_new_lows'] = (
        df['Low'] == df['Low'].rolling(n).min()
    ).rolling(n).sum() / n

    # RSI moyen sur n bougies (contexte RSI long)
    df['seq_rsi_mean']  = df['rsi_14'].rolling(n).mean()
    df['seq_rsi_std']   = df['rsi_14'].rolling(n).std()

    # ADX moyen sur n bougies (force de tendance moyenne)
    df['seq_adx_mean']  = df['adx'].rolling(n).mean()

    # Choppiness moyen (range vs tendance moyen)
    df['seq_chop_mean'] = df['choppiness'].rolling(n).mean()

    return df


# ============================================================
# 5. FEATURES DE REGIME SEQUENTIEL
# Combien de temps dans chaque regime sur n bougies ?
# ============================================================
def add_sequential_regime(df, n=SEQ_LEN):
    log.info("Calcul regime sequentiel...")

    # Proportion de temps dans chaque regime
    df['seq_pct_bullish']   = (df['regime'] == 'BULLISH').astype(float).rolling(n).mean()
    df['seq_pct_bearish']   = (df['regime'] == 'BEARISH').astype(float).rolling(n).mean()
    df['seq_pct_range']     = (df['regime'] == 'RANGE').astype(float).rolling(n).mean()
    df['seq_pct_explosion'] = (df['regime'] == 'EXPLOSION').astype(float).rolling(n).mean()

    # Stabilite du regime : est-ce que le regime a change recemment ?
    regime_code = df['regime_code'].astype(float)
    df['seq_regime_stability'] = 1 - (
        regime_code.diff().abs().rolling(n).sum() / n
    )

    # Regime dominant sur n bougies
    df['seq_dominant_regime'] = regime_code.rolling(n).mean()

    return df


# ============================================================
# 6. FEATURES DE VOLUME SEQUENTIEL
# Profil de volume sur la fenetre
# ============================================================
def add_sequential_volume(df, n=SEQ_LEN):
    log.info("Calcul volume sequentiel...")

    vol = df['Volume']

    # Volume moyen et ratio
    df['seq_vol_mean']  = vol.rolling(n).mean()
    df['seq_vol_trend'] = vol.rolling(n//2).mean() / (vol.rolling(n).mean() + 1e-10)

    # Pics de volume (spikes) sur n bougies
    vol_std  = vol.rolling(n).std()
    vol_mean = vol.rolling(n).mean()
    df['seq_vol_spikes'] = (
        (vol > vol_mean + 2 * vol_std).astype(float).rolling(n).sum() / n
    )

    # Correlation volume/prix sur n bougies
    def rolling_corr(s1, s2, window):
        return s1.rolling(window).corr(s2)

    df['seq_vol_price_corr'] = rolling_corr(
        df['Close'].pct_change(), vol.pct_change(), n
    )

    return df


# ============================================================
# PIPELINE COMPLET
# ============================================================
def build_sequence_features():
    log.info("=" * 60)
    log.info("   omBootAI v3.0 — Sequence Features")
    log.info(f"   Fenetre : {SEQ_LEN} bougies M5 (~4h)")
    log.info("=" * 60)

    # Charger features existantes
    log.info("Chargement des features existantes...")
    df = pd.read_csv(FEATURES_PATH, index_col='time', parse_dates=True)
    log.info(f"Features existantes : {len(df.columns)} colonnes")

    n_before = len(df.columns)

    # Ajouter toutes les features sequentielles
    df = add_sequential_momentum(df)
    df = add_sequential_volatility(df)
    df = add_sequential_sentiment(df)
    df = add_sequential_structure(df)
    df = add_sequential_regime(df)
    df = add_sequential_volume(df)

    # Nettoyage
    cols_to_check = [c for c in df.columns 
                 if not c.startswith('target_') 
                 and c != 'range_direction']
    df.dropna(subset=cols_to_check, inplace=True)

    n_after  = len(df.columns)
    n_new    = n_after - n_before

    log.info(f"Nouvelles features ajoutees : {n_new}")
    log.info(f"Total features             : {n_after}")
    log.info(f"Bougies restantes          : {len(df)}")

    # Sauvegarde
    df.to_csv(OUTPUT_PATH)
    log.info(f"Dataset sauvegarde -> {OUTPUT_PATH}")

    # Stats des nouvelles features
    new_cols = [c for c in df.columns if c.startswith('seq_')]
    log.info(f"\nFeatures sequentielles ({len(new_cols)}) :")
    for col in new_cols:
        log.info(f"  {col:<30} | mean: {df[col].mean():.4f} | std: {df[col].std():.4f}")

    log.info("=" * 60)
    log.info("Sequence Features terminées !")

    return df


if __name__ == "__main__":
    build_sequence_features()