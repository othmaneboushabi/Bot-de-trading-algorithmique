# ============================================================
# omBootAI v3.0 — Feature Engineering Final v4
# Bearish optimise + Range long terme + Confluence weighted
# Objectif : bot qui trade toutes conditions NASDAQ 2027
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
        logging.FileHandler(f"logs/features_{date.today()}.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger("omBootAI.features")

CLEAN_PATH = "data/raw/nasdaq_combined_full.csv"
FEATURES_PATH = "data/raw/nasdaq_features.csv"


def compute_rsi(series, period=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / (loss + 1e-10)
    return 100 - (100 / (1 + rs))


def compute_atr(df, period=14):
    hl  = df['High'] - df['Low']
    hc  = abs(df['High'] - df['Close'].shift(1))
    lc  = abs(df['Low']  - df['Close'].shift(1))
    tr  = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(period).mean()


# ============================================================
# 1. FEATURES TECHNIQUES
# ============================================================
def add_technical_features(df):
    df['ema_8']   = df['Close'].ewm(span=8).mean()
    df['ema_21']  = df['Close'].ewm(span=21).mean()
    df['ema_50']  = df['Close'].ewm(span=50).mean()
    df['ema_200'] = df['Close'].ewm(span=200).mean()

    df['ema_8_21_cross']   = df['ema_8']  - df['ema_21']
    df['ema_21_50_cross']  = df['ema_21'] - df['ema_50']
    df['ema_50_200_cross'] = df['ema_50'] - df['ema_200']

    df['ema_21_slope'] = df['ema_21'].diff(3) / (df['ema_21'].shift(3) + 1e-10)
    df['ema_50_slope'] = df['ema_50'].diff(5) / (df['ema_50'].shift(5) + 1e-10)

    df['rsi_7']     = compute_rsi(df['Close'], 7)
    df['rsi_14']    = compute_rsi(df['Close'], 14)
    df['rsi_21']    = compute_rsi(df['Close'], 21)
    df['rsi_slope'] = df['rsi_14'].diff(3)

    df['atr_7']     = compute_atr(df, 7)
    df['atr_14']    = compute_atr(df, 14)
    df['atr_50']    = compute_atr(df, 50)
    df['atr_ratio'] = df['atr_7'] / (df['atr_50'] + 1e-10)
    df['atr_pct']   = df['atr_14'] / (df['Close'] + 1e-10)

    df['bb_mid']     = df['Close'].rolling(20).mean()
    df['bb_std']     = df['Close'].rolling(20).std()
    df['bb_upper']   = df['bb_mid'] + 2 * df['bb_std']
    df['bb_lower']   = df['bb_mid'] - 2 * df['bb_std']
    df['bb_width']   = (df['bb_upper'] - df['bb_lower']) / (df['bb_mid'] + 1e-10)
    df['bb_pos']     = (df['Close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-10)
    df['bb_squeeze'] = (df['bb_width'] < df['bb_width'].rolling(50).mean() * 0.75).astype(int)

    exp1 = df['Close'].ewm(span=12).mean()
    exp2 = df['Close'].ewm(span=26).mean()
    df['macd']            = exp1 - exp2
    df['macd_signal']     = df['macd'].ewm(span=9).mean()
    df['macd_hist']       = df['macd'] - df['macd_signal']
    df['macd_hist_slope'] = df['macd_hist'].diff(2)

    df['momentum_5']  = df['Close'].pct_change(5)
    df['momentum_10'] = df['Close'].pct_change(10)
    df['momentum_20'] = df['Close'].pct_change(20)

    df['volatility_10'] = df['Close'].pct_change().rolling(10).std()
    df['volatility_20'] = df['Close'].pct_change().rolling(20).std()
    df['volatility_50'] = df['Close'].pct_change().rolling(50).std()

    df['vol_ratio_short_long'] = df['volatility_10'] / (df['volatility_50'] + 1e-10)

    # Macro regime
    df['macro_bull'] = (df['ema_200'].diff(20) > 0).astype(int)
    df['macro_bear'] = (df['ema_200'].diff(20) < 0).astype(int)

    return df


# ============================================================
# 2. FEATURES DE PRIX RELATIVES
# ============================================================
def add_price_features(df):
    log.info("Calcul features de prix relatives...")

    close = df['Close']
    high  = df['High']
    low   = df['Low']

    for n in [5, 10, 20, 50]:
        df[f'dist_high_{n}p'] = (high.rolling(n).max() - close) / (close + 1e-10)
        df[f'dist_low_{n}p']  = (close - low.rolling(n).min())  / (close + 1e-10)

    for n in [10, 20, 50]:
        h = high.rolling(n).max()
        l = low.rolling(n).min()
        df[f'range_pos_{n}'] = (close - l) / (h - l + 1e-10)

    for n in [3, 5, 10]:
        df[f'price_velocity_{n}'] = close.pct_change(n)

    # Bug fix : sans shift
    df['price_accel'] = df['price_velocity_3'] - df['price_velocity_5']

    body = abs(df['Close'] - df['Open'])
    df['body_vs_atr'] = body / (df['atr_14'] + 1e-10)

    df['consec_highs'] = (high > high.shift(1)).astype(int).rolling(5).sum()
    df['consec_lows']  = (low  < low.shift(1)).astype(int).rolling(5).sum()

    df['vol_atr_ratio'] = df['Volume'] / (df['atr_14'] * 100 + 1e-10)

    # Range long terme 80 bougies pour RANGE regime
    df['range_high_lt']   = high.rolling(80).max()
    df['range_low_lt']    = low.rolling(80).min()
    df['pos_in_range_lt'] = (close - df['range_low_lt']) / (
        df['range_high_lt'] - df['range_low_lt'] + 1e-10)

    return df


# ============================================================
# 3. ADX
# ============================================================
def add_adx(df, period=14):
    high  = df['High']
    low   = df['Low']
    close = df['Close']

    up_move   = high.diff()
    down_move = -low.diff()

    plus_dm  = np.where((up_move > down_move)   & (up_move > 0),   up_move,   0.0)
    minus_dm = np.where((down_move > up_move)   & (down_move > 0), down_move, 0.0)

    tr = pd.concat([
        high - low,
        abs(high - close.shift(1)),
        abs(low  - close.shift(1))
    ], axis=1).max(axis=1)

    atr_s    = tr.rolling(period).mean()
    plus_di  = 100 * pd.Series(plus_dm,  index=df.index).rolling(period).mean() / (atr_s + 1e-10)
    minus_di = 100 * pd.Series(minus_dm, index=df.index).rolling(period).mean() / (atr_s + 1e-10)

    dx  = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
    adx = dx.rolling(period).mean()

    df['adx']       = adx
    df['plus_di']   = plus_di
    df['minus_di']  = minus_di
    df['di_diff']   = plus_di - minus_di
    df['adx_slope'] = adx.diff(3)

    df['adx_strong']   = (adx > 25).astype(int)
    df['adx_weak']     = (adx < 20).astype(int)
    df['adx_moderate'] = ((adx >= 20) & (adx <= 25)).astype(int)

    return df


# ============================================================
# 4. CHOPPINESS INDEX
# ============================================================
def add_choppiness(df, period=14):
    atr_sum = (pd.concat([
        df['High'] - df['Low'],
        abs(df['High'] - df['Close'].shift(1)),
        abs(df['Low']  - df['Close'].shift(1))
    ], axis=1).max(axis=1)).rolling(period).sum()

    high_n  = df['High'].rolling(period).max()
    low_n   = df['Low'].rolling(period).min()
    range_n = high_n - low_n

    ci = 100 * np.log10(atr_sum / (range_n + 1e-10)) / np.log10(period)

    df['choppiness']    = ci
    df['chop_range']    = (ci > 61.8).astype(int)
    df['chop_trending'] = (ci < 38.2).astype(int)
    df['chop_moderate'] = ((ci >= 38.2) & (ci <= 61.8)).astype(int)

    return df


# ============================================================
# 5. DETECTION DU REGIME
# ============================================================
def add_regime(df):
    df['ema50_slope'] = df['ema_50'].diff(5) / (df['ema_50'].shift(5) + 1e-10)

    conditions = [
        (df['atr_ratio'] > 2.0) | (df['vol_ratio_short_long'] > 2.5),
        (df['adx'] > 22) & (df['choppiness'] < 61.8) &
        (df['ema50_slope'] > 0) & (df['di_diff'] > 0) &
        (df['ema_8_21_cross'] > 0),
        (df['adx'] > 22) & (df['choppiness'] < 61.8) &
        (df['ema50_slope'] < 0) & (df['di_diff'] < 0) &
        (df['ema_8_21_cross'] < 0),
        (df['adx'] < 22) | (df['choppiness'] > 61.8),
    ]
    choices = ['EXPLOSION', 'BULLISH', 'BEARISH', 'RANGE']
    df['regime'] = np.select(conditions, choices, default='RANGE')

    regime_map = {'BULLISH': 0, 'BEARISH': 1, 'RANGE': 2, 'EXPLOSION': 3}
    df['regime_code'] = df['regime'].map(regime_map)

    dist = df['regime'].value_counts()
    log.info("Distribution des regimes :")
    for r, c in dist.items():
        log.info(f"  {r:<12} : {c:>6} bougies ({c/len(df)*100:.1f}%)")

    return df


# ============================================================
# 6. TRANSITION DE REGIME (PASSE uniquement)
# ============================================================
def add_regime_transition(df, horizon=12):
    log.info(f"Calcul transitions de regime (horizon={horizon} bougies passes)...")

    past_regime = df['regime_code'].shift(horizon)
    df['regime_transition'] = (past_regime != df['regime_code']).astype(int)
    df['past_regime'] = past_regime

    def transition_type(row):
        curr = row['regime']
        past = row['past_regime']
        if pd.isna(past):
            return 0
        past_str = {0: 'BULLISH', 1: 'BEARISH', 2: 'RANGE', 3: 'EXPLOSION'}.get(int(past), 'RANGE')
        if past_str == 'RANGE'   and curr == 'BULLISH':  return 1
        if past_str == 'RANGE'   and curr == 'BEARISH':  return -1
        if past_str == 'BULLISH' and curr == 'RANGE':    return 2
        if past_str == 'BEARISH' and curr == 'RANGE':    return -2
        if past_str == 'BULLISH' and curr == 'BEARISH':  return 3
        if past_str == 'BEARISH' and curr == 'BULLISH':  return -3
        if curr == 'EXPLOSION':                          return 9
        return 0

    df['transition_type']    = df.apply(transition_type, axis=1)
    df['regime_change_rate'] = df['regime_code'].diff().abs().rolling(20).mean()

    def regime_streak(series):
        streaks, count = [], 1
        for i in range(len(series)):
            if i == 0:
                streaks.append(1)
            elif series.iloc[i] == series.iloc[i-1]:
                count += 1
                streaks.append(count)
            else:
                count = 1
                streaks.append(count)
        return pd.Series(streaks, index=series.index)

    df['regime_streak']   = regime_streak(df['regime'])
    df['transition_prob'] = df['regime_transition'].rolling(50).mean()
    df.drop(columns=['past_regime'], inplace=True)

    log.info(f"Transitions : {df['regime_transition'].sum()} | "
             f"Taux : {df['regime_transition'].mean()*100:.1f}%")
    return df


# ============================================================
# 7. FEATURES BOUGIES
# ============================================================
def add_candle_features(df):
    df['body']          = abs(df['Close'] - df['Open'])
    df['wick_up']       = df['High'] - df[['Open', 'Close']].max(axis=1)
    df['wick_down']     = df[['Open', 'Close']].min(axis=1) - df['Low']
    df['range']         = df['High'] - df['Low']
    df['body_ratio']    = df['body'] / (df['range'] + 1e-10)
    df['is_bullish']    = (df['Close'] > df['Open']).astype(int)
    df['wick_up_ratio'] = df['wick_up']   / (df['body'] + 1e-10)
    df['wick_dn_ratio'] = df['wick_down'] / (df['body'] + 1e-10)
    df['is_doji']       = (df['body_ratio'] < 0.1).astype(int)

    df['bull_engulf'] = (
        (df['Close'] > df['Open']) &
        (df['Close'].shift(1) < df['Open'].shift(1)) &
        (df['Close'] > df['Open'].shift(1)) &
        (df['Open'] < df['Close'].shift(1))
    ).astype(int)

    df['bear_engulf'] = (
        (df['Close'] < df['Open']) &
        (df['Close'].shift(1) > df['Open'].shift(1)) &
        (df['Close'] < df['Open'].shift(1)) &
        (df['Open'] > df['Close'].shift(1))
    ).astype(int)

    for i in [1, 2, 3, 5]:
        df[f'return_{i}'] = df['Close'].pct_change(i)

    df['volume_ma']    = df['Volume'].rolling(20).mean()
    df['volume_rel']   = df['Volume'] / (df['volume_ma'] + 1e-10)
    df['volume_spike'] = (df['volume_rel'] > 2.0).astype(int)

    df['high_20'] = df['High'].rolling(20).max()
    df['low_20']  = df['Low'].rolling(20).min()
    df['dist_high_20'] = (df['high_20'] - df['Close']) / (df['Close'] + 1e-10)
    df['dist_low_20']  = (df['Close'] - df['low_20'])  / (df['Close'] + 1e-10)

    return df


# ============================================================
# 8. FEATURES TEMPORELLES
# ============================================================
def add_time_features(df):
    df['hour']        = df.index.hour
    df['minute']      = df.index.minute
    df['day_of_week'] = df.index.dayofweek
    df['month']       = df.index.month
    df['is_monday']   = (df.index.dayofweek == 0).astype(int)
    df['is_friday']   = (df.index.dayofweek == 4).astype(int)

    df['london_open'] = ((df['hour'] >= 8)  & (df['hour'] < 12)).astype(int)
    df['ny_open']     = ((df['hour'] >= 14) & (df['hour'] < 17)).astype(int)
    df['ny_pm']       = ((df['hour'] >= 17) & (df['hour'] < 20)).astype(int)
    df['overlap']     = ((df['hour'] >= 14) & (df['hour'] < 16)).astype(int)

    df['sb_london'] = ((df['hour'] == 11) | (df['hour'] == 12)).astype(int)
    df['sb_ny_am']  = ((df['hour'] == 17) | (df['hour'] == 18)).astype(int)
    df['sb_ny_pm']  = ((df['hour'] == 21) | (df['hour'] == 22)).astype(int)

    df['session_high']  = df['High'].rolling(24).max()
    df['session_low']   = df['Low'].rolling(24).min()
    df['session_range'] = (df['session_high'] - df['session_low']) / (df['Close'] + 1e-10)
    df['pos_in_range']  = (df['Close'] - df['session_low']) / (
        df['session_high'] - df['session_low'] + 1e-10)

    return df


# ============================================================
# 9. FEATURES ICT
# ============================================================
def add_ict_features(df):
    df['fvg_bull'] = (
        (df['Low'].shift(1) > df['High'].shift(3)) &
        (df['Close'].shift(2) > df['Open'].shift(2))
    ).astype(int)

    df['fvg_bear'] = (
        (df['High'].shift(1) < df['Low'].shift(3)) &
        (df['Close'].shift(2) < df['Open'].shift(2))
    ).astype(int)

    df['sweep_high'] = (df['High'] > df['High'].rolling(20).max().shift(1)).astype(int)
    df['sweep_low']  = (df['Low']  < df['Low'].rolling(20).min().shift(1)).astype(int)

    df['hh'] = (df['High'] > df['High'].shift(1)).astype(int)
    df['ll'] = (df['Low']  < df['Low'].shift(1)).astype(int)
    df['hl'] = (df['Low']  > df['Low'].shift(1)).astype(int)
    df['lh'] = (df['High'] < df['High'].shift(1)).astype(int)

    df['ob_bull'] = (
        (df['Close'].shift(1) < df['Open'].shift(1)) &
        (df['Close'] > df['Open']) &
        (df['volume_rel'] > 1.5)
    ).astype(int)

    df['ob_bear'] = (
        (df['Close'].shift(1) > df['Open'].shift(1)) &
        (df['Close'] < df['Open']) &
        (df['volume_rel'] > 1.5)
    ).astype(int)

    return df


# ============================================================
# 10. CONTEXTE MARCHE
# ============================================================
def add_market_context(df):
    df['trend_h1']  = np.where(df['ema_8']  > df['ema_21'],  1, -1)
    df['trend_h4']  = np.where(df['ema_21'] > df['ema_50'],  1, -1)
    df['trend_d1']  = np.where(df['ema_50'] > df['ema_200'], 1, -1)
    df['trend_align'] = (
        (df['trend_h1'] == df['trend_h4']) &
        (df['trend_h4'] == df['trend_d1'])
    ).astype(int)

    df['rsi_oversold']   = (df['rsi_14'] < 30).astype(int)
    df['rsi_overbought'] = (df['rsi_14'] > 70).astype(int)
    df['rsi_neutral']    = ((df['rsi_14'] >= 40) & (df['rsi_14'] <= 60)).astype(int)

    df['macd_cross_up']   = (
        (df['macd'] > df['macd_signal']) &
        (df['macd'].shift(1) <= df['macd_signal'].shift(1))
    ).astype(int)
    df['macd_cross_down'] = (
        (df['macd'] < df['macd_signal']) &
        (df['macd'].shift(1) >= df['macd_signal'].shift(1))
    ).astype(int)

    df['volatility_squeeze'] = (
        df['bb_width'] < df['bb_width'].rolling(50).mean() * 0.8
    ).astype(int)

    df['momentum_bull'] = (
        (df['momentum_5'] > 0) & (df['momentum_10'] > 0) & (df['momentum_20'] > 0)
    ).astype(int)
    df['momentum_bear'] = (
        (df['momentum_5'] < 0) & (df['momentum_10'] < 0) & (df['momentum_20'] < 0)
    ).astype(int)

    return df


# ============================================================
# 11. CONFLUENCE WEIGHTED v4
# ============================================================
def add_confluence(df):
    log.info("Calcul scores de confluence weighted v4...")

    # =========================================================
    # SCORE BULLISH WEIGHTED (0 a 16)
    # =========================================================
    bull_score = pd.Series(0.0, index=df.index)

    bull_score += 2 * (df['ema_50'] > df['ema_200']).astype(float)
    bull_score += 2 * (df['adx'] > 25).astype(float)
    bull_score += 2 * (df['ema_8_21_cross'] > 0).astype(float)
    bull_score += 1 * (df['rsi_14'] > 45).astype(float)
    bull_score += 1 * ((df['rsi_14'] >= 45) & (df['rsi_14'] <= 65)).astype(float)
    bull_score += 1 * (df['macd_hist'] > 0).astype(float)
    bull_score += 1 * (df['macd_hist_slope'] > 0).astype(float)
    bull_score += 1 * (df['Close'] > df['ema_21']).astype(float)
    bull_score += 1 * (df['choppiness'] < 55).astype(float)
    bull_score += 1 * (df['macd_cross_up'] == 1).astype(float)
    bull_score += 1 * (df['price_velocity_3'] > 0).astype(float)
    bull_score += 1 * (df['macro_bull'] == 1).astype(float)

    df['bull_confluence'] = bull_score

    # =========================================================
    # SCORE BEARISH WEIGHTED v4 OPTIMISE (0 a 16)
    # Capitalisation sur la volatilite et la vitesse baissiere
    # =========================================================
    bear_score = pd.Series(0.0, index=df.index)

    # Poids 2 — facteurs cles de capitulation
    bear_score += 2 * (df['ema_50'] < df['ema_200']).astype(float)
    bear_score += 2 * (df['vol_ratio_short_long'] > 1.2).astype(float)  # Volatilite augmente
    bear_score += 2 * (df['ema_8_21_cross'] < 0).astype(float)

    # Poids 1 — acceleration baissiere
    bear_score += 1 * (df['rsi_14'] < 40).astype(float)       # Plus strict que 45
    bear_score += 1 * (df['macd_hist'] < 0).astype(float)
    bear_score += 1 * (df['macd_hist_slope'] < 0).astype(float)
    bear_score += 1 * (df['Close'] < df['ema_21']).astype(float)
    bear_score += 1 * (df['choppiness'] < 50).astype(float)   # Tendance fluide
    bear_score += 1 * (df['macd_cross_down'] == 1).astype(float)
    bear_score += 1 * (df['price_velocity_5'] < 0).astype(float)  # Vitesse 5 bougies
    bear_score += 1 * (df['sweep_high'] == 1).astype(float)   # Liquidite prise avant dump
    bear_score += 1 * (df['macro_bear'] == 1).astype(float)

    df['bear_confluence'] = bear_score

    # =========================================================
    # SCORE RANGE OPTIMISE (0 a 8)
    # =========================================================
    range_score = pd.Series(0.0, index=df.index)

    range_score += 1.5 * (df['adx'] < 18).astype(float)           # Plus restrictif
    range_score += 1.5 * (df['choppiness'] > 58).astype(float)
    range_score += 1.0 * (df['bb_width'] < df['bb_width'].rolling(50).mean()).astype(float)
    range_score += 1.0 * ((df['rsi_14'] >= 42) & (df['rsi_14'] <= 58)).astype(float)
    range_score += 1.0 * (df['volume_rel'] < 1.0).astype(float)   # Volume sous moyenne

    df['range_confluence'] = range_score

    log.info(f"Bull confluence | moy: {bull_score.mean():.2f} | max: {bull_score.max():.0f}")
    log.info(f"Bear confluence | moy: {bear_score.mean():.2f} | max: {bear_score.max():.0f}")
    log.info(f"Range confluence| moy: {range_score.mean():.2f} | max: {range_score.max():.1f}")

    return df


# ============================================================
# 12. TARGET DEFINITIF PAR REGIME v4
# ============================================================
def add_target(df):
    atr = df['atr_14']

    # Heures actives NASDAQ
    active_hours = df.index.hour.isin([8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])

    fh_16 = df['High'].rolling(16).max().shift(-16)
    fl_16 = df['Low'].rolling(16).min().shift(-16)

    # =========================================================
    # BULLISH : SL 1.5 ATR, TP 2.5 ATR, fenetre 16 bougies
    # =========================================================
    sl_bull = atr * 1.5
    tp_bull = atr * 2.5

    bullish_mask = df['regime'] == 'BULLISH'

    bull_confirm = (
        (df['bull_confluence'] >= 6) &
        active_hours &
        (df['macro_bull'] == 1)
    )

    buy_win  = (fh_16 >= df['Close'] + tp_bull) & (fl_16 > df['Close'] - sl_bull) & bullish_mask & bull_confirm
    buy_loss = (fl_16 <= df['Close'] - sl_bull) & (fh_16 < df['Close'] + tp_bull) & bullish_mask & bull_confirm

    df['target_bullish'] = np.nan
    df.loc[buy_win,  'target_bullish'] = 1
    df.loc[buy_loss, 'target_bullish'] = 0

    # =========================================================
    # BEARISH OPTIMISE : SL elargi 1.8 ATR, TP 2.2 ATR
    # SL plus large pour encaisser les bear market rallies
    # TP plus court car les baisses sont rapides
    # =========================================================
    sl_bear = atr * 1.5
    tp_bear = atr * 2.5

    bearish_mask = df['regime'] == 'BEARISH'

    bear_confirm = (
        (df['bear_confluence'] >= 5) &
        active_hours
    )

    sell_win  = (fl_16 <= df['Close'] - tp_bear) & (fh_16 < df['Close'] + sl_bear) & bearish_mask & bear_confirm
    sell_loss = (fh_16 >= df['Close'] + sl_bear) & (fl_16 > df['Close'] - tp_bear) & bearish_mask & bear_confirm

    df['target_bearish'] = np.nan
    df.loc[sell_win,  'target_bearish'] = 1
    df.loc[sell_loss, 'target_bearish'] = 0

    # =========================================================
    # RANGE OPTIMISE : Long terme + confirmation mèche
    # SL 1.2 ATR, TP 1.2 ATR (R:R 1:1 realiste en range)
    # Utilise pos_in_range_lt (80 bougies) plus fiable
    # =========================================================
    sl_range = atr * 1.2
    tp_range = atr * 1.2

    range_mask = df['regime'] == 'RANGE'

    # Zones basees sur range long terme 80 bougies
    range_buy_zone  = (df['pos_in_range_lt'] < 0.20) & (df['range_confluence'] >= 2.5) & active_hours
    range_sell_zone = (df['pos_in_range_lt'] > 0.80) & (df['range_confluence'] >= 2.5) & active_hours

    # Confirmation par mèche de rejet
    range_buy_confirm  = range_buy_zone  & ((df['wick_down'] > df['body']) | (df['is_bullish'] == 1))
    range_sell_confirm = range_sell_zone & ((df['wick_up']   > df['body']) | (df['is_bullish'] == 0))

    range_buy_win   = (fh_16 >= df['Close'] + tp_range) & (fl_16 > df['Close'] - sl_range) & range_mask & range_buy_confirm
    range_buy_loss  = (fl_16 <= df['Close'] - sl_range) & (fh_16 < df['Close'] + tp_range) & range_mask & range_buy_confirm
    range_sell_win  = (fl_16 <= df['Close'] - tp_range) & (fh_16 < df['Close'] + sl_range) & range_mask & range_sell_confirm
    range_sell_loss = (fh_16 >= df['Close'] + sl_range) & (fl_16 > df['Close'] - tp_range) & range_mask & range_sell_confirm

    df['target_range']    = np.nan
    df['range_direction'] = np.nan
    df.loc[range_buy_win,   'target_range'] = 1
    df.loc[range_buy_loss,  'target_range'] = 0
    df.loc[range_sell_win,  'target_range'] = 1
    df.loc[range_sell_loss, 'target_range'] = 0
    df.loc[range_buy_win  | range_buy_loss,  'range_direction'] = 1
    df.loc[range_sell_win | range_sell_loss, 'range_direction'] = -1

    # =========================================================
    # EXPLOSION : SL 2.0 ATR, TP 4.0 ATR, fenetre 8 bougies
    # =========================================================
    sl_expl = atr * 2.0
    tp_expl = atr * 4.0

    fh_8 = df['High'].rolling(8).max().shift(-8)
    fl_8 = df['Low'].rolling(8).min().shift(-8)

    explosion_mask = (
        (df['regime'] == 'EXPLOSION') |
        (df['vol_ratio_short_long'] > 1.8) |
        (df['atr_ratio'] > 1.8)
    )

    expl_bull = df['momentum_5'] > 0

    expl_buy_win   = (fh_8 >= df['Close'] + tp_expl) & (fl_8 > df['Close'] - sl_expl) & explosion_mask & expl_bull
    expl_buy_loss  = (fl_8 <= df['Close'] - sl_expl) & (fh_8 < df['Close'] + tp_expl) & explosion_mask & expl_bull
    expl_sell_win  = (fl_8 <= df['Close'] - tp_expl) & (fh_8 < df['Close'] + sl_expl) & explosion_mask & ~expl_bull
    expl_sell_loss = (fh_8 >= df['Close'] + sl_expl) & (fl_8 > df['Close'] - tp_expl) & explosion_mask & ~expl_bull

    df['target_explosion'] = np.nan
    df.loc[expl_buy_win,   'target_explosion'] = 1
    df.loc[expl_buy_loss,  'target_explosion'] = 0
    df.loc[expl_sell_win,  'target_explosion'] = 1
    df.loc[expl_sell_loss, 'target_explosion'] = 0

    # =========================================================
    # TARGET GLOBAL pour backtest
    # =========================================================
    df['target'] = 0
    df.loc[buy_win,        'target'] = 1
    df.loc[buy_loss,       'target'] = -1
    df.loc[sell_win,       'target'] = -1
    df.loc[sell_loss,      'target'] = 1
    df.loc[range_buy_win,  'target'] = 1
    df.loc[range_sell_win, 'target'] = -1
    df.loc[expl_buy_win,   'target'] = 1
    df.loc[expl_sell_win,  'target'] = -1

    # Stats
    log.info("Distribution des targets par regime :")
    for col, regime in [('target_bullish','BULLISH'), ('target_bearish','BEARISH'),
                        ('target_range','RANGE'), ('target_explosion','EXPLOSION')]:
        vals = df[col].dropna().value_counts()
        total = vals.sum()
        if total > 0:
            w  = vals.get(1, 0)
            l  = vals.get(0, 0)
            wr = w / total * 100
            log.info(f"  [{regime}] WIN: {w} ({wr:.1f}%) | LOSS: {l} ({100-wr:.1f}%) | Total: {total}")

    return df


# ============================================================
# PIPELINE COMPLET
# ============================================================
def build_features(path=CLEAN_PATH):
    log.info("=" * 60)
    log.info("   omBootAI v3.0 — Feature Engineering Final v4")
    log.info("=" * 60)

    df = pd.read_csv(path, index_col='time', parse_dates=True)
    log.info(f"Donnees chargees : {len(df)} bougies")

    df = add_technical_features(df)
    df = add_price_features(df)
    df = add_adx(df)
    df = add_choppiness(df)
    df = add_regime(df)
    df = add_regime_transition(df)
    df = add_candle_features(df)
    df = add_time_features(df)
    df = add_ict_features(df)
    df = add_market_context(df)
    df = add_confluence(df)
    df = add_target(df)

    cols_to_check = [c for c in df.columns
                     if not c.startswith('target_')
                     and c != 'range_direction']
    df.dropna(subset=cols_to_check, inplace=True)

    df.to_csv(FEATURES_PATH)

    log.info(f"Dataset final : {len(df)} lignes | {len(df.columns)} features")
    log.info(f"Sauvegarde -> {FEATURES_PATH}")
    log.info("=" * 60)

    return df


if __name__ == "__main__":
    build_features()