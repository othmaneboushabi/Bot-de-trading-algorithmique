# ============================================================
# omBootAI v3.0 — Trader Live / Paper Trading
# Strategie Adaptive Risk — XM Ultra Low Standard
# Symbole : US100Cash# | Compte : 345331726
# Othmane Boushabi - 2026
# ============================================================

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import joblib
import os
import sys
import time
import logging
import warnings
warnings.filterwarnings('ignore')
from datetime import datetime
import pytz

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_xgboost import EnsembleModel

os.makedirs("logs", exist_ok=True)
os.makedirs("data/trader", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(f"logs/trader_{datetime.now().strftime('%Y%m%d')}.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger("omBootAI.trader")

# ============================================================
# CONFIGURATION — Identique au backtest
# ============================================================
MT5_LOGIN    = 345331726
MT5_PASSWORD = "Othmane123@"
MT5_SERVER   = "XMGlobal-MT5 10"
SYMBOL       = "US100Cash#"
TIMEFRAME    = mt5.TIMEFRAME_M5

POINT_VALUE  = 1.0
LOT_STEP     = 0.10
LOT_MIN      = 0.10

THRESHOLD       = 0.60
THRESHOLD_RANGE = 0.65

MAX_DAILY_LOSS    = 0.05
MAX_WEEKLY_LOSS   = 0.10
MAX_MONTHLY_LOSS  = 0.15
MAX_DRAWDOWN_STOP = 0.50
MAX_TRADES_DAY    = 50
STOP_TOTAL        = 10.0

ATR_WINDOW_MACRO = 500
ATR_NORMAL_LOW   = 0.70
ATR_NORMAL_HIGH  = 1.50

ACTIVE_HOURS = list(range(8, 21))
MAGIC_NUMBER = 20260523

REGIME_PARAMS = {
    'BULLISH':   {'sl': 1.5, 'tp': 2.5},
    'BEARISH':   {'sl': 1.5, 'tp': 2.5},
    'RANGE':     {'sl': 1.2, 'tp': 1.2},
    'EXPLOSION': {'sl': 2.0, 'tp': 4.0},
}

FEATURES_PATH = "data/raw/nasdaq_features_v2.csv"

# Cache global features historiques
_df_hist = None


# ============================================================
# CONNEXION MT5
# ============================================================
def connect_mt5():
    log.info("Connexion MT5...")
    if not mt5.initialize():
        log.error(f"Echec initialisation : {mt5.last_error()}")
        return False
    if not mt5.login(MT5_LOGIN, MT5_PASSWORD, MT5_SERVER):
        log.error(f"Echec login : {mt5.last_error()}")
        mt5.shutdown()
        return False

    info = mt5.account_info()
    log.info(f"Connecte : {info.login} | {info.server}")
    log.info(f"Balance  : {info.balance}$ | Equity : {info.equity}$")

    mt5.symbol_select(SYMBOL, True)
    sym = mt5.symbol_info(SYMBOL)
    if sym is None:
        log.error(f"Symbole {SYMBOL} non disponible")
        return False

    log.info(f"Symbole  : {SYMBOL} | Spread : {sym.spread * sym.point:.2f}pts")
    return True


# ============================================================
# CHARGEMENT MODELES
# ============================================================
def load_models():
    log.info("Chargement modeles XGBoost...")
    models = {}
    for regime in ['bullish', 'bearish', 'range', 'explosion']:
        path = f"models/xgb_{regime}.pkl"
        feat = f"models/feat_cols_{regime}.pkl"
        if os.path.exists(path) and os.path.exists(feat):
            models[regime]           = joblib.load(path)
            models[f"feat_{regime}"] = joblib.load(feat)
            log.info(f"  {regime.upper()} charge")
        else:
            log.warning(f"  {regime.upper()} manquant")
    return models


# ============================================================
# CHARGEMENT FEATURES HISTORIQUES (une seule fois)
# ============================================================
def load_historical_features():
    global _df_hist
    if _df_hist is None:
        log.info(f"Chargement features historiques : {FEATURES_PATH}")
        _df_hist = pd.read_csv(FEATURES_PATH, index_col='time', parse_dates=True)
        log.info(f"Features chargees : {len(_df_hist)} lignes | "
                 f"{_df_hist.index[0]} -> {_df_hist.index[-1]}")
    return _df_hist


# ============================================================
# DETECTION REGIME MACRO
# ============================================================
def detect_macro_regime(df_hist, idx):
    if idx < ATR_WINDOW_MACRO:
        return 'NORMAL'
    atr_now  = df_hist['atr_14'].iloc[idx]
    atr_mean = df_hist['atr_14'].iloc[idx - ATR_WINDOW_MACRO: idx].mean()
    if atr_mean <= 0:
        return 'NORMAL'
    ratio = atr_now / atr_mean
    if ratio > ATR_NORMAL_HIGH:
        return 'DEFENSIF'
    elif ratio < ATR_NORMAL_LOW:
        return 'AGRESSIF'
    return 'NORMAL'


# ============================================================
# OBTENIR LA DERNIERE LIGNE DE FEATURES
# ============================================================
def get_last_feature_row(models):
    """
    Recupere la bougie M5 fermee depuis MT5,
    la mappe dans le CSV de features historiques,
    et retourne la ligne prete pour la prediction.
    """
    # 1. Telecharger les 10 dernieres bougies depuis MT5
    rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, 10)
    if rates is None or len(rates) < 2:
        log.warning("  Bougies MT5 insuffisantes")
        return None, None, None, None, None

    df_mt5 = pd.DataFrame(rates)
    df_mt5['time'] = pd.to_datetime(df_mt5['time'], unit='s')
    df_mt5.set_index('time', inplace=True)

    # Bougie fermee = avant-derniere
    last_closed_time = df_mt5.index[-2]
    log.info(f"  Bougie fermee : {last_closed_time}")

    # 2. Chercher dans le CSV historique
    df_hist = load_historical_features()
    diff    = abs(df_hist.index - last_closed_time)
    closest_idx = diff.argmin()
    closest_val = diff.iloc[closest_idx]

    if closest_val.total_seconds() > 600:
        log.warning(f"  Bougie {last_closed_time} absente du CSV "
                    f"(plus proche : {df_hist.index[closest_idx]}, "
                    f"ecart : {closest_val.total_seconds():.0f}s)")
        log.warning("  -> Relancer : python src/update_today.py + features.py")
        return None, None, None, None, None

    row    = df_hist.iloc[closest_idx]
    regime = str(row.get('regime', 'RANGE'))
    atr    = float(row.get('atr_14', 50))
    hour   = int(row.get('hour', last_closed_time.hour))
    news   = int(row.get('news_state', 0))
    macro  = detect_macro_regime(df_hist, closest_idx)

    return row, regime, atr, hour, news, macro


# ============================================================
# CALCUL LOT — ADAPTIVE RISK
# ============================================================
def calculate_lot(capital, peak_capital, atr, sl_mult, confidence, macro='NORMAL'):
    # Risk selon confiance
    if confidence >= 0.90:
        risk_pct = 0.08
    elif confidence >= 0.80:
        risk_pct = 0.06
    elif confidence >= 0.70:
        risk_pct = 0.04
    else:
        risk_pct = 0.02

    # Ajustement macro
    if macro == 'DEFENSIF':
        risk_pct *= 0.50
    elif macro == 'AGRESSIF':
        risk_pct *= 1.10

    # Reduction si drawdown
    current_dd = (peak_capital - capital) / peak_capital if peak_capital > 0 else 0
    if current_dd > 0.20:
        risk_pct *= 0.50
    elif current_dd > 0.10:
        risk_pct *= 0.70

    # MAX_LOT dynamique
    if capital < 500:
        max_lot_dynamic = 0.10
    elif capital < 2000:
        max_lot_dynamic = 0.20
    elif capital < 5000:
        max_lot_dynamic = 0.50
    elif capital < 15000:
        max_lot_dynamic = 1.00
    elif capital < 50000:
        max_lot_dynamic = 3.00
    else:
        max_lot_dynamic = 5.00

    risk_dollars = capital * risk_pct
    sl_points    = atr * sl_mult
    lot_raw      = risk_dollars / (sl_points * POINT_VALUE)

    lot = round(round(lot_raw / LOT_STEP) * LOT_STEP, 1)
    lot = max(LOT_MIN, min(max_lot_dynamic, lot))

    # Securite 25% max
    risk_reel = lot * sl_points * POINT_VALUE
    while risk_reel > capital * 0.25 and lot > LOT_MIN:
        lot       = max(LOT_MIN, round(lot - LOT_STEP, 1))
        risk_reel = lot * sl_points * POINT_VALUE

    return lot, risk_pct


# ============================================================
# PLACER UN ORDRE
# ============================================================
def place_order(direction, lot, sl_price, tp_price, comment="omBootAI"):
    sym  = mt5.symbol_info(SYMBOL)
    tick = mt5.symbol_info_tick(SYMBOL)

    if sym is None or tick is None:
        log.error("Impossible de lire le prix actuel")
        return None

    if direction == 'BUY':
        order_type = mt5.ORDER_TYPE_BUY
        price      = tick.ask
    else:
        order_type = mt5.ORDER_TYPE_SELL
        price      = tick.bid

    digits  = sym.digits
    sl_norm = round(sl_price, digits)
    tp_norm = round(tp_price, digits)

    request = {
        "action":       mt5.TRADE_ACTION_DEAL,
        "symbol":       SYMBOL,
        "volume":       float(lot),
        "type":         order_type,
        "price":        price,
        "sl":           sl_norm,
        "tp":           tp_norm,
        "deviation":    10,
        "magic":        MAGIC_NUMBER,
        "comment":      comment,
        "type_time":    mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }

    result = mt5.order_send(request)

    if result is None:
        log.error(f"order_send retourne None : {mt5.last_error()}")
        return None

    if result.retcode != mt5.TRADE_RETCODE_DONE:
        log.error(f"Ordre echoue : {result.retcode} — {result.comment}")
        return None

    log.info(f"  Ordre place : {direction} {lot} lot @ {price:.2f} | "
             f"SL:{sl_norm:.2f} TP:{tp_norm:.2f} | Ticket:{result.order}")
    return result.order


# ============================================================
# POSITIONS OUVERTES
# ============================================================
def get_open_positions():
    positions = mt5.positions_get(symbol=SYMBOL)
    if positions is None:
        return []
    return [p for p in positions if p.magic == MAGIC_NUMBER]


# ============================================================
# ATTENDRE LA PROCHAINE BOUGIE M5
# ============================================================
def wait_next_candle():
    utc  = pytz.utc
    now  = datetime.now(utc)
    secs = now.second + now.microsecond / 1e6
    mins = now.minute % 5
    wait = (5 - mins) * 60 - secs + 2   # +2s de marge

    if wait > 0:
        log.info(f"Attente prochaine bougie M5 dans {wait:.0f}s...")
        time.sleep(wait)


# ============================================================
# ETAT JOURNALIER
# ============================================================
class DailyState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.trades_count = 0
        self.daily_pnl    = 0.0
        self.weekly_pnl   = 0.0
        self.monthly_pnl  = 0.0
        self.date         = datetime.now().date()
        log.info(f"Nouvel etat journalier : {self.date}")

    def check_date(self):
        today = datetime.now().date()
        if today != self.date:
            self.reset()

    def can_trade(self, capital):
        if self.trades_count >= MAX_TRADES_DAY:
            return False, "MAX_TRADES atteint"
        if capital > 0 and self.daily_pnl / capital <= -MAX_DAILY_LOSS:
            return False, "MAX_DAILY_LOSS atteint"
        if capital > 0 and self.weekly_pnl / capital <= -MAX_WEEKLY_LOSS:
            return False, "MAX_WEEKLY_LOSS atteint"
        if capital > 0 and self.monthly_pnl / capital <= -MAX_MONTHLY_LOSS:
            return False, "MAX_MONTHLY_LOSS atteint"
        return True, "OK"

    def add_trade(self, profit=0):
        self.trades_count += 1
        self.daily_pnl    += profit
        self.weekly_pnl   += profit
        self.monthly_pnl  += profit


# ============================================================
# BOUCLE PRINCIPALE
# ============================================================
def run_trader():
    log.info("=" * 60)
    log.info("   omBootAI v3.0 — Trader Live")
    log.info(f"   Compte : {MT5_LOGIN} | {MT5_SERVER}")
    log.info(f"   Symbole : {SYMBOL} | Adaptive Risk")
    log.info(f"   Max {MAX_TRADES_DAY} trades/jour | LOT_MIN {LOT_MIN}")
    log.info("=" * 60)

    # Connexion
    if not connect_mt5():
        return

    # Modeles
    models = load_models()
    if not models:
        log.error("Aucun modele charge")
        mt5.shutdown()
        return

    # Charger features historiques au demarrage
    load_historical_features()

    # Etat
    state        = DailyState()
    peak_capital = mt5.account_info().balance
    log.info(f"Capital initial : {peak_capital}$")
    log.info("Boucle trading demarree — Ctrl+C pour arreter\n")

    try:
        while True:
            # Attendre bougie M5
            wait_next_candle()
            state.check_date()

            # Info compte
            account  = mt5.account_info()
            capital  = account.balance
            equity   = account.equity

            if capital < STOP_TOTAL:
                log.warning(f"ARRET — capital trop bas : {capital}$")
                break

            if capital > peak_capital:
                peak_capital = capital

            now  = datetime.now(pytz.utc)
            hour = now.hour

            log.info(f"[{now.strftime('%H:%M')} UTC] Capital:{capital:.2f}$ | "
                     f"Equity:{equity:.2f}$ | Trades:{state.trades_count}/{MAX_TRADES_DAY}")

            # Circuit breakers
            can, reason = state.can_trade(capital)
            if not can:
                log.info(f"  Skip — {reason}")
                continue

            # Heures actives
            if hour not in ACTIVE_HOURS:
                log.info(f"  Skip — heure inactive ({hour}h UTC)")
                continue

            # Recuperer features depuis CSV historique
            result = get_last_feature_row(models)
            if result[0] is None:
                continue

            last_row, regime, atr, feat_hour, news_state, macro = result

            # Filtre heures depuis features
            if feat_hour not in ACTIVE_HOURS:
                log.info(f"  Skip — heure feature inactive ({feat_hour}h)")
                continue

            # Filtre news
            if news_state == 1:
                log.info("  Skip — pre-news bloque")
                continue
            if news_state == 2 and regime == 'BEARISH':
                log.info("  Skip — post-news BEARISH bloque")
                continue

            regime_low = regime.lower()
            if regime_low not in models:
                log.info(f"  Skip — modele {regime} non charge")
                continue

            # Seuil confiance
            threshold = THRESHOLD_RANGE if regime == 'RANGE' else THRESHOLD
            if macro == 'DEFENSIF':
                threshold = max(threshold, 0.70)

            # Prediction
            model     = models[regime_low]
            feat_cols = models[f"feat_{regime_low}"]
            avail     = [c for c in feat_cols if c in last_row.index]

            if len(avail) < 50:
                log.warning(f"  Skip — features insuffisantes ({len(avail)}/{len(feat_cols)})")
                continue

            X = last_row[avail].values.reshape(1, -1)
            try:
                prob_win = float(model.predict_proba(X)[0][1])
            except Exception as e:
                log.warning(f"  Skip — erreur prediction : {e}")
                continue

            log.info(f"  Regime:{regime} | Macro:{macro} | "
                     f"Conf:{prob_win:.3f} | Seuil:{threshold:.2f} | "
                     f"Features:{len(avail)}/{len(feat_cols)}")

            if prob_win < threshold:
                log.info("  Skip — confiance insuffisante")
                continue

            # Max 3 positions simultanees
            positions = get_open_positions()
            if len(positions) >= 3:
                log.info(f"  Skip — {len(positions)} positions ouvertes (max 3)")
                continue

            # Direction
            if atr <= 0:
                log.info("  Skip — ATR nul")
                continue

            if regime == 'BULLISH':
                direction = 'BUY'
            elif regime == 'BEARISH':
                direction = 'SELL'
            elif regime == 'RANGE':
                pos = last_row.get('pos_in_range_lt',
                      last_row.get('pos_in_range', 0.5))
                if pos < 0.30:
                    direction = 'BUY'
                elif pos > 0.70:
                    direction = 'SELL'
                else:
                    log.info("  Skip — RANGE zone neutre")
                    continue
            else:
                momentum  = last_row.get('momentum_5', 0)
                direction = 'BUY' if momentum > 0 else 'SELL'

            # Calcul lot
            sl_mult       = REGIME_PARAMS[regime]['sl']
            tp_mult       = REGIME_PARAMS[regime]['tp']
            lot, risk_pct = calculate_lot(
                capital, peak_capital, atr, sl_mult, prob_win, macro
            )

            # Prix actuel
            tick = mt5.symbol_info_tick(SYMBOL)
            if tick is None:
                log.warning("  Skip — tick non disponible")
                continue

            if direction == 'BUY':
                entry    = tick.ask
                sl_price = entry - atr * sl_mult
                tp_price = entry + atr * tp_mult
            else:
                entry    = tick.bid
                sl_price = entry + atr * sl_mult
                tp_price = entry - atr * tp_mult

            log.info(f"  >>> SIGNAL : {direction} {lot} lot | "
                     f"Risk:{risk_pct*100:.1f}% | ATR:{atr:.1f} | "
                     f"Entry:{entry:.2f} SL:{sl_price:.2f} TP:{tp_price:.2f}")

            # Placer ordre
            ticket = place_order(
                direction, lot, sl_price, tp_price,
                comment=f"omBootAI_{regime}_{prob_win:.2f}"
            )

            if ticket:
                state.add_trade(0)
                log.info(f"  ✅ Ordre execute | Ticket:{ticket} | "
                         f"Trades aujourd'hui : {state.trades_count}")

    except KeyboardInterrupt:
        log.info("\nomBootAI — Arret demande par l'utilisateur")

    finally:
        mt5.shutdown()
        log.info("MT5 deconnecte")
        log.info(f"Session terminee | Trades : {state.trades_count} | "
                 f"PnL jour : {state.daily_pnl:.2f}$")


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    run_trader()