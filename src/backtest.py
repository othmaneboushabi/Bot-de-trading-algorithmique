# ============================================================
# omBootAI v3.0 — Backtest Final
# Strategie Adaptive Risk — Parametres XM Ultra Low reels
# Symbole : US100Cash# | POINT=1.0$ | LOT_MIN=0.01
# Othmane Boushabi - 2026
# ============================================================

import pandas as pd
import numpy as np
import joblib
import os
import sys
import logging
import warnings
warnings.filterwarnings('ignore')
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_xgboost import EnsembleModel

os.makedirs("logs", exist_ok=True)
os.makedirs("data", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(f"logs/backtest_{date.today()}.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger("omBootAI.backtest")

# ============================================================
# CONFIGURATION
# ============================================================
FEATURES_PATH  = "data/raw/nasdaq_features_v2.csv"
INITIAL_CAP    = 100.0
THRESHOLD      = 0.60
THRESHOLD_RANGE = 0.65

# Parametres XM Ultra Low Standard reels
SYMBOL       = "US100Cash#"
POINT_VALUE  = 1.0    # 1 point = 1$ par lot
SPREAD       = 4.0    # Spread moyen XM Ultra Low
COMMISSION   = 0.0    # Pas de commission XM
SLIPPAGE     = 0.5    # Slippage moyen
LOT_STEP = 0.10
LOT_MIN  = 0.10

# Risk Management
MAX_DAILY_LOSS    = 0.05   # -5% par jour
MAX_WEEKLY_LOSS   = 0.10   # -10% par semaine
MAX_MONTHLY_LOSS  = 0.15   # -15% par mois
MAX_DRAWDOWN_STOP = 0.50   # -50% global -> mode recovery
MAX_TRADES_DAY    = 50    
RECOVERY_THRESHOLD = 0.50
STOP_TOTAL         = 10.0

USE_RETRAINED  = False
USE_CALIBRATED = False

# Regime Macro — Detection ATR
ATR_WINDOW_MACRO = 500
ATR_NORMAL_LOW   = 0.70
ATR_NORMAL_HIGH  = 1.50

# Heures actives
ACTIVE_HOURS = list(range(8, 21))

# RR Config — meilleure configuration validee
REGIME_PARAMS = {
    'BULLISH':   {'sl': 1.5, 'tp': 2.5},
    'BEARISH':   {'sl': 1.5, 'tp': 2.5},
    'RANGE':     {'sl': 1.2, 'tp': 1.2},
    'EXPLOSION': {'sl': 2.0, 'tp': 4.0},
}


# ============================================================
# CHARGEMENT DES MODELES
# ============================================================
def load_models():
    log.info("Chargement des modeles XGBoost...")
    models = {}
    for regime in ['bullish', 'bearish', 'range', 'explosion']:
        if USE_CALIBRATED:
            path = f"models/xgb_{regime}_calibrated.pkl"
            if not os.path.exists(path):
                path = f"models/xgb_{regime}.pkl"
        elif USE_RETRAINED:
            path = f"models/xgb_{regime}_retrained.pkl"
            if not os.path.exists(path):
                path = f"models/xgb_{regime}.pkl"
        else:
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
# POSITION SIZING — ADAPTIVE RISK
# ============================================================
def calculate_lot(capital, peak_capital, atr, sl_mult, confidence, macro='NORMAL'):
    """
    Risk adaptatif selon confiance du signal :
    - Conf 60-70% -> 2% risk (signal normal)
    - Conf 70-80% -> 4% risk (signal bon)
    - Conf 80-90% -> 6% risk (signal tres bon)
    - Conf 90%+   -> 8% risk (signal exceptionnel)
    Ajuste par regime macro et drawdown.
    Lot evolue naturellement avec le capital.
    """
    # Risk de base selon confiance
    if confidence >= 0.90:
        risk_pct = 0.08
    elif confidence >= 0.80:
        risk_pct = 0.06
    elif confidence >= 0.70:
        risk_pct = 0.04
    else:
        risk_pct = 0.02

    # Ajustement regime macro
    if macro == 'DEFENSIF':
        risk_pct *= 0.50
    elif macro == 'AGRESSIF':
        risk_pct *= 1.10

    # Reduction si drawdown eleve
    current_dd = (peak_capital - capital) / peak_capital if peak_capital > 0 else 0
    if current_dd > 0.20:
        risk_pct *= 0.50
    elif current_dd > 0.10:
        risk_pct *= 0.70

    # MAX_LOT dynamique — LOT_MIN = 0.10 (XM Ultra Low reel)
    if capital < 500:
        max_lot_dynamic = 0.10    # Lot minimum XM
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

    # Calcul du lot
    risk_dollars = capital * risk_pct
    sl_points    = atr * sl_mult
    lot_raw      = risk_dollars / (sl_points * POINT_VALUE)

    # Arrondir au step XM (0.10)
    lot = round(round(lot_raw / LOT_STEP) * LOT_STEP, 1)
    lot = max(LOT_MIN, min(max_lot_dynamic, lot))

    # Securite absolue : jamais plus de 25% du capital en risk
    risk_reel = lot * sl_points * POINT_VALUE
    while risk_reel > capital * 0.25 and lot > LOT_MIN:
        lot       = max(LOT_MIN, round(lot - LOT_STEP, 1))
        risk_reel = lot * sl_points * POINT_VALUE

    recovery_mode = capital < (INITIAL_CAP * RECOVERY_THRESHOLD)
    return lot, risk_pct, recovery_mode


# ============================================================
# SIMULATION D UN TRADE
# Trailing Stop + Partial Take Profit
# ============================================================
def simulate_trade(row, direction, lot, atr, df, idx, regime):
    params     = REGIME_PARAMS.get(regime, REGIME_PARAMS['BULLISH'])
    sl_mult    = params['sl']
    tp_mult    = params['tp']

    raw_entry  = row['Close']
    if direction == 'BUY':
        entry = raw_entry + (SPREAD + SLIPPAGE)
    else:
        entry = raw_entry - (SPREAD + SLIPPAGE)

    sl_dist    = atr * sl_mult
    tp_dist    = atr * tp_mult
    tp1_dist   = tp_dist * 0.50    # TP1 a 50% du chemin
    trail_dist = atr * 0.5         # Trailing stop a 0.5 ATR

    if direction == 'BUY':
        sl  = entry - sl_dist
        tp1 = entry + tp1_dist
        tp2 = entry + tp_dist
    else:
        sl  = entry + sl_dist
        tp1 = entry - tp1_dist
        tp2 = entry - tp_dist

    horizon      = 8 if regime == 'EXPLOSION' else 16
    future       = df.iloc[idx + 1: idx + horizon + 1]
    partial_done = False
    current_sl   = sl
    lot_remaining = lot
    lot_partial  = lot / 2
    total_profit = 0.0
    result       = 'TIMEOUT'

    for _, frow in future.iterrows():
        high = frow['High']
        low  = frow['Low']

        if not partial_done:
            # Phase 1 : avant TP1 — SL fixe
            if direction == 'BUY':
                if low <= current_sl:
                    total_profit = -sl_dist * lot * POINT_VALUE
                    result = 'LOSS'
                    break
                if high >= tp1:
                    total_profit += tp1_dist * lot_partial * POINT_VALUE
                    partial_done  = True
                    current_sl    = entry   # Break-even
            else:
                if high >= current_sl:
                    total_profit = -sl_dist * lot * POINT_VALUE
                    result = 'LOSS'
                    break
                if low <= tp1:
                    total_profit += tp1_dist * lot_partial * POINT_VALUE
                    partial_done  = True
                    current_sl    = entry
        else:
            # Phase 2 : apres TP1 — trailing stop actif
            if direction == 'BUY':
                new_trail_sl = high - trail_dist
                if new_trail_sl > current_sl:
                    current_sl = new_trail_sl
                if low <= current_sl:
                    exit_pts     = current_sl - entry
                    total_profit += exit_pts * lot_remaining * POINT_VALUE
                    result = 'WIN'
                    break
                if high >= tp2:
                    total_profit += tp_dist * lot_remaining * POINT_VALUE
                    result = 'WIN'
                    break
            else:
                new_trail_sl = low + trail_dist
                if new_trail_sl < current_sl:
                    current_sl = new_trail_sl
                if high >= current_sl:
                    exit_pts     = entry - current_sl
                    total_profit += exit_pts * lot_remaining * POINT_VALUE
                    result = 'WIN'
                    break
                if low <= tp2:
                    total_profit += tp_dist * lot_remaining * POINT_VALUE
                    result = 'WIN'
                    break

    # TIMEOUT : fermer au prix final
    if result == 'TIMEOUT' and len(future) > 0:
        last = future.iloc[-1]['Close']
        if partial_done:
            exit_pts     = (last - entry) if direction == 'BUY' else (entry - last)
            total_profit += exit_pts * lot_remaining * POINT_VALUE
            result = 'WIN' if total_profit > 0 else 'LOSS'
        else:
            exit_pts     = (last - entry) if direction == 'BUY' else (entry - last)
            total_profit = exit_pts * lot * POINT_VALUE
            result = 'WIN' if total_profit > 0 else 'LOSS'

    total_profit -= COMMISSION
    return result, round(total_profit, 2)


# ============================================================
# DETECTION REGIME MACRO
# ============================================================
def detect_macro_regime(df, idx, window=ATR_WINDOW_MACRO):
    if idx < window:
        return 'NORMAL'
    atr_now  = df['atr_14'].iloc[idx]
    atr_mean = df['atr_14'].iloc[idx - window: idx].mean()
    if atr_mean <= 0:
        return 'NORMAL'
    ratio = atr_now / atr_mean
    if ratio > ATR_NORMAL_HIGH:
        return 'DEFENSIF'
    elif ratio < ATR_NORMAL_LOW:
        return 'AGRESSIF'
    return 'NORMAL'


# ============================================================
# BACKTEST SUR UNE PERIODE
# ============================================================
def run_backtest_period(df, models, start_date, end_date,
                        initial_capital=INITIAL_CAP, label=""):
    df_period = df[(df.index >= start_date) & (df.index <= end_date)].copy()
    if len(df_period) == 0:
        return [], initial_capital, initial_capital

    capital      = initial_capital
    peak_capital = initial_capital
    trades       = []
    daily_trades = {}
    daily_pnl    = {}
    weekly_pnl   = {}
    monthly_pnl  = {}

    for i, (ts, row) in enumerate(df_period.iterrows()):

        # Arret total si capital trop bas
        if capital < STOP_TOTAL:
            log.warning(f"[{label}] ARRET TOTAL — capital: {capital:.2f}$")
            break

        # Drawdown global -> mode recovery (log une seule fois par palier)
        current_dd = (peak_capital - capital) / peak_capital if peak_capital > 0 else 0
        if current_dd >= MAX_DRAWDOWN_STOP:
            dd_key = f"{label}_{int(current_dd * 10)}"
            if not hasattr(run_backtest_period, '_logged'):
                run_backtest_period._logged = set()
            if dd_key not in run_backtest_period._logged:
                log.warning(f"[{label}] MODE RECOVERY — "
                            f"capital: {capital:.2f}$ (DD: {current_dd*100:.1f}%)")
                run_backtest_period._logged.add(dd_key)

        date_str  = str(ts.date())
        week_str  = str(ts.to_period('W'))
        month_str = str(ts.to_period('M'))

        if date_str  not in daily_trades: daily_trades[date_str]  = 0
        if date_str  not in daily_pnl:   daily_pnl[date_str]    = 0.0
        if week_str  not in weekly_pnl:  weekly_pnl[week_str]   = 0.0
        if month_str not in monthly_pnl: monthly_pnl[month_str] = 0.0

        # Circuit breakers
        if daily_trades[date_str] >= MAX_TRADES_DAY:
            continue
        if capital > 0 and daily_pnl[date_str] / capital <= -MAX_DAILY_LOSS:
            continue
        if capital > 0 and weekly_pnl[week_str] / capital <= -MAX_WEEKLY_LOSS:
            continue
        if capital > 0 and monthly_pnl[month_str] / capital <= -MAX_MONTHLY_LOSS:
            continue

        # Heures actives
        hour = row.get('hour', 0)
        if hour not in ACTIVE_HOURS:
            continue

        # Regime
        regime     = row.get('regime', 'RANGE')
        regime_low = regime.lower()

        # Filtre news
        news_state = int(row.get('news_state', 0))
        if news_state == 1:
            continue
        if news_state == 2:
            if regime == 'BEARISH':
                continue
            if regime == 'EXPLOSION' and row.get('atr_ratio', 0) < 2.5:
                continue

        if regime_low not in models:
            continue

        model     = models[regime_low]
        feat_cols = models[f"feat_{regime_low}"]
        avail     = [c for c in feat_cols if c in row.index]
        if not avail:
            continue

        X = row[avail].values.reshape(1, -1)
        try:
            prob_win = float(model.predict_proba(X)[0][1])
        except Exception:
            continue

        atr = row.get('atr_14', 50)
        if atr <= 0:
            continue

        # Detection regime macro
        orig_idx = df.index.get_loc(ts)
        macro    = detect_macro_regime(df, orig_idx)

        # Seuil confiance adaptatif
        threshold = THRESHOLD_RANGE if regime == 'RANGE' else THRESHOLD
        if macro == 'DEFENSIF':
            threshold = max(threshold, 0.70)

        if prob_win < threshold:
            continue

        # Direction
        if regime == 'BULLISH':
            direction = 'BUY'
        elif regime == 'BEARISH':
            direction = 'SELL'
        elif regime == 'RANGE':
            pos = row.get('pos_in_range_lt', row.get('pos_in_range', 0.5))
            direction = 'BUY' if pos < 0.30 else ('SELL' if pos > 0.70 else None)
            if direction is None:
                continue
        else:
            direction = 'BUY' if row.get('momentum_5', 0) > 0 else 'SELL'

        sl_mult = REGIME_PARAMS.get(regime, {}).get('sl', 1.5)
        lot, risk_pct, recovery_mode = calculate_lot(
            capital, peak_capital, atr, sl_mult, prob_win, macro
        )

        result, profit = simulate_trade(row, direction, lot, atr,
                                        df, orig_idx, regime)

        capital += profit
        if capital > peak_capital:
            peak_capital = capital

        daily_trades[date_str]  += 1
        daily_pnl[date_str]    += profit
        weekly_pnl[week_str]   += profit
        monthly_pnl[month_str] += profit

        dd = (peak_capital - capital) / peak_capital * 100 if peak_capital > 0 else 0

        trades.append({
            'date':          ts,
            'regime':        regime,
            'direction':     direction,
            'lot':           lot,
            'confidence':    round(prob_win, 3),
            'risk_pct':      round(risk_pct * 100, 1),
            'result':        result,
            'profit':        profit,
            'capital':       round(capital, 2),
            'drawdown_pct':  round(dd, 2),
            'recovery_mode': recovery_mode,
            'news_state':    news_state,
            'macro_regime':  macro,
        })

    return trades, capital, peak_capital


# ============================================================
# RAPPORT MENSUEL DETAILLE
# ============================================================
def print_monthly_detail(trades, year, initial_cap):
    df_t = pd.DataFrame(trades)
    df_t['date'] = pd.to_datetime(df_t['date'])
    df_t['month'] = df_t['date'].dt.to_period('M')

    df_year = df_t[df_t['date'].dt.year == year]
    if len(df_year) == 0:
        log.info(f"  Aucun trade en {year}")
        return

    log.info(f"\n{'='*70}")
    log.info(f"   RAPPORT MENSUEL DETAILLE — {year}")
    log.info(f"{'='*70}")
    log.info(f"  {'Mois':<10} | {'WR':>6} | {'PF':>5} | {'Trades':>6} | "
             f"{'PnL':>10} | {'Capital':>10} | {'Mode':<10}")
    log.info(f"  {'-'*70}")

    cap_suivi       = initial_cap
    neg_months      = 0
    recovery_months = 0

    for month in sorted(df_year['month'].unique()):
        m = df_year[df_year['month'] == month]
        if len(m) == 0:
            continue

        total    = len(m)
        wins     = (m['result'] == 'WIN').sum()
        wr       = wins / total * 100
        pnl      = m['profit'].sum()
        gp       = m[m['profit'] > 0]['profit'].sum()
        gl       = abs(m[m['profit'] < 0]['profit'].sum())
        pf       = gp / gl if gl > 0 else 9.99
        cap_suivi += pnl

        recovery = m['recovery_mode'].any()
        mode_str = "RECOVERY" if recovery else "NORMAL"

        if pnl < 0:
            neg_months += 1
        if recovery:
            recovery_months += 1

        log.info(f"  {str(month):<10} | {wr:>5.1f}% | {pf:>4.2f} | "
                 f"{total:>6} | {pnl:>+9.2f}$ | {cap_suivi:>9.2f}$ | {mode_str:<10}")

        m_copy = m.copy()
        m_copy['week'] = m_copy['date'].dt.to_period('W')
        for week in sorted(m_copy['week'].unique()):
            w     = m_copy[m_copy['week'] == week]
            wr_w  = (w['result'] == 'WIN').mean() * 100
            pnl_w = w['profit'].sum()
            log.info(f"    Sem {str(week)[:10]} : {wr_w:.0f}% WR | "
                     f"{len(w):>2} trades | {pnl_w:>+7.2f}$")

    log.info(f"\n  Mois negatifs    : {neg_months}/{len(df_year['month'].unique())}")
    log.info(f"  Mois recovery    : {recovery_months}/{len(df_year['month'].unique())}")
    log.info(f"  Capital debut    : {initial_cap:.2f}$")
    log.info(f"  Capital fin {year} : {cap_suivi:.2f}$")
    log.info(f"  Rendement {year}   : {(cap_suivi-initial_cap)/initial_cap*100:+.1f}%")


# ============================================================
# RAPPORT GLOBAL
# ============================================================
def print_report(trades, final_cap, peak_cap, wf_results=None):
    if not trades:
        log.info("Aucun trade")
        return

    df_t   = pd.DataFrame(trades)
    df_t['date'] = pd.to_datetime(df_t['date'])
    total  = len(df_t)
    wins   = (df_t['result'] == 'WIN').sum()
    wr     = wins / total * 100
    pnl    = df_t['profit'].sum()
    max_dd = df_t['drawdown_pct'].max()
    gp     = df_t[df_t['profit'] > 0]['profit'].sum()
    gl     = abs(df_t[df_t['profit'] < 0]['profit'].sum())
    pf     = gp / gl if gl > 0 else 9.99

    log.info("\n" + "=" * 60)
    log.info("   RAPPORT BACKTEST — omBootAI v3.0 Adaptive Risk")
    log.info(f"   {SYMBOL} | Spread {SPREAD}pts | LOT_MIN {LOT_MIN} | POINT {POINT_VALUE}$")
    log.info(f"   MAX_TRADES_DAY : {MAX_TRADES_DAY} | Protection bannissement XM")
    log.info("=" * 60)
    log.info(f"  Capital initial     : {INITIAL_CAP:.2f}$")
    log.info(f"  Capital final       : {final_cap:.2f}$")
    log.info(f"  P&L total           : {pnl:+.2f}$")
    log.info(f"  Rendement           : {(final_cap-INITIAL_CAP)/INITIAL_CAP*100:+.1f}%")
    log.info(f"  Total trades        : {total}")
    log.info(f"  Win Rate            : {wr:.1f}%")
    log.info(f"  Profit Factor       : {pf:.2f}")
    log.info(f"  Max Drawdown        : {max_dd:.1f}%")
    log.info(f"  Profit moyen/trade  : {df_t['profit'].mean():.2f}$")
    log.info(f"  Trades/mois (moy)   : {total/11:.0f}")

    rec = df_t['recovery_mode'].sum()
    log.info(f"  Trades en recovery  : {rec} ({rec/total*100:.1f}%)")

    log.info(f"\n  Par Regime :")
    for regime in ['BULLISH', 'BEARISH', 'RANGE', 'EXPLOSION']:
        r = df_t[df_t['regime'] == regime]
        if len(r) == 0:
            continue
        wr_r  = (r['result'] == 'WIN').mean() * 100
        pnl_r = r['profit'].sum()
        gp_r  = r[r['profit'] > 0]['profit'].sum()
        gl_r  = abs(r[r['profit'] < 0]['profit'].sum())
        pf_r  = gp_r / gl_r if gl_r > 0 else 9.99
        log.info(f"    {regime:<12} : {wr_r:.1f}% WR | PF:{pf_r:.2f} | "
                 f"{len(r):>5} trades | PnL: {pnl_r:+.2f}$")

    log.info(f"\n  Par Regime Macro :")
    for macro in ['NORMAL', 'DEFENSIF', 'AGRESSIF']:
        m = df_t[df_t['macro_regime'] == macro]
        if len(m) == 0:
            continue
        wr_m  = (m['result'] == 'WIN').mean() * 100
        pnl_m = m['profit'].sum()
        gp_m  = m[m['profit'] > 0]['profit'].sum()
        gl_m  = abs(m[m['profit'] < 0]['profit'].sum())
        pf_m  = gp_m / gl_m if gl_m > 0 else 9.99
        log.info(f"    {macro:<12} : {wr_m:.1f}% WR | PF:{pf_m:.2f} | "
                 f"{len(m):>5} trades | PnL: {pnl_m:+.2f}$")

    log.info(f"\n  Par Confiance :")
    for low, high, label in [
        (0.60, 0.70, "2%"),
        (0.70, 0.80, "4%"),
        (0.80, 0.90, "6%"),
        (0.90, 1.01, "8%")
    ]:
        mask = (df_t['confidence'] >= low) & (df_t['confidence'] < high)
        if mask.sum() == 0:
            continue
        wr_c  = (df_t[mask]['result'] == 'WIN').mean() * 100
        pnl_c = df_t[mask]['profit'].sum()
        gp_c  = df_t[mask & (df_t['profit'] > 0)]['profit'].sum()
        gl_c  = abs(df_t[mask & (df_t['profit'] < 0)]['profit'].sum())
        pf_c  = gp_c / gl_c if gl_c > 0 else 9.99
        log.info(f"    {low:.0%}-{high:.0%} (risk {label}) : "
                 f"{wr_c:.1f}% WR | PF:{pf_c:.2f} | "
                 f"{mask.sum():>4} trades | PnL: {pnl_c:+.2f}$")

    if wf_results:
        log.info(f"\n  Walk-Forward Validation :")
        log.info(f"  {'Periode':<12} | {'WR':>6} | {'PF':>5} | "
                 f"{'DD':>6} | {'PnL':>10} | Cap Final")
        log.info(f"  {'-'*62}")
        for wf in wf_results:
            log.info(f"  {wf['periode']:<12} | {wf['wr']:>5.1f}% | "
                     f"{wf['pf']:>4.2f} | {wf['max_dd']:>5.1f}% | "
                     f"{wf['pnl']:>+9.2f}$ | {wf['final_cap']:.2f}$")

    log.info("=" * 60)
    df_t.to_csv("data/backtest_results.csv", index=False)
    log.info("Resultats -> data/backtest_results.csv")


# ============================================================
# WALK-FORWARD
# ============================================================
def run_walk_forward(df, models):
    log.info("\n" + "=" * 60)
    log.info("   WALK-FORWARD VALIDATION")
    log.info("=" * 60)

    periods = [
        ("2022-01-01", "2025-12-31", "2026-01-01", "2026-05-22"),
    ]

    wf_results = []
    for train_start, train_end, test_start, test_end in periods:
        label = f"Test {test_start[:7]}"
        log.info(f"\n  Train: {train_start} -> {train_end}")
        log.info(f"  Test : {test_start} -> {test_end}")

        trades, final_cap, peak_cap = run_backtest_period(
            df, models, test_start, test_end,
            initial_capital=INITIAL_CAP, label=label
        )
        if not trades:
            log.warning(f"  Aucun trade sur {label}")
            continue

        df_t  = pd.DataFrame(trades)
        total = len(df_t)
        wins  = (df_t['result'] == 'WIN').sum()
        wr    = wins / total * 100
        pnl   = df_t['profit'].sum()
        dd    = df_t['drawdown_pct'].max()
        gp    = df_t[df_t['profit'] > 0]['profit'].sum()
        gl    = abs(df_t[df_t['profit'] < 0]['profit'].sum())
        pf    = gp / gl if gl > 0 else 9.99

        log.info(f"  Resultat : {total} trades | WR: {wr:.1f}% | "
                 f"PnL: {pnl:+.2f}$ | PF: {pf:.2f} | DD: {dd:.1f}%")

        wf_results.append({
            'periode':   f"{test_start[:7]}",
            'trades':    total,
            'wr':        round(wr, 1),
            'pnl':       round(pnl, 2),
            'pf':        round(pf, 2),
            'max_dd':    round(dd, 1),
            'final_cap': round(final_cap, 2)
        })

    return wf_results


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    models = load_models()

    log.info("Chargement des features...")
    df = pd.read_csv(FEATURES_PATH, index_col='time', parse_dates=True)
    log.info(f"Total : {len(df)} lignes | {df.index[0]} -> {df.index[-1]}")

    log.info("\n" + "=" * 60)
    log.info(f"   omBootAI v3.0 — Adaptive Risk | {SYMBOL}")
    log.info(f"   Risk : 2%(60-70%) 4%(70-80%) 6%(80-90%) 8%(90%+)")
    log.info(f"   Spread {SPREAD}pts | LOT_MIN {LOT_MIN} | MAX_TRADES {MAX_TRADES_DAY}/jour")
    log.info("=" * 60)

    # Backtest 2025
    log.info("\n--- BACKTEST 2025 (parametres XM Ultra Low reels) ---")
    trades, final_cap, peak_cap = run_backtest_period(
        df, models,
        start_date="2026-01-01",
        end_date="2026-05-22",
        initial_capital=INITIAL_CAP,
        label="2026"
    )

    # Walk-Forward
    wf_results = run_walk_forward(df, models)

    # Rapports
    if trades:
        print_report(trades, final_cap, peak_cap, wf_results)
        print_monthly_detail(trades, 2026, INITIAL_CAP)

    log.info("\nomBootAI v3.0 — Analyse terminee !")