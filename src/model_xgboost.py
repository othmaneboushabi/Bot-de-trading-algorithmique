# ============================================================
# omBootAI v3.0 — XGBoost Multi-Regime + Retraining Auto
# Train : 2018-2025 + Fine-tuning 18 derniers mois
# Test  : 2026 isole
# Othmane Boushabi - 2026
# ============================================================

import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import joblib
import os
import json
import logging
import warnings
from datetime import date
warnings.filterwarnings('ignore')

os.makedirs("models", exist_ok=True)
os.makedirs("logs",   exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(f"logs/model_xgb_{date.today()}.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger("omBootAI.xgboost")

FEATURES_PATH  = "data/raw/nasdaq_features_v2.csv"
THRESHOLD      = 0.60
RETRAIN_MONTHS = 18

TARGET_COL = {
    'BULLISH':   'target_bullish',
    'BEARISH':   'target_bearish',
    'RANGE':     'target_range',
    'EXPLOSION': 'target_explosion',
}

FEATURE_COLS = [
    'rsi_7', 'rsi_14', 'rsi_21',
    'atr_14', 'atr_ratio',
    'bb_width', 'bb_pos',
    'macd_hist', 'macd_hist_slope',
    'momentum_5', 'momentum_10', 'momentum_20',
    'volatility_10', 'volatility_20',
    'ema_8_21_cross', 'ema_21_50_cross', 'ema_50_200_cross',
    'adx', 'plus_di', 'minus_di', 'di_diff', 'adx_slope',
    'choppiness', 'regime_code',
    'body_ratio', 'is_bullish',
    'wick_up_ratio', 'wick_dn_ratio', 'is_doji',
    'return_1', 'return_2', 'return_3', 'return_5',
    'volume_rel', 'volume_spike',
    'dist_high_20', 'dist_low_20',
    'hour', 'day_of_week', 'month',
    'sb_london', 'sb_ny_am', 'sb_ny_pm',
    'session_range', 'pos_in_range',
    'is_monday', 'is_friday',
    'fvg_bull', 'fvg_bear',
    'sweep_high', 'sweep_low',
    'hh', 'll', 'hl', 'lh',
    'trend_align',
    'rsi_oversold', 'rsi_overbought', 'rsi_neutral',
    'macd_cross_up', 'macd_cross_down',
    'volatility_squeeze', 'momentum_bull', 'momentum_bear',
    'bull_confluence', 'bear_confluence', 'range_confluence',
    'regime_transition', 'transition_type',
    'regime_change_rate', 'regime_streak', 'transition_prob',
    'seq_slope_50', 'seq_slope_20', 'seq_slope_10',
    'seq_acceleration', 'seq_vol_realized', 'seq_vol_ratio',
    'seq_max_drawdown', 'seq_range_n', 'seq_pos_in_range_n',
    'seq_bull_ratio', 'seq_sentiment', 'seq_streak',
    'seq_vol_sentiment', 'seq_dist_to_high', 'seq_dist_to_low',
    'seq_high_low_ratio', 'seq_rsi_mean', 'seq_rsi_std',
    'seq_adx_mean', 'seq_chop_mean',
    'seq_pct_bullish', 'seq_pct_bearish', 'seq_pct_range',
    'seq_regime_stability', 'seq_vol_trend',
    'seq_vol_spikes', 'seq_vol_price_corr',
]


# ============================================================
# ENSEMBLE MODEL — defini au niveau module pour joblib
# ============================================================
class EnsembleModel:
    """
    Ensemble 70% modele base + 30% modele recent.
    Reduit le concept drift sans perdre la generalisation.
    """
    def __init__(self, base, recent, w_base=0.70, w_recent=0.30):
        self.base         = base
        self.recent       = recent
        self.w_base       = w_base
        self.w_recent     = w_recent
        self.feature_importances_ = base.feature_importances_

    def predict_proba(self, X):
        p_base   = self.base.predict_proba(X)
        p_recent = self.recent.predict_proba(X)
        return self.w_base * p_base + self.w_recent * p_recent


# ============================================================
# CHARGEMENT
# ============================================================
def load_data():
    log.info("Chargement des features...")
    df = pd.read_csv(FEATURES_PATH, index_col='time', parse_dates=True)
    log.info(f"Total : {len(df)} lignes | {df.index[0].date()} -> {df.index[-1].date()}")
    return df


def prepare_regime_data(df, regime):
    target_col = TARGET_COL[regime]
    if target_col not in df.columns:
        return pd.DataFrame(), []

    df_r = df[df['regime'] == regime].copy()
    df_r = df_r[df_r[target_col].notna()].copy()
    df_r['target_bin'] = df_r[target_col].astype(int)

    win  = (df_r['target_bin'] == 1).sum()
    loss = (df_r['target_bin'] == 0).sum()

    if win < 10 or loss < 10:
        return pd.DataFrame(), []

    avail = [c for c in FEATURE_COLS if c in df_r.columns]
    log.info(f"[{regime}] Total: {len(df_r)} | WIN: {win} ({win/len(df_r)*100:.1f}%) | "
             f"LOSS: {loss} ({loss/len(df_r)*100:.1f}%) | Features: {len(avail)}")

    return df_r, avail


# ============================================================
# ENTRAINEMENT XGBoost
# ============================================================
def train_xgb(X_train, y_train, regime='BULLISH', conservative=False):
    n_pos = (y_train == 1).sum()
    n_neg = (y_train == 0).sum()
    scale = max(n_neg / max(n_pos, 1), 0.5)
    scale = min(scale, 3.0)

    if conservative:
        # Parametres plus conservateurs pour le fine-tuning recent
        params = dict(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=15,
            gamma=0.3,
            reg_alpha=1.0,
            reg_lambda=3.0,
        )
    else:
        params = dict(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=10,
            gamma=0.2,
            reg_alpha=0.5,
            reg_lambda=2.0,
        )

    model = XGBClassifier(
        **params,
        scale_pos_weight=scale,
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )
    model.fit(X_train, y_train, verbose=False)
    return model


# ============================================================
# WALK FORWARD
# ============================================================
def walk_forward(df_r, feat_cols, regime):
    log.info(f"[{regime}] Walk-Forward 2022-2025...")

    periods = [
        ("2022-01-01", "2023-06-30", "2023-07-01", "2023-12-31"),
        ("2022-01-01", "2023-12-31", "2024-01-01", "2024-06-30"),
        ("2022-01-01", "2024-06-30", "2024-07-01", "2024-12-31"),
        ("2022-01-01", "2024-12-31", "2025-01-01", "2025-06-30"),
        ("2022-01-01", "2025-06-30", "2025-07-01", "2025-12-31"),
    ]

    results = []

    for train_start, train_end, test_start, test_end in periods:
        X_train = df_r[feat_cols][(df_r.index >= train_start) & (df_r.index <= train_end)]
        y_train = df_r['target_bin'][(df_r.index >= train_start) & (df_r.index <= train_end)]
        X_test  = df_r[feat_cols][(df_r.index >= test_start) & (df_r.index <= test_end)]
        y_test  = df_r['target_bin'][(df_r.index >= test_start) & (df_r.index <= test_end)]

        if len(X_train) < 30 or len(X_test) < 10:
            continue
        if len(y_train.unique()) < 2 or len(y_test.unique()) < 2:
            continue

        model  = train_xgb(X_train, y_train, regime)
        y_prob = model.predict_proba(X_test)[:, 1]

        mask = (y_prob >= THRESHOLD) | (y_prob <= 1 - THRESHOLD)
        if mask.sum() < 5:
            wr60, n60 = 0, 0
        else:
            correct = (
                ((y_prob[mask] >= THRESHOLD)     & (y_test[mask] == 1)).sum() +
                ((y_prob[mask] <= 1 - THRESHOLD) & (y_test[mask] == 0)).sum()
            )
            wr60 = correct / mask.sum() * 100
            n60  = int(mask.sum())

        perf = "BON" if wr60 >= 60 else ("MOYEN" if wr60 >= 55 else "FAIBLE")
        log.info(f"  {test_start} -> {test_end} | "
                 f"Train:{len(X_train):>5} | Test:{len(X_test):>4} | "
                 f"WR60:{wr60:.1f}% ({n60}) | {perf}")

        results.append({'wr60': wr60, 'n60': n60})

    return results


# ============================================================
# EVALUATION 2026
# ============================================================
def evaluate_2026(model, df_r, feat_cols, regime):
    X_test = df_r[feat_cols][df_r.index >= "2026-05-01"]
    y_test = df_r['target_bin'][df_r.index >= "2026-05-01"]

    if len(X_test) < 5 or len(y_test.unique()) < 2:
        log.warning(f"[{regime}] 2026 : donnees insuffisantes")
        return 0, 0

    y_prob = model.predict_proba(X_test)[:, 1]
    mask   = (y_prob >= THRESHOLD) | (y_prob <= 1 - THRESHOLD)

    if mask.sum() < 3:
        return 0, 0

    correct = (
        ((y_prob[mask] >= THRESHOLD)     & (y_test[mask] == 1)).sum() +
        ((y_prob[mask] <= 1 - THRESHOLD) & (y_test[mask] == 0)).sum()
    )
    wr60 = correct / mask.sum() * 100
    n60  = int(mask.sum())

    log.info(f"[{regime}] 2026 FINAL | WR60:{wr60:.1f}% ({n60} trades)")
    return wr60, n60


# ============================================================
# RETRAINING AUTOMATIQUE — Fine-tuning 18 derniers mois
# ============================================================
def retrain_recent(df, regime, feat_cols, base_model, months=RETRAIN_MONTHS):
    target_col = TARGET_COL[regime]
    df_r = df[df['regime'] == regime].copy()
    df_r = df_r[df_r[target_col].notna()].copy()
    df_r['target_bin'] = df_r[target_col].astype(int)

    last_date     = df_r.index.max()
    retrain_start = last_date - pd.DateOffset(months=months)
    df_recent     = df_r[df_r.index >= retrain_start]

    if len(df_recent) < 100:
        log.info(f"[{regime}] Donnees recentes insuffisantes ({len(df_recent)}) — pas de fine-tuning")
        return base_model

    if len(df_recent['target_bin'].unique()) < 2:
        log.info(f"[{regime}] Classes insuffisantes en recent — pas de fine-tuning")
        return base_model

    avail    = [c for c in feat_cols if c in df_recent.columns]
    X_recent = df_recent[avail]
    y_recent = df_recent['target_bin']

    recent_model = train_xgb(X_recent, y_recent, regime, conservative=True)

    log.info(f"[{regime}] Fine-tuning : {len(df_recent)} bougies "
             f"({retrain_start.date()} -> {last_date.date()})")

    return EnsembleModel(base_model, recent_model)


# ============================================================
# PIPELINE COMPLET
# ============================================================
def run_training(enable_retrain=True):
    log.info("=" * 60)
    log.info("   omBootAI v3.0 — XGBoost Multi-Regime")
    log.info(f"   Retraining auto ({RETRAIN_MONTHS} mois) : {'OUI' if enable_retrain else 'NON'}")
    log.info("=" * 60)

    df = load_data()
    regimes  = ['BULLISH', 'BEARISH', 'RANGE', 'EXPLOSION']
    registry = {}

    for regime in regimes:
        log.info(f"\n{'='*60}")
        log.info(f"   REGIME : {regime}")
        log.info(f"{'='*60}")

        df_r, feat_cols = prepare_regime_data(df, regime)
        if len(df_r) < 50:
            continue

        results = walk_forward(df_r, feat_cols, regime)
        if not results:
            continue

        wr_mean = np.mean([r['wr60'] for r in results])
        log.info(f"\n[{regime}] WR60 moy Walk-Forward : {wr_mean:.1f}%")

        # Modele final sur 2018-2025
        X_final = df_r[feat_cols][df_r.index < "2026-05-01"]
        y_final = df_r['target_bin'][df_r.index < "2026-05-01"]

        if len(y_final.unique()) < 2:
            continue

        log.info(f"[{regime}] Modele final | {len(X_final)} trades (2018-2025)")
        base_model = train_xgb(X_final, y_final, regime)

        # Fine-tuning automatique
        if enable_retrain:
            final_model = retrain_recent(df, regime, feat_cols, base_model)
        else:
            final_model = base_model

        # Evaluation 2026
        log.info(f"\n[{regime}] Test 2026 (jamais vu) :")
        wr_2026, n_2026 = evaluate_2026(final_model, df_r, feat_cols, regime)

        # Feature importance depuis le modele base
        base = final_model.base if isinstance(final_model, EnsembleModel) else final_model
        importances = base.feature_importances_
        feat_imp    = sorted(zip(feat_cols, importances), key=lambda x: x[1], reverse=True)
        log.info(f"[{regime}] Top 10 features :")
        for feat, imp in feat_imp[:10]:
            log.info(f"  {feat:<35} : {imp:.4f}")

        # Sauvegarde modele standard (sans fine-tuning) pour backtest historique
        base_path = f"models/xgb_{regime.lower()}.pkl"
        joblib.dump(base_model, base_path)
        joblib.dump(feat_cols,  f"models/feat_cols_{regime.lower()}.pkl")
        log.info(f"[{regime}] Sauvegarde standard -> {base_path}")

        # Sauvegarde modele retraine pour trading live
        if enable_retrain and isinstance(final_model, EnsembleModel):
            retrain_path = f"models/xgb_{regime.lower()}_retrained.pkl"
            joblib.dump(final_model, retrain_path)
            log.info(f"[{regime}] Sauvegarde retrained -> {retrain_path}")

        registry[regime] = {
            'wr_wf':    round(wr_mean, 2),
            'wr_2026':  round(wr_2026, 2),
            'n_2026':   n_2026,
            'n_trades': len(df_r),
            'retrain':  enable_retrain
        }

    # Rapport
    log.info("\n" + "=" * 60)
    log.info("   RAPPORT FINAL")
    log.info("=" * 60)
    log.info(f"  {'Regime':<12} | {'WR WF':>7} | {'WR 2026':>8} | Trades")
    log.info(f"  {'-'*45}")
    for regime, info in registry.items():
        log.info(f"  {regime:<12} | {info['wr_wf']:>6.1f}% | "
                 f"{info['wr_2026']:>7.1f}% | {info['n_trades']:>6}")
    log.info("=" * 60)
    log.info("Entrainement termine !")

    with open("models/xgb_registry.json", 'w') as f:
        json.dump(registry, f, indent=2)

    return registry


if __name__ == "__main__":
    run_training(enable_retrain=False)