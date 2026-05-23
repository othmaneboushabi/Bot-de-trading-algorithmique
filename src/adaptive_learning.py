# ============================================================
# omBootAI v3.0 — Adaptive Learning Mensuel
# Option C : Weighted Training (poids temporels croissants)
# Lance le 1er de chaque mois
# Othmane Boushabi - 2026
# ============================================================

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import joblib
import os
import sys
import json
import logging
import subprocess
import warnings
warnings.filterwarnings('ignore')
from datetime import datetime, date
import pytz

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

os.makedirs("logs",           exist_ok=True)
os.makedirs("models",         exist_ok=True)
os.makedirs("models/backup",  exist_ok=True)
os.makedirs("data/raw",       exist_ok=True)
os.makedirs("data/analysis",  exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(f"logs/adaptive_{date.today()}.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger("omBootAI.adaptive")

# ============================================================
# CONFIGURATION
# ============================================================
MT5_LOGIN    = 1301426557
MT5_PASSWORD = "Othmane123@"
MT5_SERVER   = "XMGlobal-MT5 6"
SYMBOL       = "US100Cash"
TIMEFRAME    = mt5.TIMEFRAME_M5

RAW_PATH      = "data/raw/nasdaq_combined_full.csv"
FEATURES_PATH = "data/raw/nasdaq_features_v2.csv"
RESULTS_PATH  = "data/backtest_results.csv"

# Seuils de validation
MIN_WR_THRESHOLD = 0.60
MIN_PF_THRESHOLD = 1.50
MAX_DD_THRESHOLD = 0.25

# Poids temporels (Option C — Hedge Fund style)
YEAR_WEIGHTS = {
    2018: 1.0,
    2019: 1.0,
    2020: 1.5,
    2021: 1.0,
    2022: 2.0,
    2023: 2.5,
    2024: 3.0,
    2025: 3.5,
    2026: 4.0,
}


# ============================================================
# ETAPE 1 — CONNEXION MT5
# ============================================================
def connect_mt5():
    log.info("Connexion MT5...")
    if not mt5.initialize():
        log.error(f"Echec init : {mt5.last_error()}")
        return False
    if not mt5.login(MT5_LOGIN, MT5_PASSWORD, MT5_SERVER):
        log.error(f"Echec login : {mt5.last_error()}")
        mt5.shutdown()
        return False
    info = mt5.account_info()
    log.info(f"Connecte : {info.login} | {info.server}")
    return True


# ============================================================
# ETAPE 2 — TELECHARGEMENT NOUVELLES DONNEES
# ============================================================
def download_new_data():
    log.info("\n" + "=" * 50)
    log.info("   ETAPE 1 : Telechargement nouvelles donnees")
    log.info("=" * 50)

    df_existing = pd.read_csv(RAW_PATH, index_col='time', parse_dates=True)
    last_date   = df_existing.index.max()
    log.info(f"Derniere bougie : {last_date}")

    utc       = pytz.utc
    start     = last_date.to_pydatetime()
    end       = datetime.now(utc)
    start_utc = start.replace(tzinfo=utc) if start.tzinfo is None else start

    mt5.symbol_select(SYMBOL, True)
    rates = mt5.copy_rates_range(SYMBOL, TIMEFRAME, start_utc, end)

    if rates is None or len(rates) == 0:
        log.warning("Aucune nouvelle donnee disponible")
        return 0

    df_new = pd.DataFrame(rates)
    df_new['time'] = pd.to_datetime(df_new['time'], unit='s')
    df_new.set_index('time', inplace=True)
    df_new.rename(columns={
        'open': 'Open', 'high': 'High',
        'low': 'Low', 'close': 'Close',
        'tick_volume': 'Volume'
    }, inplace=True)
    df_new = df_new[['Open', 'High', 'Low', 'Close', 'Volume']]

    cols        = ['Open', 'High', 'Low', 'Close', 'Volume']
    df_existing = df_existing[[c for c in cols if c in df_existing.columns]]
    df_combined = pd.concat([df_existing, df_new])
    df_combined = df_combined[~df_combined.index.duplicated(keep='last')]
    df_combined.sort_index(inplace=True)

    nouvelles = len(df_combined) - len(df_existing)
    log.info(f"Nouvelles bougies : {nouvelles}")
    log.info(f"Dataset final     : {len(df_combined)} bougies")
    log.info(f"Jusqu'au          : {df_combined.index.max()}")

    if nouvelles > 0:
        df_combined.to_csv(RAW_PATH)
        log.info(f"Sauvegarde -> {RAW_PATH}")

    return nouvelles


# ============================================================
# ETAPE 3 — BACKUP DES MODELES ACTUELS
# ============================================================
def backup_models():
    log.info("\n" + "=" * 50)
    log.info("   ETAPE 2 : Backup des modeles actuels")
    log.info("=" * 50)

    import shutil
    backup_date = date.today().strftime("%Y%m%d")
    regimes     = ['bullish', 'bearish', 'range', 'explosion']

    for regime in regimes:
        for prefix, suffix in [('xgb', '.pkl'), ('feat_cols', '.pkl')]:
            src = f"models/{prefix}_{regime}{suffix}"
            dst = f"models/backup/{prefix}_{regime}_{backup_date}{suffix}"
            if os.path.exists(src):
                shutil.copy2(src, dst)
                log.info(f"  Backup : {src} -> {dst}")

    metrics = get_current_metrics()
    with open(f"models/backup/metrics_{backup_date}.json", 'w') as f:
        json.dump(metrics, f, indent=2)

    log.info(f"  Metriques sauvegardes -> models/backup/metrics_{backup_date}.json")
    return backup_date


# ============================================================
# ETAPE 4 — CALCUL POIDS TEMPORELS (Option C)
# ============================================================
def compute_sample_weights(df):
    years   = df.index.year
    weights = np.ones(len(df))

    for year, weight in YEAR_WEIGHTS.items():
        mask = (years == year)
        weights[mask] = weight

    weights = weights / weights.mean()

    log.info("Poids temporels :")
    for year in sorted(YEAR_WEIGHTS.keys()):
        n = (years == year).sum()
        if n > 0:
            log.info(f"  {year} : poids {YEAR_WEIGHTS[year]:.1f} | {n} bougies")

    return weights


# ============================================================
# ETAPE 5 — PIPELINE FEATURES
# ============================================================
def run_pipeline():
    log.info("\n" + "=" * 50)
    log.info("   ETAPE 3 : Pipeline features")
    log.info("=" * 50)

    # data_pipeline.py supprime — on part directement des features
    scripts = [
        ("features.py",          "Feature engineering"),
        ("features_sequence.py", "Features sequentielles"),
        ("news_calendar.py",     "Filtre news macro"),
    ]

    for script, desc in scripts:
        log.info(f"\n  Running : {desc}...")
        result = subprocess.run(
            [sys.executable, f"src/{script}"],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            log.error(f"  ERREUR {script} :\n{result.stderr[-300:]}")
            return False
        log.info(f"  OK : {desc}")

    return True


# ============================================================
# ETAPE 6 — REENTRAINEMENT AVEC POIDS TEMPORELS
# ============================================================
def retrain_with_weights():
    log.info("\n" + "=" * 50)
    log.info("   ETAPE 4 : Reentrainement avec poids temporels")
    log.info("=" * 50)

    from xgboost import XGBClassifier

    log.info("Chargement features...")
    df = pd.read_csv(FEATURES_PATH, index_col='time', parse_dates=True)
    log.info(f"Total : {len(df)} lignes | {df.index[0].date()} -> {df.index[-1].date()}")

    weights = compute_sample_weights(df)

    TARGET_COL = {
        'BULLISH':   'target_bullish',
        'BEARISH':   'target_bearish',
        'RANGE':     'target_range',
        'EXPLOSION': 'target_explosion',
    }

    registry = {}

    for regime in ['BULLISH', 'BEARISH', 'RANGE', 'EXPLOSION']:
        log.info(f"\n  Regime : {regime}")
        target_col = TARGET_COL[regime]

        if target_col not in df.columns:
            continue

        df_r = df[df['regime'] == regime].copy()
        df_r = df_r[df_r[target_col].notna()].copy()
        df_r['target_bin'] = df_r[target_col].astype(int)

        if len(df_r) < 100:
            continue

        feat_path = f"models/feat_cols_{regime.lower()}.pkl"
        if not os.path.exists(feat_path):
            log.warning(f"  feat_cols manquant pour {regime}")
            continue

        feat_cols = joblib.load(feat_path)
        avail     = [c for c in feat_cols if c in df_r.columns]

        if len(avail) < 50:
            log.warning(f"  Trop peu de features : {len(avail)}")
            continue

        train_end = df_r.index.max() - pd.DateOffset(months=1)
        X_train   = df_r[avail][df_r.index <= train_end]
        y_train   = df_r['target_bin'][df_r.index <= train_end]

        df_weights = pd.Series(weights, index=df.index)
        w_train    = df_weights.reindex(X_train.index).fillna(1.0).values

        if len(y_train.unique()) < 2:
            continue

        n_pos = (y_train == 1).sum()
        n_neg = (y_train == 0).sum()
        scale = min(n_neg / max(n_pos, 1), 3.0)

        log.info(f"  Train : {len(X_train)} trades | WIN:{n_pos} | LOSS:{n_neg}")

        model = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=10,
            gamma=0.2,
            reg_alpha=0.5,
            reg_lambda=2.0,
            scale_pos_weight=scale,
            eval_metric='logloss',
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )

        model.fit(X_train, y_train, sample_weight=w_train, verbose=False)

        # Evaluation OOS (dernier mois)
        X_test = df_r[avail][df_r.index > train_end]
        y_test = df_r['target_bin'][df_r.index > train_end]
        wr_oos = 0

        if len(X_test) > 5 and len(y_test.unique()) >= 2:
            probs = model.predict_proba(X_test)[:, 1]
            mask  = probs >= 0.60
            if mask.sum() > 3:
                preds  = (probs[mask] >= 0.60).astype(int)
                wr_oos = (preds == y_test[mask].values).mean() * 100
                log.info(f"  WR OOS : {wr_oos:.1f}% sur {mask.sum()} trades")

        model_path = f"models/xgb_{regime.lower()}.pkl"
        joblib.dump(model, model_path)
        log.info(f"  Modele sauvegarde -> {model_path}")

        registry[regime] = {
            'wr_oos': round(float(wr_oos), 1),
            'n_train': int(len(X_train)),
            'n_test':  int(len(X_test)),
            'date':    str(date.today())
        }

    with open("models/adaptive_registry.json", 'w') as f:
        json.dump(registry, f, indent=2)

    log.info("\nReentrainement termine !")
    return registry


# ============================================================
# ETAPE 7 — VALIDATION
# ============================================================
def validate_new_models():
    log.info("\n" + "=" * 50)
    log.info("   ETAPE 5 : Validation nouveaux modeles")
    log.info("=" * 50)

    if not os.path.exists(RESULTS_PATH):
        log.warning("backtest_results.csv manquant — validation ignoree")
        return True, {}

    df_trades = pd.read_csv(RESULTS_PATH)
    df_trades['date'] = pd.to_datetime(df_trades['date'])

    cutoff    = df_trades['date'].max() - pd.DateOffset(months=3)
    df_recent = df_trades[df_trades['date'] >= cutoff]

    if len(df_recent) < 30:
        log.warning(f"Trop peu de trades recents : {len(df_recent)}")
        return True, {}

    wins  = (df_recent['profit'] > 0).sum()
    total = len(df_recent)
    wr    = wins / total
    gp    = df_recent[df_recent['profit'] > 0]['profit'].sum()
    gl    = abs(df_recent[df_recent['profit'] < 0]['profit'].sum())
    pf    = gp / gl if gl > 0 else 9.99
    dd    = df_recent['drawdown_pct'].max() / 100

    metrics = {
        'wr':     round(float(wr), 3),
        'pf':     round(float(pf), 2),
        'dd':     round(float(dd), 3),
        'trades': int(total)
    }

    log.info(f"\n  WR : {wr*100:.1f}% (min {MIN_WR_THRESHOLD*100:.0f}%)")
    log.info(f"  PF : {pf:.2f} (min {MIN_PF_THRESHOLD:.2f})")
    log.info(f"  DD : {dd*100:.1f}% (max {MAX_DD_THRESHOLD*100:.0f}%)")

    ok_wr = wr >= MIN_WR_THRESHOLD
    ok_pf = pf >= MIN_PF_THRESHOLD
    ok_dd = dd <= MAX_DD_THRESHOLD
    valid = ok_wr and ok_pf and ok_dd

    log.info(f"\n  WR OK : {'OUI' if ok_wr else 'NON'}")
    log.info(f"  PF OK : {'OUI' if ok_pf else 'NON'}")
    log.info(f"  DD OK : {'OUI' if ok_dd else 'NON'}")
    log.info(f"  DECISION : {'DEPLOYER' if valid else 'ROLLBACK'}")

    return valid, metrics


# ============================================================
# ETAPE 8 — ROLLBACK
# ============================================================
def rollback_models(backup_date):
    log.info("\n" + "=" * 50)
    log.info("   ROLLBACK — Restauration anciens modeles")
    log.info("=" * 50)

    import shutil
    regimes = ['bullish', 'bearish', 'range', 'explosion']

    for regime in regimes:
        for prefix in ['xgb', 'feat_cols']:
            backup = f"models/backup/{prefix}_{regime}_{backup_date}.pkl"
            target = f"models/{prefix}_{regime}.pkl"
            if os.path.exists(backup):
                shutil.copy2(backup, target)
                log.info(f"  Restaure : {target}")

    log.info("  Rollback termine")


# ============================================================
# METRIQUES ACTUELLES
# ============================================================
def get_current_metrics():
    if not os.path.exists(RESULTS_PATH):
        return {}

    df = pd.read_csv(RESULTS_PATH)
    df['date'] = pd.to_datetime(df['date'])
    cutoff     = df['date'].max() - pd.DateOffset(months=3)
    df_recent  = df[df['date'] >= cutoff]

    if len(df_recent) < 10:
        return {}

    wins  = (df_recent['profit'] > 0).sum()
    total = len(df_recent)
    wr    = wins / total
    gp    = df_recent[df_recent['profit'] > 0]['profit'].sum()
    gl    = abs(df_recent[df_recent['profit'] < 0]['profit'].sum())
    pf    = gp / gl if gl > 0 else 9.99
    dd    = df_recent['drawdown_pct'].max() / 100

    return {
        'wr':     round(float(wr), 3),
        'pf':     round(float(pf), 2),
        'dd':     round(float(dd), 3),
        'trades': int(total),
        'date':   str(date.today())
    }


# ============================================================
# RAPPORT MENSUEL
# ============================================================
def print_monthly_report(nouvelles, registry, valid, metrics, backup_date):
    log.info("\n" + "=" * 60)
    log.info("   RAPPORT ADAPTIVE LEARNING MENSUEL")
    log.info(f"   Date : {date.today()}")
    log.info("=" * 60)
    log.info(f"\n  Nouvelles bougies : {nouvelles}")
    log.info(f"  Backup date       : {backup_date}")

    if registry:
        log.info("\n  WR OOS par regime :")
        for regime, info in registry.items():
            log.info(f"    {regime:<12} : {info['wr_oos']:.1f}% | "
                     f"Train:{info['n_train']} | Test:{info['n_test']}")

    if metrics:
        log.info("\n  Validation 3 derniers mois :")
        log.info(f"    WR : {metrics['wr']*100:.1f}%")
        log.info(f"    PF : {metrics['pf']:.2f}")
        log.info(f"    DD : {metrics['dd']*100:.1f}%")

    log.info(f"\n  Decision : {'DEPLOYE' if valid else 'ROLLBACK effectue'}")

    report = {
        'date':      str(date.today()),
        'nouvelles': int(nouvelles),
        'registry':  registry,
        'metrics':   metrics,
        'deployed':  bool(valid),
        'backup':    str(backup_date)
    }

    report_path = f"data/analysis/adaptive_report_{date.today()}.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    log.info(f"\n  Rapport -> {report_path}")
    log.info("=" * 60)


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    log.info("=" * 60)
    log.info("   omBootAI v3.0 — Adaptive Learning Mensuel")
    log.info(f"   Date : {date.today()}")
    log.info("=" * 60)

    mt5_ok = connect_mt5()

    try:
        # 1. Telecharger nouvelles donnees
        if mt5_ok:
            nouvelles = download_new_data()
        else:
            log.warning("MT5 non disponible — dataset existant utilise")
            nouvelles = 0

        # 2. Backup modeles
        backup_date = backup_models()

        # 3. Pipeline features
        pipeline_ok = run_pipeline()
        if not pipeline_ok:
            log.error("Echec pipeline — rollback")
            rollback_models(backup_date)
            sys.exit(1)

        # 4. Reentrainement
        registry = retrain_with_weights()

        # 5. Validation
        valid, metrics = validate_new_models()

        # 6. Decision
        if not valid:
            log.warning("Validation echouee — rollback")
            rollback_models(backup_date)
        else:
            log.info("Validation OK — nouveaux modeles deployes")

        # 7. Rapport
        print_monthly_report(nouvelles, registry, valid, metrics, backup_date)

    finally:
        if mt5_ok:
            mt5.shutdown()
            log.info("MT5 deconnecte")

    log.info("\nomBootAI v3.0 — Adaptive Learning termine !")