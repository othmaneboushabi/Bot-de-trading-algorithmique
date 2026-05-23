# ============================================================
# omBootAI v3.0 — Rapport Journalier
# Lit depuis MT5 (positions/historique) + logs trader
# Othmane Boushabi - 2026
# ============================================================

import MetaTrader5 as mt5
import pandas as pd
import os
import sys
import logging
from datetime import datetime, timedelta
import pytz

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger("omBootAI.rapport")

# ============================================================
# CONFIGURATION
# ============================================================
MT5_LOGIN    = 345331726
MT5_PASSWORD = "Othmane123@"
MT5_SERVER   = "XMGlobal-MT5 10"
SYMBOL       = "US100Cash#"
MAGIC_NUMBER = 20260523

RESULTS_PATH = "data/backtest_results.csv"
LOGS_DIR     = "logs"


# ============================================================
# CONNEXION MT5
# ============================================================
def connect():
    mt5.initialize()
    if not mt5.login(MT5_LOGIN, MT5_PASSWORD, MT5_SERVER):
        log.error(f"Login echoue : {mt5.last_error()}")
        return False
    return True


# ============================================================
# RAPPORT COMPTE
# ============================================================
def rapport_compte():
    info = mt5.account_info()
    print("\n" + "=" * 55)
    print("   COMPTE XM — US100Cash#")
    print("=" * 55)
    print(f"  Login      : {info.login}")
    print(f"  Server     : {info.server}")
    print(f"  Balance    : {info.balance:.2f}$")
    print(f"  Equity     : {info.equity:.2f}$")
    print(f"  Profit     : {info.profit:+.2f}$")
    print(f"  Margin     : {info.margin:.2f}$")
    print(f"  Free margin: {info.margin_free:.2f}$")
    print(f"  Leverage   : 1:{info.leverage}")
    return info.balance, info.equity


# ============================================================
# POSITIONS OUVERTES
# ============================================================
def rapport_positions():
    positions = mt5.positions_get(symbol=SYMBOL)
    ombootai  = [p for p in positions if p.magic == MAGIC_NUMBER] if positions else []

    print("\n" + "=" * 55)
    print(f"   POSITIONS OUVERTES ({len(ombootai)} omBootAI)")
    print("=" * 55)

    if not ombootai:
        print("  Aucune position ouverte")
        return 0.0

    total_profit = 0.0
    for p in ombootai:
        direction = "BUY " if p.type == 0 else "SELL"
        profit    = p.profit
        total_profit += profit
        print(f"  {direction} | {p.volume} lot | "
              f"Open:{p.price_open:.2f} | "
              f"Cur:{p.price_current:.2f} | "
              f"SL:{p.sl:.2f} | TP:{p.tp:.2f} | "
              f"PnL:{profit:+.2f}$ | "
              f"{p.comment}")

    print(f"\n  Total PnL ouvert : {total_profit:+.2f}$")
    return total_profit


# ============================================================
# HISTORIQUE TRADES — AUJOURD'HUI
# ============================================================
def rapport_historique_jour():
    utc   = pytz.utc
    now   = datetime.now(utc)
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)

    deals = mt5.history_deals_get(today, now)
    if deals is None:
        deals = []

    # Filtrer omBootAI uniquement
    ombootai_deals = [d for d in deals
                      if d.magic == MAGIC_NUMBER and d.entry == 1]  # entry=1 = fermeture

    print("\n" + "=" * 55)
    print(f"   TRADES AUJOURD'HUI ({now.strftime('%d/%m/%Y')})")
    print("=" * 55)

    if not ombootai_deals:
        print("  Aucun trade ferme aujourd'hui")
        return 0, 0, 0.0

    wins   = 0
    losses = 0
    pnl    = 0.0

    for d in ombootai_deals:
        result = "WIN " if d.profit > 0 else "LOSS"
        t      = datetime.fromtimestamp(d.time, tz=utc)
        print(f"  {result} | {d.symbol} | "
              f"Vol:{d.volume} | "
              f"PnL:{d.profit:+.2f}$ | "
              f"{t.strftime('%H:%M')} UTC | "
              f"{d.comment}")
        if d.profit > 0:
            wins += 1
        else:
            losses += 1
        pnl += d.profit

    total = wins + losses
    wr    = wins / total * 100 if total > 0 else 0

    print(f"\n  Total : {total} trades | "
          f"WR : {wr:.1f}% | "
          f"PnL : {pnl:+.2f}$")

    return wins, losses, pnl


# ============================================================
# HISTORIQUE TRADES — CETTE SEMAINE
# ============================================================
def rapport_historique_semaine():
    utc        = pytz.utc
    now        = datetime.now(utc)
    week_start = now - timedelta(days=now.weekday())
    week_start = week_start.replace(hour=0, minute=0, second=0, microsecond=0)

    deals = mt5.history_deals_get(week_start, now)
    if deals is None:
        deals = []

    ombootai_deals = [d for d in deals
                      if d.magic == MAGIC_NUMBER and d.entry == 1]

    print("\n" + "=" * 55)
    print(f"   TRADES CETTE SEMAINE")
    print("=" * 55)

    if not ombootai_deals:
        print("  Aucun trade cette semaine")
        return

    wins   = sum(1 for d in ombootai_deals if d.profit > 0)
    losses = sum(1 for d in ombootai_deals if d.profit <= 0)
    pnl    = sum(d.profit for d in ombootai_deals)
    total  = wins + losses
    wr     = wins / total * 100 if total > 0 else 0

    gp = sum(d.profit for d in ombootai_deals if d.profit > 0)
    gl = abs(sum(d.profit for d in ombootai_deals if d.profit <= 0))
    pf = gp / gl if gl > 0 else 9.99

    print(f"  Trades : {total}")
    print(f"  Win    : {wins} | Loss : {losses}")
    print(f"  WR     : {wr:.1f}%")
    print(f"  PF     : {pf:.2f}")
    print(f"  PnL    : {pnl:+.2f}$")


# ============================================================
# HISTORIQUE TRADES — CE MOIS
# ============================================================
def rapport_historique_mois():
    utc         = pytz.utc
    now         = datetime.now(utc)
    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)

    deals = mt5.history_deals_get(month_start, now)
    if deals is None:
        deals = []

    ombootai_deals = [d for d in deals
                      if d.magic == MAGIC_NUMBER and d.entry == 1]

    print("\n" + "=" * 55)
    print(f"   TRADES CE MOIS ({now.strftime('%B %Y')})")
    print("=" * 55)

    if not ombootai_deals:
        print("  Aucun trade ce mois")
        return

    wins   = sum(1 for d in ombootai_deals if d.profit > 0)
    losses = sum(1 for d in ombootai_deals if d.profit <= 0)
    pnl    = sum(d.profit for d in ombootai_deals)
    total  = wins + losses
    wr     = wins / total * 100 if total > 0 else 0

    gp = sum(d.profit for d in ombootai_deals if d.profit > 0)
    gl = abs(sum(d.profit for d in ombootai_deals if d.profit <= 0))
    pf = gp / gl if gl > 0 else 9.99

    # Meilleur et pire trade
    profits = [d.profit for d in ombootai_deals]
    best    = max(profits)
    worst   = min(profits)

    print(f"  Trades      : {total}")
    print(f"  Win / Loss  : {wins} / {losses}")
    print(f"  Win Rate    : {wr:.1f}%")
    print(f"  Profit Fact : {pf:.2f}")
    print(f"  PnL total   : {pnl:+.2f}$")
    print(f"  Meilleur    : {best:+.2f}$")
    print(f"  Pire        : {worst:+.2f}$")
    print(f"  Moy/trade   : {pnl/total:+.2f}$")


# ============================================================
# ETAT DU BOT (dernier log)
# ============================================================
def rapport_bot_status():
    print("\n" + "=" * 55)
    print("   STATUT BOT")
    print("=" * 55)

    today    = datetime.now().strftime("%Y%m%d")
    log_path = f"{LOGS_DIR}/trader_{today}.log"

    if not os.path.exists(log_path):
        print(f"  Log introuvable : {log_path}")
        print("  Bot non lance aujourd'hui")
        return

    with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()

    if not lines:
        print("  Log vide")
        return

    # Derniere ligne active
    last_lines = [l.strip() for l in lines[-20:] if l.strip()]

    print(f"  Log : {log_path}")
    print(f"  Derniere activite :")
    for line in last_lines[-5:]:
        print(f"    {line}")

    # Compter trades dans le log
    trades_exec = sum(1 for l in lines if "Ordre execute" in l)
    trades_skip = sum(1 for l in lines if "Skip" in l)
    errors      = sum(1 for l in lines if "ERROR" in l or "ERREUR" in l)

    print(f"\n  Ordres executes : {trades_exec}")
    print(f"  Bougies skippees: {trades_skip}")
    print(f"  Erreurs         : {errors}")


# ============================================================
# RESUME FINAL
# ============================================================
def resume(balance, equity, wins, losses, pnl_jour):
    total = wins + losses
    wr    = wins / total * 100 if total > 0 else 0

    print("\n" + "=" * 55)
    print("   RESUME JOURNALIER omBootAI v3.0")
    print(f"   {datetime.now().strftime('%d/%m/%Y %H:%M')}")
    print("=" * 55)
    print(f"  Balance         : {balance:.2f}$")
    print(f"  Equity          : {equity:.2f}$")
    print(f"  Trades jour     : {total}")
    print(f"  Win Rate jour   : {wr:.1f}%")
    print(f"  PnL jour        : {pnl_jour:+.2f}$")
    print("=" * 55)


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("   omBootAI v3.0 — Rapport Journalier")
    print(f"   {datetime.now().strftime('%A %d/%m/%Y %H:%M')}")
    print("=" * 55)

    if not connect():
        print("Impossible de se connecter a MT5")
        sys.exit(1)

    try:
        balance, equity   = rapport_compte()
        rapport_positions()
        wins, losses, pnl = rapport_historique_jour()
        rapport_historique_semaine()
        rapport_historique_mois()
        rapport_bot_status()
        resume(balance, equity, wins, losses, pnl)

    finally:
        mt5.shutdown()