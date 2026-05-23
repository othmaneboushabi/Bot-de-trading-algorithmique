# ============================================================
# omBootAI v3.0 — Verification compte XM Ultra Low
# Compte : 345331726 | Server : XMGlobal-MT5 10
# ============================================================

import MetaTrader5 as mt5

MT5_LOGIN    = 345331726
MT5_PASSWORD = "Othmane123@"
MT5_SERVER   = "XMGlobal-MT5 10"
SYMBOL       = "US100Cash#"

mt5.initialize()
result = mt5.login(MT5_LOGIN, MT5_PASSWORD, MT5_SERVER)
print(f"Login OK      : {result}")

if not result:
    print(f"Erreur        : {mt5.last_error()}")
    mt5.shutdown()
    exit(1)

info = mt5.account_info()
print(f"Login         : {info.login}")
print(f"Balance       : {info.balance}$")
print(f"Equity        : {info.equity}$")
print(f"Leverage      : 1:{info.leverage}")
print(f"Server        : {info.server}")
print(f"Currency      : {info.currency}")

mt5.symbol_select(SYMBOL, True)
sym = mt5.symbol_info(SYMBOL)

if sym is None:
    print(f"\nERREUR : Symbole {SYMBOL} non trouve")
    print(f"Erreur MT5 : {mt5.last_error()}")
else:
    print(f"\n--- {SYMBOL} ---")
    print(f"Lot min       : {sym.volume_min}")
    print(f"Lot step      : {sym.volume_step}")
    print(f"Lot max       : {sym.volume_max}")
    print(f"Contract size : {sym.trade_contract_size}")
    print(f"Tick size     : {sym.trade_tick_size}")
    print(f"Tick value    : {sym.trade_tick_value}")
    print(f"Point         : {sym.point}")
    print(f"Spread actuel : {sym.spread} ticks = {sym.spread * sym.point:.2f} pts")
    print(f"Prix actuel   : {sym.ask}")

    pip_value = sym.trade_tick_value / sym.trade_tick_size
    print(f"\n--- Valeur pip ---")
    print(f"1 point avec 0.01 lot = {pip_value * 0.01:.4f}$")
    print(f"1 point avec 0.10 lot = {pip_value * 0.10:.4f}$")
    print(f"1 point avec 1.00 lot = {pip_value * 1.00:.4f}$")

    print(f"\n--- Risk sur 100$ (SL=75pts) ---")
    for lot in [0.01, 0.02, 0.05, 0.10]:
        risk = lot * 75 * pip_value
        pct  = risk / 100 * 100
        print(f"Lot {lot:.2f} -> Risk {risk:.2f}$ ({pct:.1f}%)")

    print(f"\n--- Statut ---")
    print(f"Trading autorise : {sym.trade_mode}")
    print(f"✅ Compte pret pour trader.py")

mt5.shutdown()