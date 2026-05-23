# ============================================================
# omBootAI v3.0 — Monte Carlo Robustness Test
# Bootstrap avec remplacement — 1000 simulations
# Valide la robustesse statistique du bot
# Othmane Boushabi - 2026
# ============================================================

import pandas as pd
import numpy as np
import os
import logging
import warnings
warnings.filterwarnings('ignore')
from datetime import date

os.makedirs("logs", exist_ok=True)
os.makedirs("data/analysis", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(f"logs/monte_carlo_{date.today()}.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger("omBootAI.montecarlo")

RESULTS_PATH  = "data/backtest_results.csv"
N_SIMULATIONS = 1000
INITIAL_CAP   = 500.0
CONFIDENCE    = 0.95


# ============================================================
# CHARGEMENT DES TRADES
# ============================================================
def load_trades():
    log.info(f"Chargement des trades : {RESULTS_PATH}")
    df = pd.read_csv(RESULTS_PATH)
    df['date'] = pd.to_datetime(df['date'])
    log.info(f"Total trades charges : {len(df)}")
    log.info(f"Periode : {df['date'].min().date()} -> {df['date'].max().date()}")
    return df


# ============================================================
# SIMULATION D UNE SEQUENCE — Bootstrap avec remplacement
# ============================================================
def simulate_sequence(profits_sample, initial_cap=INITIAL_CAP):
    """
    Simule une sequence de trades avec lot fixe.
    Bootstrap : chaque simulation tire des trades differents
    avec remplacement pour capturer la variance reelle.
    """
    capital      = initial_cap
    peak_capital = initial_cap
    max_dd       = 0.0
    monthly_pnl  = []
    current_month_pnl = 0.0

    # Normaliser les profits en % du capital initial
    # pour avoir un lot fixe comparable entre simulations
    profits_pct = profits_sample / initial_cap

    for i, pct in enumerate(profits_pct):
        profit = pct * initial_cap
        capital += profit

        if capital <= 0:
            capital = 0
            break

        if capital > peak_capital:
            peak_capital = capital

        dd = (peak_capital - capital) / peak_capital * 100 if peak_capital > 0 else 0
        if dd > max_dd:
            max_dd = dd

        current_month_pnl += profit
        if (i + 1) % 33 == 0:
            monthly_pnl.append(current_month_pnl)
            current_month_pnl = 0.0

    if current_month_pnl != 0:
        monthly_pnl.append(current_month_pnl)

    return capital, max_dd, monthly_pnl


# ============================================================
# MONTE CARLO PRINCIPAL
# ============================================================
def run_monte_carlo(df):
    log.info("\n" + "=" * 60)
    log.info(f"   MONTE CARLO — {N_SIMULATIONS} simulations")
    log.info(f"   Capital initial : {INITIAL_CAP}$")
    log.info(f"   Confiance : {CONFIDENCE*100:.0f}%")
    log.info(f"   Methode : Bootstrap avec remplacement")
    log.info("=" * 60)

    profits  = df['profit'].values
    n_trades = len(profits)

    log.info(f"\nStatistiques des trades originaux :")
    log.info(f"  Nombre trades    : {n_trades}")
    log.info(f"  Profit moyen     : {profits.mean():.2f}$")
    log.info(f"  Profit median    : {np.median(profits):.2f}$")
    log.info(f"  Profit std       : {profits.std():.2f}$")
    log.info(f"  Win Rate         : {(profits > 0).mean()*100:.1f}%")
    log.info(f"  Meilleur trade   : +{profits.max():.2f}$")
    log.info(f"  Pire trade       : {profits.min():.2f}$")

    # Collections des resultats
    final_caps      = []
    max_dds         = []
    neg_months_list = []
    profitable_sims = 0

    log.info(f"\nLancement des {N_SIMULATIONS} simulations...")

    np.random.seed(42)  # Reproductibilite

    for sim in range(N_SIMULATIONS):
        # Bootstrap avec remplacement — trades differents a chaque simulation
        sample = np.random.choice(profits, size=n_trades, replace=True)

        final_cap, max_dd, monthly_pnl = simulate_sequence(sample, INITIAL_CAP)

        final_caps.append(final_cap)
        max_dds.append(max_dd)

        neg_months = sum(1 for m in monthly_pnl if m < 0)
        neg_months_list.append(neg_months)

        if final_cap > INITIAL_CAP:
            profitable_sims += 1

    final_caps      = np.array(final_caps)
    max_dds         = np.array(max_dds)
    neg_months_arr  = np.array(neg_months_list)
    n_months        = len(monthly_pnl)

    # ============================================================
    # RESULTATS
    # ============================================================
    log.info("\n" + "=" * 60)
    log.info("   RESULTATS MONTE CARLO")
    log.info("=" * 60)

    log.info(f"\n  Simulations profitables : {profitable_sims}/{N_SIMULATIONS} "
             f"({profitable_sims/N_SIMULATIONS*100:.1f}%)")

    log.info(f"\n  Capital Final (sur {INITIAL_CAP}$) :")
    log.info(f"    Minimum        : {final_caps.min():.2f}$")
    log.info(f"    Percentile  5% : {np.percentile(final_caps, 5):.2f}$")
    log.info(f"    Percentile 25% : {np.percentile(final_caps, 25):.2f}$")
    log.info(f"    Median         : {np.median(final_caps):.2f}$")
    log.info(f"    Moyenne        : {final_caps.mean():.2f}$")
    log.info(f"    Percentile 75% : {np.percentile(final_caps, 75):.2f}$")
    log.info(f"    Percentile 95% : {np.percentile(final_caps, 95):.2f}$")
    log.info(f"    Maximum        : {final_caps.max():.2f}$")
    log.info(f"    Std            : {final_caps.std():.2f}$")

    log.info(f"\n  Max Drawdown :")
    log.info(f"    Minimum        : {max_dds.min():.1f}%")
    log.info(f"    Percentile  5% : {np.percentile(max_dds, 5):.1f}%")
    log.info(f"    Median         : {np.median(max_dds):.1f}%")
    log.info(f"    Moyenne        : {max_dds.mean():.1f}%")
    log.info(f"    Percentile 95% : {np.percentile(max_dds, 95):.1f}%")
    log.info(f"    Maximum        : {max_dds.max():.1f}%")

    log.info(f"\n  Mois Negatifs (sur ~{n_months} mois) :")
    log.info(f"    Minimum        : {neg_months_arr.min()}")
    log.info(f"    Percentile  5% : {np.percentile(neg_months_arr, 5):.0f}")
    log.info(f"    Median         : {np.median(neg_months_arr):.0f}")
    log.info(f"    Moyenne        : {neg_months_arr.mean():.1f}")
    log.info(f"    Percentile 95% : {np.percentile(neg_months_arr, 95):.0f}")
    log.info(f"    Maximum        : {neg_months_arr.max()}")

    # ============================================================
    # ANALYSE DE ROBUSTESSE
    # ============================================================
    log.info("\n" + "=" * 60)
    log.info("   ANALYSE DE ROBUSTESSE")
    log.info("=" * 60)

    prob_profit    = profitable_sims / N_SIMULATIONS * 100
    prob_dd_ok     = (max_dds < 20).mean() * 100
    prob_double    = (final_caps > INITIAL_CAP * 2).mean() * 100
    prob_lose_half = (final_caps < INITIAL_CAP * 0.5).mean() * 100
    prob_ruin      = (final_caps <= 0).mean() * 100

    log.info(f"\n  Probabilite profitable        : {prob_profit:.1f}%")
    log.info(f"  Probabilite DD < 20%          : {prob_dd_ok:.1f}%")
    log.info(f"  Probabilite de doubler        : {prob_double:.1f}%")
    log.info(f"  Probabilite perdre 50%        : {prob_lose_half:.1f}%")
    log.info(f"  Probabilite ruine totale      : {prob_ruin:.1f}%")

    # Score de robustesse
    score = (prob_profit    * 0.35 +
             prob_dd_ok     * 0.25 +
             prob_double    * 0.25 +
             (100 - prob_lose_half) * 0.15)

    log.info(f"\n  Score Robustesse Global       : {score:.1f}/100")

    if score >= 80:
        verdict = "EXCELLENT — Bot tres robuste, pret pour le live"
    elif score >= 65:
        verdict = "BON — Bot robuste, paper trading recommande"
    elif score >= 50:
        verdict = "MOYEN — Ameliorations necessaires avant le live"
    else:
        verdict = "FAIBLE — Bot pas pret pour le live"

    log.info(f"  Verdict                       : {verdict}")

    # ============================================================
    # SCENARIO WORST CASE
    # ============================================================
    log.info("\n" + "=" * 60)
    log.info("   SCENARIO WORST CASE (Percentile 5%)")
    log.info("=" * 60)

    worst_cap    = np.percentile(final_caps, 5)
    worst_dd     = np.percentile(max_dds, 95)
    worst_months = np.percentile(neg_months_arr, 95)

    log.info(f"  Capital minimum attendu   : {worst_cap:.2f}$")
    log.info(f"  Drawdown maximum attendu  : {worst_dd:.1f}%")
    log.info(f"  Mois negatifs maximum     : {worst_months:.0f}")
    log.info(f"  Sur {INITIAL_CAP}$ initial : "
             f"{'PROFIT' if worst_cap > INITIAL_CAP else 'PERTE'}")

    # ============================================================
    # INTERVALLE DE CONFIANCE 95%
    # ============================================================
    log.info("\n" + "=" * 60)
    log.info("   INTERVALLE DE CONFIANCE 95%")
    log.info("=" * 60)

    ci_low  = np.percentile(final_caps, 2.5)
    ci_high = np.percentile(final_caps, 97.5)
    dd_low  = np.percentile(max_dds, 2.5)
    dd_high = np.percentile(max_dds, 97.5)

    log.info(f"  Capital Final  : [{ci_low:.2f}$ , {ci_high:.2f}$]")
    log.info(f"  Max Drawdown   : [{dd_low:.1f}% , {dd_high:.1f}%]")

    # ============================================================
    # COMPARAISON BACKTEST ORIGINAL
    # ============================================================
    log.info("\n" + "=" * 60)
    log.info("   COMPARAISON BACKTEST ORIGINAL vs MONTE CARLO")
    log.info("=" * 60)

    original_cap = df['capital'].iloc[-1]
    original_dd  = df['drawdown_pct'].max()
    original_wr  = (df['profit'] > 0).mean() * 100

    log.info(f"  {'Metrique':<25} | {'Original':>12} | {'MC Median':>12} | {'MC P5':>12}")
    log.info(f"  {'-'*67}")
    log.info(f"  {'Capital Final':<25} | {original_cap:>11.2f}$ | "
             f"{np.median(final_caps):>11.2f}$ | {np.percentile(final_caps,5):>11.2f}$")
    log.info(f"  {'Max Drawdown':<25} | {original_dd:>11.1f}% | "
             f"{np.median(max_dds):>11.1f}% | {np.percentile(max_dds,95):>11.1f}%")
    log.info(f"  {'Win Rate':<25} | {original_wr:>11.1f}% | {'Variable':>12} | {'Variable':>12}")
    log.info(f"  {'Mois Negatifs':<25} | {'0/35':>12} | "
             f"{np.median(neg_months_arr):>11.0f} | {np.percentile(neg_months_arr,95):>11.0f}")

    log.info("=" * 60)
    log.info("Monte Carlo termine !")

    # Sauvegarder
    results = pd.DataFrame({
        'final_cap':  final_caps,
        'max_dd':     max_dds,
        'neg_months': neg_months_arr
    })
    results.to_csv("data/analysis/monte_carlo_results.csv", index=False)
    log.info("Resultats -> data/analysis/monte_carlo_results.csv")

    return {
        'prob_profit':    round(prob_profit, 1),
        'prob_dd_ok':     round(prob_dd_ok, 1),
        'prob_double':    round(prob_double, 1),
        'prob_lose_half': round(prob_lose_half, 1),
        'prob_ruin':      round(prob_ruin, 1),
        'score':          round(score, 1),
        'verdict':        verdict,
        'median_cap':     round(np.median(final_caps), 2),
        'worst_cap':      round(worst_cap, 2),
        'worst_dd':       round(worst_dd, 1),
        'ci_low':         round(ci_low, 2),
        'ci_high':        round(ci_high, 2)
    }


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    log.info("=" * 60)
    log.info("   omBootAI v3.0 — Monte Carlo Robustness Test")
    log.info("   Bootstrap avec remplacement | 1000 simulations")
    log.info("=" * 60)

    if not os.path.exists(RESULTS_PATH):
        log.error(f"Fichier non trouve : {RESULTS_PATH}")
        log.error("Lance d'abord : python src/backtest.py")
        exit(1)

    df     = load_trades()
    result = run_monte_carlo(df)

    log.info(f"\n  Score Final   : {result['score']}/100")
    log.info(f"  Verdict       : {result['verdict']}")
    log.info(f"  Capital P5    : {result['worst_cap']:.2f}$")
    log.info(f"  IC 95%        : [{result['ci_low']:.2f}$ , {result['ci_high']:.2f}$]")