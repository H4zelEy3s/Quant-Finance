#!/usr/bin/env python3
"""
Simulation d'un mouvement brownien géometrique (GBM) - Version corrigée
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt


def simulate_gbm(S0, mu, sigma, dt, n_steps):
    """Simule une trajectoire unique de mouvement brownien geometrique"""
    dW = np.sqrt(dt) * np.random.randn(n_steps)
    S = S0 * np.exp((mu - 0.5 * sigma**2) * np.arange(n_steps + 1) * dt + 
                    sigma * np.cumsum(dW))
    return S


def simulate_multiple_trajectories(S0, mu, sigma, n_simulations=10000):
    """Simule plusieurs trajectoires"""
    T = 1.0
    n_days = int(252 * T)
    
    S_list = []
    for _ in range(n_simulations):
        dW = np.sqrt(1/252) * np.random.randn(n_days)
        S = S0 * np.exp((mu - 0.5 * sigma**2) * np.arange(n_days + 1)/252 + 
                        sigma * np.cumsum(dW))
        S_list.append(S)
    
    final_prices = np.array([S[-1] for S in S_list])
    return S_list, final_prices


def plot_trajectory(S, title=None):
    """Affiche le graphique"""
    plt.figure(figsize=(12, 6))
    plt.plot(S)
    if not title:
        title = f'Simulation GBM - Prix initial: ${S[0]:.2f}, mu={mu:.3%}, sigma={sigma*100:.1f}%'
    plt.title(title)
    plt.xlabel('Jours (annees 0-1)')
    plt.ylabel('Prix S_t ($/MWh)')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=S[0], color='r', linestyle='--', label=f'Prix initial: ${S[0]:.2f}')
    plt.legend()
    plt.yscale('log')
    plt.tight_layout()
    plt.show()


def main():
    """Fonction principale"""
    
    # Correction : on utilise des f-strings sans % problematic
    parser = argparse.ArgumentParser(
        description="Simulation Mouvement Brownien Geometrique",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # CORRECTION : chaines help sans parenthèses mal formatees
    parser.add_argument("--S0", type=float, default=50.0, 
                        help=f"Prix initial ($) - ex: 50.0")
    parser.add_argument("--mu", type=float, default=0.12, 
                        help=f"Rendement attendu annualise (pourcent) - ex: 0.12 soit 12%")
    parser.add_argument("--sigma", type=float, default=0.30, 
                        help=f"Volatilite annualisee (pourcent) - ex: 0.30 soit 30%")
    parser.add_argument("--threshold", type=float, default=65.0, 
                        help=f"Seuil pour calcul de probabilite ($) - ex: 65.0")
    parser.add_argument("--n_simulations", type=int, default=10000, 
                        help="Nombre de simulations Monte Carlo")
    parser.add_argument("--no-plot", action="store_true", 
                        help="Ne pas afficher les graphiques")
    parser.add_argument("--verbose", "-v", action="store_true", 
                        help="Mode verbose pour plus de details")
    
    args = parser.parse_args()
    
    S0, mu, sigma, threshold, n_simulations, no_plot, verbose = \
        args.S0, args.mu, args.sigma, args.threshold, args.n_simulations, args.no_plot, args.verbose
    
    print("=" * 60)
    print("SIMULATION DU MOUVEMENT BROWNIEEN GÉOMÉTRIQUE (GBM)")
    print("=" * 60)
    
    if verbose:
        print(f"\nParamètres de la simulation :")
        print(f"  Prix initial (S_0)       : ${S0:.2f}")
        print(f"  Rendement attendu (μ)   : {mu*100:.1f}% annualisé")
        print(f"  Volatilité (σ)          : {sigma*100:.1f}% annualisée")
        print(f"  Durée de la simulation  : 1 an")
        print(f"  Pas de temps            : journalier (~252 jours)")
        print(f"  Nombre de simulations   : {n_simulations:,}")
        print(f"  Seuil de référence      : ${threshold:.2f}")
    
    # 1. Simulation d'une seule trajectoire
    single_trajectory = simulate_gbm(S0, mu, sigma, dt=1/252, n_steps=252)
    
    if not no_plot:
        plot_trajectory(single_trajectory)
    
    print(f"\n   Prix initial       : ${single_trajectory[0]:.2f}")
    print(f"   Prix final        : ${single_trajectory[-1]:.2f}")
    if verbose:
        print(f"   Variation relative : {(single_trajectory[-1]/single_trajectory[0] - 1)*100:.1f}%")
    
    # 2. Simulation de plusieurs trajectoires
    all_trajectories, final_prices = simulate_multiple_trajectories(
        S0=S0, mu=mu, sigma=sigma, n_simulations=n_simulations
    )
    
    mean_final_price = np.mean(final_prices)
    std_final_price = np.std(final_prices)
    median_final_price = np.median(final_prices)
    
    if verbose:
        print(f"\nStatistiques des prix finals :")
        print(f"   Prix moyen     : ${mean_final_price:.2f}")
        print(f"   Médiane        : ${median_final_price:.2f}")
        print(f"   Écart-type     : ${std_final_price:.2f}")
    
    # 3. Calcul de la probabilité
    probability_above = np.mean(final_prices > threshold)
    
    if verbose:
        print(f"\nProbabilité de dépasser le seuil (${threshold:.2f}):")
        print(f"   P(S_T > ${threshold:.2f})  = {probability_above*100:.4f}%")
    
    if not no_plot:
        plt.figure(figsize=(10, 5))
        plt.hist(final_prices, bins=30, edgecolor='black', alpha=0.7)
        plt.title(f'Distribution des Prix Finaux (n={n_simulations:,} simulations)', fontsize=12)
        plt.xlabel('Prix final ($/MWh)', fontsize=10)
        plt.ylabel('Nombre de trajectoires', fontsize=10)
        plt.axvline(x=S0, color='blue', linestyle='--', label=f'Prix initial: ${S0:.2f}')
        plt.axvline(x=mean_final_price, color='green', linestyle=':', 
                    label=f'Moyenne: ${mean_final_price:.2f}')
        plt.axvline(x=threshold, color='red', linestyle='--', label=f'Seuil: ${threshold:.2f}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    print("\n" + "=" * 60)
    print("RÉSUMÉ")
    print("=" * 60)
    print(f"""
   • Prix initial (S_0)         : ${S0:.2f}
   • Prix moyen final           : ${mean_final_price:.2f}
   • Médiane finale             : ${median_final_price:.2f}
   • Probabilité > ${threshold:.2f}: {probability_above*100:.4f}%
   • Nombre de simulations      : {n_simulations:,}
    """)


if __name__ == "__main__":
    main()
