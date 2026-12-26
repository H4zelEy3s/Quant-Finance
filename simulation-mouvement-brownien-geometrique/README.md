# Simulation de Mouvement Brownien Géométrique (GBM)

Ce dossier contient l'implémentation complète de la simulation du mouvement brownien géométrique pour modéliser l'évolution des prix de contrat à terme sur l'énergie.

## Description

La simulation implémente la formule stochastique :
dS_t = μ S_t dt + σ S_t dW_t

où `S_t` est le prix du contrat, `μ` le rendement attendu, et `σ` la volatilité.

## 🚀 Comment exécuter

1. **Installer les dépendances** :
   ```bash
   pip install -r requirements.txt
