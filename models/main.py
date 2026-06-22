# =============================================================================
# main.py — Évaluation Globale du Projet PFE (Soutenance)
# =============================================================================
"""
MODULE 7 : Simulation Principale et Calcul des Métriques
--------------------------------------------------------
Exécute le pipeline complet :
  1. Génération du canal spatial réaliste (Couplage, Doppler, Multipath, Jamming).
  2. Traitement Classique (OMP standard).
  3. Traitement par IA Guidée (LightweightDOAPredictor pilotant l'OMP).
  4. Calcul et affichage des métriques de validation du cahier des charges.

Exécution : python main.py
"""

import sys
import os
import time
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import NUM_ANTENNAS
from core.antenna import Antenna
from core.channel import Channel
from core.beamformers import omp_full, features
from models.ai_omp import LightweightDOAPredictor, ai_guided_omp

# =============================================================================
# FONCTIONS DE MÉTRIQUES
# =============================================================================
def calculate_sinr(w: np.ndarray, Xs: np.ndarray, Xi: np.ndarray, Xn: np.ndarray) -> float:
    """Calcule le Rapport Signal sur Brouillage + Bruit en dB après formation de faisceau."""
    Ps = np.mean(np.abs(Xs @ w)**2)
    Pi = np.mean(np.abs(Xi @ w)**2)
    Pn = np.mean(np.abs(Xn @ w)**2)
    return float(10 * np.log10(Ps / (Pi + Pn + 1e-12)))

def calculate_r2(y_true: list, y_pred: list) -> float:
    """Calcule le coefficient de détermination R²."""
    y_t = np.array(y_true)
    y_p = np.array(y_pred)
    ss_res = np.sum((y_t - y_p) ** 2)
    ss_tot = np.sum((y_t - np.mean(y_t)) ** 2)
    if ss_tot == 0:
        return 1.0
    return float(1 - (ss_res / ss_tot))

# =============================================================================
# SIMULATION PRINCIPALE
# =============================================================================
def main():
    os.makedirs("results", exist_ok=True)
    print("="*75)
    print("🚀 ÉVALUATION FINALE PFE : Formation de Faisceaux Adaptative par IA sur FPGA")
    print("="*75)

    # -------------------------------------------------------------------------
    # PHASE 1 : Initialisation de l'Environnement (Les modules 1, 2, 3)
    # -------------------------------------------------------------------------
    print("\n[1] Initialisation Matérielle et Physique...")
    ant = Antenna(M=NUM_ANTENNAS, mutual_coupling=True)
    chan = Channel(ant, K_db=3.0)
    D, angles_grid = ant.dictionary()
    
    # -------------------------------------------------------------------------
    # PHASE 2 : "Pré-entraînement" de l'IA (Simulation rapide du module 6 - FedAvg)
    # -------------------------------------------------------------------------
    print("[2] Entraînement de l'IA Légère (Simulation post-FedAvg)...")
    input_dim = 3 * NUM_ANTENNAS
    ai_model = LightweightDOAPredictor(input_dim)
    
    # Génération d'un mini-dataset pour chauffer le modèle
    X_train_f = []
    y_train = []
    s_train = np.ones(200, dtype=np.complex64)
    for _ in range(50):
        ang = np.random.uniform(-40, 40)
        X_tmp, _ = chan.simulate(s_train, ang, snr_db=15, jamming=False)
        X_train_f.append(features(X_tmp, NUM_ANTENNAS))
        y_train.append(ang)
        
    # On simule la convergence atteinte grâce à l'apprentissage fédéré
    ai_model.train_local(X_train_f, y_train, learning_rate=0.05, epochs=30)
    print("    -> Modèle IA prêt. Poids déployés virtuellement sur le FPGA.")

    # -------------------------------------------------------------------------
    # PHASE 3 : Scénario de Test Extrême (La validation du sujet)
    # -------------------------------------------------------------------------
    print("\n[3] Lancement du Scénario d'Évaluation (Bruit + Brouillage Fort)")
    N_TESTS = 20
    
    # Initialisation des compteurs de métriques
    metrics = {
        "mse_classique": [], "mse_ia": [],
        "sinr_classique": [], "sinr_ia": [],
        "temps_classique": [], "temps_ia": [],
        "atomes_classique": [], "atomes_ia": [],
        "y_true": [], "y_pred_ia": []
    }

    # Séquence de test (Simule des paquets QPSK)
    s_test = (np.random.choice([-1, 1], 1000) + 1j * np.random.choice([-1, 1], 1000)).astype(np.complex64) / np.sqrt(2)
    s_jam = (np.random.choice([-1, 1], 1000) + 1j * np.random.choice([-1, 1], 1000)).astype(np.complex64) / np.sqrt(2)

    for i in range(N_TESTS):
        # Paramètres aléatoires du test
        true_angle = float(np.random.uniform(-30, 30))
        jam_angle = true_angle + 40.0 # Brouilleur séparé de 40°
        if jam_angle > 90: jam_angle -= 180
        
        # Génération du signal perturbé dans le canal
        X_rec, meta = chan.simulate(s_test, true_angle, snr_db=5.0, jamming=True, 
                                    s_interf=s_jam, ang_interf=jam_angle, jam_ratio=4.0)
        
        metrics["y_true"].append(true_angle)

        # ---------------------------------------------------------------------
        # APPROCHE CLASSIQUE (OMP Standard)
        # ---------------------------------------------------------------------
        t0 = time.perf_counter()
        w_classique, support, ang_classique = omp_full(X_rec, D, angles_grid, k=1)
        t_classique = (time.perf_counter() - t0) * 1000 # en ms
        
        metrics["temps_classique"].append(t_classique)
        metrics["atomes_classique"].append(D.shape[1]) # OMP teste tout le dictionnaire
        metrics["mse_classique"].append((ang_classique - true_angle)**2)
        metrics["sinr_classique"].append(calculate_sinr(w_classique, meta["Xs"], meta["Xi"], meta["Xn"]))

        # ---------------------------------------------------------------------
        # NOUVELLE APPROCHE (OMP Guidé par IA)
        # ---------------------------------------------------------------------
        t1 = time.perf_counter()
        
        # Étape A : L'IA extrait les features et prédit un secteur angulaire
        feat = features(X_rec, NUM_ANTENNAS)
        pred_sector = ai_model.predict(feat)
        
        # Étape B : L'OMP cherche finement uniquement dans ce secteur (fenêtre de ±12°)
        w_ia, ang_ia, atomes_testes = ai_guided_omp(X_rec, D, angles_grid, pred_sector, search_window=12.0, k=1)
        
        t_ia = (time.perf_counter() - t1) * 1000 # en ms
        
        metrics["temps_ia"].append(t_ia)
        metrics["atomes_ia"].append(atomes_testes)
        metrics["mse_ia"].append((ang_ia - true_angle)**2)
        metrics["sinr_ia"].append(calculate_sinr(w_ia, meta["Xs"], meta["Xi"], meta["Xn"]))
        metrics["y_pred_ia"].append(ang_ia)

    # -------------------------------------------------------------------------
    # PHASE 4 : Synthèse et Affichage des Résultats Attendus
    # -------------------------------------------------------------------------
    print("\n" + "="*75)
    print("📊 RÉSULTATS MÉTRIQUES PAR RAPPORT AU CAHIER DES CHARGES")
    print("="*75)

    # Calcul des moyennes
    avg_mse_c = np.mean(metrics["mse_classique"])
    avg_mse_i = np.mean(metrics["mse_ia"])
    avg_sinr_c = np.mean(metrics["sinr_classique"])
    avg_sinr_i = np.mean(metrics["sinr_ia"])
    avg_lat_c = np.mean(metrics["temps_classique"])
    avg_lat_i = np.mean(metrics["temps_ia"])
    avg_atomes_c = np.mean(metrics["atomes_classique"])
    avg_atomes_i = np.mean(metrics["atomes_ia"])
    
    r2_score = calculate_r2(metrics["y_true"], metrics["y_pred_ia"])
    
    economie_fpga = 100 * (1 - (avg_atomes_i / avg_atomes_c))
    amelioration_snr = avg_sinr_i - avg_sinr_c

    print(f"1️⃣  Ressources FPGA (Nb. de Corrélations) :")
    print(f"    Classique  : {avg_atomes_c:.0f} opérations par trame")
    print(f"    IA Guidée  : {avg_atomes_i:.0f} opérations par trame")
    print(f"    -> RÉSULTAT : Réduction de {economie_fpga:.1f}% des ressources (Objectif : ~50%) {'✅' if economie_fpga >= 45 else '❌'}")

    print(f"\n2️⃣  Amélioration du Gain Spatial (SINR) :")
    print(f"    Classique  : {avg_sinr_c:+.2f} dB (Souvent capturé par le brouilleur)")
    print(f"    IA Guidée  : {avg_sinr_i:+.2f} dB")
    print(f"    -> RÉSULTAT : Amélioration de {amelioration_snr:.2f} dB (Objectif : > 3 dB) {'✅' if amelioration_snr >= 3.0 else '❌'}")

    print(f"\n3️⃣  Latence (Temps d'exécution logiciel) :")
    print(f"    Classique  : {avg_lat_c:.2f} ms")
    print(f"    IA Guidée  : {avg_lat_i:.2f} ms")
    print(f"    -> RÉSULTAT : Latence < 5 ms {'✅' if avg_lat_i <= 5.0 else '❌'}")

    print(f"\n4️⃣  Précision d'Estimation (MSE et R²) :")
    print(f"    MSE (Erreur Quadratique) IA : {avg_mse_i:.2f}°²")
    print(f"    Score R² (Fiabilité) IA     : {r2_score:.4f} / 1.000")

    # -------------------------------------------------------------------------
    # PHASE 5 : Génération du Graphique Final
    # -------------------------------------------------------------------------
    plt.figure(figsize=(10, 5))
    indices = np.arange(1, N_TESTS + 1)
    
    plt.plot(indices, metrics["sinr_classique"], 'r-o', lw=1.5, label='SINR OMP Classique')
    plt.plot(indices, metrics["sinr_ia"], 'g-s', lw=2, label='SINR OMP Guidé par IA')
    plt.axhline(np.mean(metrics["sinr_classique"]), color='red', linestyle='--', alpha=0.5)
    plt.axhline(np.mean(metrics["sinr_ia"]), color='green', linestyle='--', alpha=0.5)
    
    plt.title("Amélioration du SINR de la Constellation (IA vs Classique)")
    plt.xlabel("Essais de Transmission (Paquets)")
    plt.ylabel("Rapport Signal sur Brouillage + Bruit (dB)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig("results/test7_validation_finale.png", dpi=150)
    print(f"\n   ✅ Graphique final de validation exporté : results/test7_validation_finale.png")
    print("="*75)

if __name__ == "__main__":
    main()