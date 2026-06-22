"""
=============================================================================
SCRIPT      : test_multi_signals.py (ÉTUDE THÉORIQUE)
DESCRIPTION : Démonstration de la résolution spatiale multi-cibles.
              Simule un environnement électromagnétique dense avec 3 sources 
              simultanées (Pilote, Données, Brouilleur) et applique 
              l'algorithme MUSIC (Multiple Signal Classification) pour 
              briser la limite de Rayleigh.
              
              Note pour le rapport : Ce script prouve la capacité théorique
              à séparer des signaux proches, bien que l'implémentation HLS 
              finale privilégie l'OMP guidé par IA pour respecter les 
              contraintes énergétiques (SWaP) du nanosatellite.
AUTEUR      : ELHANI SOUFYANE — PFE 2026
=============================================================================
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Accès au répertoire racine pour importer les modules du cœur physique
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import NUM_ANTENNAS
from core.antenna import Antenna
from core.channel import Channel

def main():
    os.makedirs("results", exist_ok=True)
    print("="*75)
    print("   ÉTUDE THÉORIQUE : ENVIRONNEMENT SPATIAL MULTI-SOURCES (MUSIC)")
    print("="*75)

    # -------------------------------------------------------------------------
    # 1. INITIALISATION PHYSIQUE DU RÉSEAU
    # -------------------------------------------------------------------------
    print(" [+] Initialisation de l'antenne et du canal...")
    # L'activation du couplage mutuel rend le test réaliste
    ant = Antenna(M=NUM_ANTENNAS, mutual_coupling=True)
    chan = Channel(ant, K_db=3.0)

    N_SAMPLES = 1000
    SNR = 15.0

    # -------------------------------------------------------------------------
    # 2. DÉFINITION DE LA SCÈNE ÉLECTROMAGNÉTIQUE
    # -------------------------------------------------------------------------
    # Trois sources distinctes émettant simultanément dans la même bande de fréquence
    targets = [
        {"name": "Sat_A (Pilote)",  "angle": 10.0,  "type": "CW"},    # Signal Continu
        {"name": "Sat_B (Données)", "angle": -25.0, "type": "QPSK"},  # Signal Modulé Numérique
        {"name": "Brouilleur",      "angle": 50.0,  "type": "CW"}     # Interférence
    ]

    print(f"\n [+] Génération des ondes électromagnétiques (Principe de Superposition) :")
    # Allocation du tenseur global en complex64 (I/Q)
    X_total = np.zeros((N_SAMPLES, NUM_ANTENNAS), dtype=np.complex64)

    for tgt in targets:
        print(f"     -> Cible : {tgt['name']:<15} localisée à {tgt['angle']:>5.1f}°")
        
        # Synthèse en bande de base
        if tgt["type"] == "CW":
            s = np.ones(N_SAMPLES, dtype=np.complex64)
        else:
            # Modulation QPSK aléatoire
            s = (np.random.choice([-1, 1], N_SAMPLES) + 1j * np.random.choice([-1, 1], N_SAMPLES)).astype(np.complex64) / np.sqrt(2)
            
        # Modélisation spatiale (Fading Rician pur, sans bruit thermique pour l'instant)
        X_indiv, _ = chan.simulate(s, tgt["angle"], snr_db=100.0, elevation_deg=45.0, jamming=False)
        
        # L'antenne reçoit la somme linéaire des ondes incidentes
        X_total += X_indiv

    # -------------------------------------------------------------------------
    # 3. DÉGRADATION THERMIQUE (AWGN Front-End)
    # -------------------------------------------------------------------------
    print(f"\n [+] Injection du bruit thermique global (SNR ciblé : {SNR} dB)...")
    signal_power = np.mean(np.abs(X_total)**2)
    noise_power = signal_power / (10 ** (SNR / 10))
    Xn = (np.sqrt(noise_power / 2) * (np.random.randn(N_SAMPLES, NUM_ANTENNAS) + 1j * np.random.randn(N_SAMPLES, NUM_ANTENNAS))).astype(np.complex64)
    
    # Signal composite final arrivant sur l'ADC (Convertisseur Analogique/Numérique)
    X_received = X_total + Xn
    print(f"     Signal composite numérisé. Matrice de dimension : {X_received.shape}")

    # -------------------------------------------------------------------------
    # 4. TRAITEMENT HAUTE-RÉSOLUTION : Algorithme MUSIC
    # -------------------------------------------------------------------------
    print("\n [+] Exécution de la décomposition en sous-espaces (EVD)...")
    from core.beamformers import music
    D, angles_grid = ant.dictionary()
    
    # Calcul manuel de la matrice de covariance spatiale
    R = (X_received.conj().T @ X_received) / X_received.shape[0] + 1e-3 * np.eye(ant.M)
    
    # Extraction des valeurs et vecteurs propres
    eigenvalues, eigenvectors = np.linalg.eigh(R)
    order = np.argsort(eigenvalues)[::-1]
    
    # Séparation fondamentale : Le Sous-Espace Bruit (On exclut les 3 cibles dominantes)
    En = eigenvectors[:, order][:, 3:] 

    print(" [+] Calcul de l'orthogonalité (Pseudo-Spectre MUSIC)...")
    # L'énergie spatiale explose lorsque a(θ) est strictement orthogonal au sous-espace bruit En
    spec = np.array([1.0 / (np.linalg.norm(En.conj().T @ ant.sv(a))**2 + 1e-12) for a in angles_grid])
    spec_db = 10 * np.log10(spec / np.max(spec))

    # -------------------------------------------------------------------------
    # 5. GÉNÉRATION DU DIAGNOSTIC VISUEL
    # -------------------------------------------------------------------------
    plt.figure(figsize=(10, 5))
    plt.plot(angles_grid, spec_db, 'b-', lw=2, label='Pseudo-Spectre Spatial (MUSIC)')
    
    colors = ['g', 'orange', 'r']
    for tgt, c in zip(targets, colors):
        plt.axvline(tgt["angle"], color=c, ls='--', lw=2, label=f"Vraie pos. {tgt['name']}")
        
    plt.title("Séparation de Sources Multiples par Algorithme MUSIC", fontsize=12)
    plt.xlabel("Angle d'incidence azimuthale (°)")
    plt.ylabel("Énergie Spatiale Relative (dB)")
    plt.ylim(-40, 2)
    plt.xlim(-90, 90)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right', fontsize=9)
    
    plt.tight_layout()
    save_path = "results/test_multi_signals.png"
    plt.savefig(save_path, dpi=150)
    
    print(f"\n ✅ Succès : Le graphique de séparation spatiale a été exporté vers '{save_path}'")
    print("="*75)

if __name__ == "__main__":
    main()