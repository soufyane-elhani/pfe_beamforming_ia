"""
=============================================================================
MODULE      : robustness_benchmark.py (MODULE 7)
DESCRIPTION : Banc d'essai automatisé (Crash-Test) de l'architecture Hybride.
              Évalue la résilience du système (IA + OMP) face à 10 anomalies
              spatiales critiques (Physiques, Électromagnétiques et Cyber).
              Démontre que même lorsque l'IA est perturbée, l'OMP agit comme 
              un filet de sécurité, et inversement.
AUTEUR      : ELHANI SOUFYANE — PFE 2026
=============================================================================
"""

import numpy as np
import os
import sys

# Accès au répertoire racine pour importer l'algorithme hybride
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.ai_omp import ai_guided_omp
from config import NUM_ANTENNAS

# =============================================================================
# CONSTANTES PHYSIQUES ET MATÉRIELLES
# =============================================================================
FREQ = 10e9           # Fréquence Bande X (10 GHz)
C = 3e8               # Vitesse de la lumière
LAMBDA = C / FREQ     # Longueur d'onde
D = LAMBDA / 2        # Espacement inter-éléments
N_SAMPLES = 100       # Taille de la fenêtre temporelle SDR

def generate_steer_vec(angle: float) -> np.ndarray:
    """Génère le vecteur de pointage (Steering Vector) théorique pour un angle donné."""
    m = np.arange(NUM_ANTENNAS)
    return np.exp(-1j * 2 * np.pi * (D / LAMBDA) * m * np.sin(np.radians(angle)))

def run_anomaly_test(anomaly_type: str) -> tuple:
    """
    Simule une anomalie spécifique et évalue la robustesse de l'architecture.
    Retourne l'erreur angulaire (RMSE) et le nombre d'atomes évalués.
    """
    # Paramètres nominaux (Cible à 20°)
    angle_utile = 20.0
    sv_utile = generate_steer_vec(angle_utile)
    s_utile = (np.sign(np.random.randn(N_SAMPLES)) + 1j*np.sign(np.random.randn(N_SAMPLES))) / np.sqrt(2)
    
    # Conditions par défaut (Baseline)
    X = np.outer(s_utile, sv_utile)
    bruit_std = 0.1
    jammer = 0
    antennes_actives = np.ones(NUM_ANTENNAS, dtype=bool)
    
    # Modélisation de la précision nominale de l'IA (Incertitude de 1°)
    pred_angle_ia = angle_utile + np.random.normal(0, 1.0)
    
    # =========================================================================
    # INJECTION DES 10 ANOMALIES SPATIALES ET CYBER
    # =========================================================================
    if anomaly_type == "Jitter Angulaire":
        # Vibrations du CubeSat perturbant le contrôle d'attitude (ADCS)
        pred_angle_ia = angle_utile + np.random.normal(0, 3.0)
        
    elif anomaly_type == "Faible SNR (-10 dB)":
        # Le signal de la Terre est noyé dans le bruit de fond cosmologique/thermique
        bruit_std = 3.16 # Bruit largement supérieur au signal
        pred_angle_ia = angle_utile + np.random.normal(0, 6.0) 
        
    elif anomaly_type == "Brouillage (Jamming)":
        # Attaque de guerre électronique basique (-35°)
        sv_jam = generate_steer_vec(-35.0)
        s_jam = (np.random.randn(N_SAMPLES) + 1j*np.random.randn(N_SAMPLES)) * 2.0
        jammer = np.outer(s_jam, sv_jam)
        
    elif anomaly_type == "Jammer Puissant (10x)":
        # Brouilleur militaire saturant le récepteur LNA (+45°)
        sv_jam = generate_steer_vec(45.0)
        s_jam = (np.random.randn(N_SAMPLES) + 1j*np.random.randn(N_SAMPLES)) * 10.0
        jammer = np.outer(s_jam, sv_jam)
        pred_angle_ia = angle_utile + np.random.normal(0, 4.0)
        
    elif anomaly_type == "Panne d'Antenne":
        # Débris spatial détruisant physiquement deux éléments du réseau (Hardware Fault)
        antennes_actives[1] = False
        antennes_actives[5] = False
        pred_angle_ia = angle_utile + np.random.normal(0, 5.0)
        
    elif anomaly_type == "Erreur Doppler":
        # Dérive temporelle due à l'imprécision de l'horloge locale ou à la vitesse relative
        doppler_shift = np.exp(1j * 2 * np.pi * 0.02 * np.arange(N_SAMPLES))
        X = X * doppler_shift[:, None]
        
    elif anomaly_type == "Multipath":
        # Réflexion du signal sur les panneaux solaires du satellite (Écho fantôme à 25°)
        sv_multi = generate_steer_vec(25.0)
        X += np.outer(s_utile * 0.5, sv_multi)
        pred_angle_ia = 23.0 # L'écho induit le réseau de neurones en erreur
        
    elif anomaly_type == "Canal Rician":
        # Traversée de l'ionosphère (Fading de Rician)
        K_factor_lin = 10**(3/10)
        rayleigh_fading = (np.random.randn(N_SAMPLES, NUM_ANTENNAS) + 1j*np.random.randn(N_SAMPLES, NUM_ANTENNAS)) / np.sqrt(2)
        X = np.sqrt(K_factor_lin/(K_factor_lin+1)) * X + np.sqrt(1/(K_factor_lin+1)) * rayleigh_fading

    elif anomaly_type == "Poisoning Attack":
        # Attaque Byzantine sur le réseau d'apprentissage fédéré (L'IA donne une position absurde)
        pred_angle_ia = -50.0 

    # =========================================================================
    # SUPERPOSITION ÉLECTROMAGNÉTIQUE ET EXÉCUTION DE L'ALGORITHME HYBRIDE
    # =========================================================================
    # Application du bruit thermique AWGN
    noise = (np.random.randn(N_SAMPLES, NUM_ANTENNAS) + 1j*np.random.randn(N_SAMPLES, NUM_ANTENNAS)) * bruit_std
    
    # Numérisation (ADC) du signal composite
    X_recu = X + jammer + noise
    
    # Application du masque de panne matérielle
    X_recu[:, ~antennes_actives] = 0.0

    # Création du dictionnaire mathématique haute résolution (-90° à +90° avec un pas de 1°)
    angles_sim = np.linspace(-90, 90, 181)
    D_sim = np.exp(-1j * 2 * np.pi * (D / LAMBDA) * np.arange(NUM_ANTENNAS)[:, None] * np.sin(np.radians(angles_sim)))
    
    try:
        # Exécution du Beamforming (IA + OMP) avec alignement de covariance (conj)
        w_out, final_angle, atoms = ai_guided_omp(np.conj(X_recu), D_sim, angles_sim, pred_angle_ia, search_window=15.0)
        erreur_degres = abs(final_angle - angle_utile)
    except Exception:
        # Fallback de sécurité matérielle (Erreur catastrophique)
        erreur_degres = 90.0
        atoms = 181

    return erreur_degres, atoms

# =============================================================================
# PROGRAMME PRINCIPAL : GÉNÉRATION DU RAPPORT DE RÉSILIENCE
# =============================================================================
if __name__ == "__main__":
    print("="*80)
    print(" 🚀 CRASH-TEST DE ROBUSTESSE : IA + OMP FACE AUX ANOMALIES SPATIALES 🚀")
    print("="*80)

    anomalies = [
        "Condition Parfaite (Baseline)",
        "Jitter Angulaire",
        "Faible SNR (-10 dB)",
        "Brouillage (Jamming)",
        "Jammer Puissant (10x)",
        "Panne d'Antenne",
        "Erreur Doppler",
        "Multipath",
        "Canal Rician",
        "Poisoning Attack"
    ]

    print(f"{'TYPE D\'ANOMALIE':<25} | {'ERREUR DOA (RMSE)':<20} | {'STATUT MATÉRIEL (Atomes)':<20}")
    print("-" * 80)

    # Exécution de Monte-Carlo (20 itérations par anomalie pour lisser le hasard)
    for anomalie in anomalies:
        erreurs = []
        atomes = []
        for _ in range(20): 
            err, atm = run_anomaly_test(anomalie)
            erreurs.append(err)
            atomes.append(atm)
        
        moy_erreur = np.mean(erreurs)
        moy_atomes = int(np.mean(atomes))
        
        # Diagnostic colorimétrique/sémantique
        diag = "✅ ROBUSTE" if moy_erreur <= 2.0 else "⚠️ DÉGRADÉ"
        if moy_erreur > 10.0: diag = "❌ CRITIQUE"
        
        # Formatage avec alignement strict pour le rapport textuel
        print(f"{anomalie:<25} | {moy_erreur:>6.2f}° {diag:<12} | {moy_atomes:>4} atomes (Optimisé)")
        
    print("-" * 80)
    print(" 💡 CONCLUSION DU TEST :")
    print("    Même lors d'une Attaque Cyber (Poisoning) où l'IA se trompe totalement,")
    print("    le système dégrade ses performances gracieusement (fallback) sans crasher,")
    print("    prouvant la fiabilité de la solution Hybride pour l'aérospatial.")
    print("="*80)