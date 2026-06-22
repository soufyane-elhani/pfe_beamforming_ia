"""
=============================================================================
MODULE      : config.py
DESCRIPTION : Registre central de configuration pour l'architecture hybride 
              (IA + FPGA). Contient l'ensemble des paramètres physiques, 
              spatiaux, matériels et algorithmiques du nanosatellite LEO.
AUTEUR      : ELHANI SOUFYANE — PFE 2026
=============================================================================
"""

import random
import logging
import numpy as np
import torch
from pathlib import Path
from typing import Dict, Tuple

# =============================================================================
# 0. CONFIGURATION DU LOGGING (Standard Industriel)
# =============================================================================
# Formatage standard pour tracer l'exécution des expériences avec horodatage
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(module)s: %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

# =============================================================================
# 1. REPRODUCTIBILITÉ (SEEDS)
# =============================================================================
# Fixer les "graines" aléatoires garantit que chaque test (bruit, anomalies)
# donnera le même résultat sur n'importe quelle machine de test.
SEED: int = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
random.seed(SEED)
logger.info(f"Paramètres aléatoires fixés avec le SEED = {SEED}")

# =============================================================================
# 2. PARAMÈTRES PHYSIQUES : RÉSEAU D'ANTENNES (ULA) ET RF
# =============================================================================
NUM_ANTENNAS: int   = 8              # Nombre d'éléments du Uniform Linear Array (ULA)
FREQ_HZ: float      = 10e9           # Fréquence porteuse (10 GHz - Bande X pour Satellites)
C_LIGHT: float      = 3e8            # Célérité (m/s)

# Calculs RF déduits des lois de l'électromagnétisme
WAVELENGTH: float   = C_LIGHT / FREQ_HZ     # Longueur d'onde (λ = 3 cm)
D_SPACING: float    = WAVELENGTH / 2        # Espacement critique de Nyquist spatial (d = λ/2)

# Réalisme physique pour l'antenne (Couplage entre les éléments rapprochés)
MUTUAL_COUPLING_ACTIVATED: bool = True      

# =============================================================================
# 3. RÉSOLUTION SPATIALE ET GRILLE ANGULAIRE (DOA)
# =============================================================================
ANGLE_RES_DEG: int  = 2              # Pas de discrétisation du dictionnaire mathématique (OMP)
ANGLE_MIN: int      = -60            # Limite inférieure du Champ de Vue (Field of View)
ANGLE_MAX: int      =  60            # Limite supérieure du Champ de Vue

# Grille de recherche globale du système (-90° à +90°)
ANGLE_GRID: np.ndarray = np.arange(-90, 91, ANGLE_RES_DEG)
NUM_CLASSES: int       = len(ANGLE_GRID) # Taille du dictionnaire OMP (91 atomes)

# =============================================================================
# 4. PARAMÈTRES DU CANAL SATELLITAIRE ET DU SIGNAL
# =============================================================================
SAMPLING_RATE: float = 1e6           # Taux d'échantillonnage SDR (1 Msps)
V_SAT: float         = 7500.0        # Vitesse orbitale LEO (~600km d'altitude) en m/s (pour calcul Doppler)
K_SPARSE: int        = 2             # Contrainte de parcimonie OMP (ex: 1 Signal Utile + 1 Brouilleur maximal)
K_RICIAN_DB: float   = 3.0           # Facteur K du canal de Rician (Ratio Puissance Ligne de Vue / Trajets Multiples)

# =============================================================================
# 5. MÉTRIQUES D'ÉVALUATION ET DE ROBUSTESSE SPATIALE
# =============================================================================
DETECTION_THRESHOLD_DEG: float = 5.0 # Marge de tolérance d'erreur pour valider une prédiction DOA
MIN_JAM_SEPARATION: float      = 15.0 # Écart minimum requis entre cible et brouilleur pour éviter la fusion de Rayleigh

# Configuration des pannes et anomalies (Crash-Tests)
ANOMALY_CONFIG: Dict[str, float] = {
    "jitter_sigma_deg"   : 2.0,   # Incertitude mécanique du contrôle d'attitude satellite (ADCS)
    "jamming_power_ratio": 3.0,   # Puissance du brouilleur par rapport au signal utile
    "doppler_error_pct"  : 0.02,  # Erreur résiduelle d'estimation du Doppler
    "comm_gap_prob"      : 0.05,  # Probabilité de perte de paquet (Éclipse)
    "power_drop_prob"    : 0.05,  # Chute d'énergie simulée
    "poisoning_prob"     : 0.05,  # Attaque byzantine sur l'apprentissage fédéré
}

# =============================================================================
# 6. TOPOLOGIE RÉSEAU ET HÉTÉROGÉNÉITÉ (NON-IID)
# =============================================================================
# Définition des orbites pour prouver que l'Apprentissage Fédéré fonctionne 
# même si les satellites voient des zones différentes de la Terre (Données Non-IID).
NON_IID_ORBITS: Dict[int, Tuple[str, Tuple[int, int]]] = {
    0: ("LEO_eq",  (-60,  60)),  # Satellite Equatorial : Voit tout
    1: ("LEO_pol", (-60,   0)),  # Satellite Polaire : Ne voit que le Sud
    2: ("LEO_sso", (  0,  60)),  # Satellite SSO : Ne voit que le Nord
}

# =============================================================================
# 7. GESTION DES FICHIERS DE DONNÉES MATÉRIELLES (LoRa)
# =============================================================================
# L'utilisation de pathlib garantit l'exécution universelle (Windows/Linux)
BASE_DIR: Path = Path(__file__).resolve().parent
LORA_FOLDER: Path = BASE_DIR / "data" / "lora_part001"

if not LORA_FOLDER.exists():
    logger.warning(f"Attention : Le dossier contenant les véritables signaux LoRa I/Q n'existe pas -> {LORA_FOLDER}")

# =============================================================================
# 8. HYPERPARAMÈTRES DE L'APPRENTISSAGE FÉDÉRÉ (FedAvg)
# =============================================================================
NUM_GLOBAL_ROUNDS: int = 50          # Nombre de synchronisations globales (Serveur)
LOCAL_EPOCHS: int      = 5           # Entraînements locaux sur puce satellite
BATCH_SIZE: int        = 32          # Taille des paquets de données
LEARNING_RATE: float   = 0.001       # Taux d'apprentissage de l'optimiseur

# =============================================================================
# 9. PARAMÈTRES DE SIMULATION RF (Rapport Signal-sur-Bruit)
# =============================================================================
SNR_MIN_DB: float  = -10.0           # Signal noyé dans le bruit spatial
SNR_MAX_DB: float  = 20.0            # Signal clair
SNR_STEP_DB: float = 5.0

# =============================================================================
# 10. SPÉCIFICATIONS MATÉRIELLES ET QUANTIFICATION FPGA (SWaP)
# =============================================================================
# La quantification (Virgule Fixe) est indispensable pour la synthèse matérielle (HLS)
FIXED_POINT_SIMULATION: bool = True  # Active l'émulation du FPGA (troncature/arrondi)

# Format Q_m.n (Ex: Q_16.12 -> 1 bit de signe, 3 bits entiers, 12 bits fractionnaires)
WORD_LENGTH: int       = 16          # Taille globale du registre FPGA
FRACTIONAL_LENGTH: int = 12          # Précision décimale

# Contraintes du Cahier des Charges (SWaP)
FPGA_MAX_POWER_W: float    = 2.0     # Objectif énergétique du nanosatellite (< 2 W)
FPGA_MAX_LATENCY_MS: float = 5.0     # Exigence de traitement temps réel (< 5 ms)

logger.info("Configuration FPGA et Hyperparamètres Hybrides chargés avec succès.")