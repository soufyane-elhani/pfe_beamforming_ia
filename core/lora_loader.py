"""
=============================================================================
MODULE      : lora_loader.py (MODULE 1)
DESCRIPTION : Gestionnaire d'ingestion de données radiofréquences brutes.
              Charge des fichiers .bin contenant des signaux LoRa I/Q complexes
              et applique une normalisation stricte à puissance unitaire (1.0W)
              pour garantir la cohérence mathématique lors de l'injection 
              des brouilleurs (Jamming) et du bruit thermique (AWGN).
AUTEUR      : ELHANI SOUFYANE — PFE 2026
=============================================================================
"""

import os
import glob
import random as random_lib
import numpy as np
import sys

# Permet d'importer la racine du projet pour accéder à config.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import LORA_FOLDER, logger

class LoRaSignalLoader:
    """
    Classe de chargement et de traitement des signaux matériels LoRa.
    
    Cette classe gère des millions d'échantillons I/Q sans saturer la RAM 
    (Memory Profiling) grâce à l'argument `max_samples` et au type `complex64`.
    """
    
    def __init__(self, path=LORA_FOLDER, n=10, max_samples=2000000):
        """
        Initialise le chargeur de signaux.
        
        Args:
            path (Path/str) : Chemin vers le dossier des fichiers .bin.
            n (int) : Nombre maximum de fichiers distincts à charger.
            max_samples (int) : Limite d'échantillons par fichier pour préserver la RAM.
        """
        self.signals = {}
        # Recherche tous les fichiers correspondant au pattern dans le dossier
        files = sorted(glob.glob(os.path.join(path, "lora_process_energy_*.bin")))[:n]
        
        for f in files:
            try:
                # 1. Lecture optimisée : dtype=complex64 limite l'empreinte mémoire
                sig = np.fromfile(f, dtype=np.complex64, count=max_samples)
                
                if len(sig) == 0:
                    continue
                    
                # 2. Normalisation de l'énergie (Étape critique pour le crash-test)
                # On force la puissance moyenne du signal à 1.0. Ainsi, si on demande 
                # un SNR de -10 dB, le bruit aura une puissance mathématique de 10.0.
                p = np.sqrt(np.mean(np.abs(sig)**2))
                key = os.path.basename(f).replace(".bin", "")
                
                # Le terme 1e-12 évite une division par zéro si le fichier est vide ou silencieux
                self.signals[key] = sig / (p + 1e-12)
                
            except Exception as e:
                logger.error(f"Impossible de charger {f}: {e}")

        total = sum(len(v) for v in self.signals.values())
        logger.info(f"{len(self.signals)} fichiers LoRa I/Q chargés avec succès ({total:,} échantillons).")

    def get(self, idx=1, n=200, off=0):
        """
        Extrait une séquence déterministe d'un fichier spécifique.
        
        Args:
            idx (int) : Index du fichier LoRa cible.
            n (int) : Nombre d'échantillons I/Q désirés (fenêtre temporelle).
            off (int) : Offset (décalage temporel) de départ.
            
        Returns:
            np.ndarray : Vecteur complexe 1D du signal extrait et normalisé.
        """
        key = f"lora_process_energy_{idx}"
        
        if key not in self.signals:
            # Fallback de sécurité : Génération d'un signal BPSK aléatoire
            # si le fichier LoRa matériel n'est pas disponible sur la machine.
            logger.warning(f"Fichier {key} absent. Utilisation d'un fallback BPSK.")
            bits = 2 * np.random.randint(0, 2, n) - 1
            return (bits + 1j * (2 * np.random.randint(0, 2, n) - 1)) / np.sqrt(2)
            
        s = self.signals[key]
        
        # Gestion du débordement (Wrapping) si l'offset + n dépasse la taille du fichier
        if off + n > len(s):
            s = np.tile(s, int(np.ceil((off + n) / len(s))) + 1)
            
        seg = s[off:off + n]
        return seg / (np.sqrt(np.mean(np.abs(seg)**2)) + 1e-12)

    def rand(self, n=200):
        """
        Extrait une séquence aléatoire d'un fichier aléatoire.
        Très utile pour les boucles de crash-test (Monte-Carlo) afin d'éviter 
        le sur-apprentissage de l'IA sur une portion spécifique du signal.
        """
        if not self.signals:
            return self.get(1, n)
            
        # Sélection aléatoire du fichier et du point de départ
        key = random_lib.choice(list(self.signals.keys()))
        s = self.signals[key]
        off = np.random.randint(0, max(1, len(s) - n))
        
        seg = s[off:off + n] if len(s) >= n else np.tile(s, int(np.ceil(n / len(s))))[:n]
        return seg / (np.sqrt(np.mean(np.abs(seg)**2)) + 1e-12)

    def info(self):
        """Affiche un résumé statistique (Profil de puissance) des signaux chargés."""
        print("\n📋 Profil des Signaux LoRa disponibles :")
        for k, v in self.signals.items():
            p = np.mean(np.abs(v)**2)
            print(f"   {k} : {len(v):>10,} échantillons | puissance unitaire = {p:.4f} W")


# =============================================================================
# BLOC DE TEST INDÉPENDANT (Exécuté uniquement si ce fichier est lancé directement)
# =============================================================================
if __name__ == "__main__":
    # Importation de Matplotlib en mode 'Agg' pour générer l'image 
    # même sans interface graphique (idéal pour les serveurs ou WSL).
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    
    os.makedirs("results", exist_ok=True)

    print("="*60)
    print("   TEST MODULE 1 : VALIDATION DE L'INGESTION MATÉRIELLE SDR")
    print("="*60)

    loader = LoRaSignalLoader(n=5)
    loader.info()

    # Test d'extraction déterministe
    s1 = loader.get(idx=1, n=500, off=0)
    print(f"\n [+] Extraction déterministe  -> Shape: {s1.shape}, Puissance: {np.mean(np.abs(s1)**2):.4f}")

    # Test d'extraction stochastique (Monte-Carlo)
    sr = loader.rand(n=200)
    print(f" [+] Extraction stochastique  -> Shape: {sr.shape}, Puissance: {np.mean(np.abs(sr)**2):.4f}")

    # -------------------------------------------------------------------------
    # Visualisation Triple : Temporel (I/Q), Spatial (Constellation), Fréquentiel (FFT)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    t = np.arange(len(s1))

    # Graphe 1 : Signal Temporel (In-Phase et Quadrature)
    axes[0].plot(t[:200], s1[:200].real, 'b-', lw=0.8, label='In-Phase (I)')
    axes[0].plot(t[:200], s1[:200].imag, 'r-', lw=0.8, label='Quadrature (Q)')
    axes[0].set_title("Signal LoRa temporel")
    axes[0].set_xlabel("Échantillon")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Graphe 2 : Constellation IQ (Vérification de la topologie de modulation)
    axes[1].scatter(s1[:500].real, s1[:500].imag, s=1, alpha=0.4, c='navy')
    axes[1].set_title("Constellation IQ")
    axes[1].set_xlabel("I")
    axes[1].set_ylabel("Q")
    axes[1].set_aspect('equal')
    axes[1].grid(True, alpha=0.3)

    # Graphe 3 : Analyse Spectrale (Vérification du Chirp Spread Spectrum)
    f = np.fft.fftshift(np.fft.fft(s1))
    freq = np.fft.fftshift(np.fft.fftfreq(len(s1)))
    axes[2].plot(freq, 20 * np.log10(np.abs(f) + 1e-12), 'g-', lw=0.8)
    axes[2].set_title("Spectre Fréquentiel (FFT)")
    axes[2].set_xlabel("Fréquence normalisée")
    axes[2].set_ylabel("Amplitude (dB)")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/test1_lora_analysis.png", dpi=150)
    print("\n ✅ Rapport visuel sauvegardé : results/test1_lora_analysis.png")
    print(" ✅ Validation du Module 1 terminée.\n")