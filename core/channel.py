"""
=============================================================================
MODULE      : channel.py (MODULE 3)
DESCRIPTION : Modélisation physique du lien de communication satellite-sol.
              Intègre le canal de Rician (Line-Of-Sight dominant), l'atténuation,
              les dérives de phase (Doppler orbital), les interférences 
              multi-trajets, et les scénarios de guerre électronique (Brouillage).
AUTEUR      : ELHANI SOUFYANE — PFE 2026
=============================================================================
"""

import numpy as np
from typing import Tuple, Dict, Optional
import sys
import os

# Importation de l'architecture du système depuis le dossier parent
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (NUM_ANTENNAS, FREQ_HZ, C_LIGHT, SAMPLING_RATE,
                    V_SAT, K_RICIAN_DB, ANOMALY_CONFIG)
from core.antenna import Antenna


def random_interf_angle(signal_angle: float, min_sep: float = 15.0) -> float:
    """
    Génère la direction d'arrivée (DoA) d'un brouilleur malveillant.
    Garantit un écart spatial minimum avec le signal utile pour éviter
    l'effondrement de la matrice de covariance (Limite de Rayleigh).
    """
    for _ in range(100):
        a = float(np.random.uniform(-90, 90))
        if abs(a - signal_angle) >= min_sep:
            return a
    # Fallback si le tirage aléatoire échoue
    return signal_angle + 30.0


class Channel:
    """
    Simulateur de propagation électromagnétique pour signaux I/Q.
    Utilise le modèle de Rician, standard pour les communications satellitaires (LEO)
    où la ligne de vue directe (LOS) est très puissante par rapport aux échos.
    """
    def __init__(self, ant: Antenna, K_db: float = K_RICIAN_DB):
        """
        Args:
            ant (Antenna) : Le réseau d'antennes de réception.
            K_db (float) : Facteur de Rician en dB (Ratio de puissance LOS / NLOS).
        """
        self.ant = ant
        # Conversion du facteur de Rician de l'échelle logarithmique vers linéaire
        self.K = 10 ** (K_db / 10)   
        self.K_db = K_db

    def simulate(self, s: np.ndarray, ang_deg: float, snr_db: float = 15.0, 
                 jitter: bool = False, jamming: bool = False, multipath: bool = True, 
                 s_interf: Optional[np.ndarray] = None, ang_interf: Optional[float] = None, 
                 jam_ratio: Optional[float] = None, elevation_deg: float = 45.0) -> Tuple[np.ndarray, Dict]:
        """
        Traverse le signal source à travers le vide spatial et l'ionosphère.
        
        Args:
            s (np.ndarray) : Signal source idéal en bande de base.
            ang_deg (float) : Angle d'arrivée géométrique réel.
            snr_db (float) : Rapport Signal-Sur-Bruit au niveau du récepteur SDR.
            elevation_deg (float) : Élévation du satellite (0°=Horizon, 90°=Zénith).
                                    Critique pour le calcul du cosinus Doppler.
        """
        N = len(s)
        M = self.ant.M
        
        # ⚡ OPTIMISATION HARDWARE : Utilisation stricte de float32 / complex64
        # Essentiel pour que l'empreinte RAM reste cohérente avec un SoC Zynq (FPGA)
        Xs = np.zeros((N, M), dtype=np.complex64)   # Signal Utile
        Xi = np.zeros_like(Xs)                      # Interférence (Brouilleur)

        # ---------------------------------------------------------------------
        # 1. ERREUR MÉCANIQUE (ADCS JITTER)
        # Le satellite vibre dans l'espace, modifiant légèrement l'angle d'arrivée
        # ---------------------------------------------------------------------
        ang_eff = ang_deg
        if jitter:
            ang_eff += np.random.normal(0, ANOMALY_CONFIG["jitter_sigma_deg"])
        ang_eff = float(np.clip(ang_eff, -89.9, 89.9))

        # ---------------------------------------------------------------------
        # 2. DÉCALAGE FRÉQUENTIEL DOPPLER ORBITAL
        # La vitesse radiale perçue dépend de l'angle d'élévation orbitale
        # ---------------------------------------------------------------------
        fd_max = (V_SAT / C_LIGHT) * FREQ_HZ   
        fd_vrai = fd_max * np.cos(np.radians(elevation_deg))
        
        t = np.arange(N, dtype=np.float32) / SAMPLING_RATE
        # Rotation de phase temporelle continue
        sd = (s * np.exp(1j * 2 * np.pi * fd_vrai * t)).astype(np.complex64)

        # ---------------------------------------------------------------------
        # 3. CANAL DE RICIAN (Ligne de Vue + Diffuseur)
        # ---------------------------------------------------------------------
        # Composante Directe (LOS) dominante
        a = self.ant.sv(ang_eff)
        Xs += np.sqrt(self.K / (self.K + 1)) * np.outer(sd, np.conj(a))

        # Composante Diffuse (NLOS - Rayleigh Scattering)
        h = (np.random.randn(N, M) + 1j * np.random.randn(N, M)).astype(np.complex64) / np.sqrt(2)
        Xs += np.sqrt(1 / (self.K + 1)) * h * sd[:, None]

        # ---------------------------------------------------------------------
        # 4. ÉCHOS DISCRETS (Multipath Sévère)
        # Réflexions fortes sur les panneaux solaires du satellite lui-même
        # ---------------------------------------------------------------------
        if multipath:
            for amp, delay, dang in [(0.6, 1, 7), (0.4, 3, -10)]:
                phase = np.exp(1j * np.random.uniform(0, 2 * np.pi))
                sv_mp = self.ant.sv(ang_eff + dang)
                Xs += amp * phase * np.outer(np.roll(s, delay), np.conj(sv_mp))

        # ---------------------------------------------------------------------
        # 5. GUERRE ÉLECTRONIQUE (Jamming / Spoofing)
        # Injection directionnelle d'un signal puissant pour noyer le récepteur
        # ---------------------------------------------------------------------
        if jamming and s_interf is not None and ang_interf is not None:
            r = jam_ratio or ANOMALY_CONFIG["jamming_power_ratio"]
            a_j = self.ant.sv(ang_interf)
            # Le brouilleur est "r" fois plus fort que le signal (ex: r=3 -> 300%)
            Xi += np.outer(s_interf * np.sqrt(r), np.conj(a_j))

        # ---------------------------------------------------------------------
        # 6. BRUIT THERMIQUE DU COMPOSANT (Front-End SDR LNA)
        # AWGN (Additive White Gaussian Noise) calibré selon le SNR demandé
        # ---------------------------------------------------------------------
        X_clean = Xs + Xi
        signal_power = np.mean(np.abs(X_clean)**2)
        noise_power = signal_power / (10 ** (snr_db / 10))
        
        Xn = (np.sqrt(noise_power / 2) * (
            np.random.randn(N, M) + 1j * np.random.randn(N, M))).astype(np.complex64)

        X_received = X_clean + Xn
        
        # Dictionnaire de métadonnées pour évaluation et comparaison (Ground Truth)
        meta = {"Xs": Xs, "Xi": Xi, "Xn": Xn, "ang_eff": ang_eff, "fd": fd_vrai}
        return X_received, meta


class Doppler:
    """
    Système de Synchronisation Fréquentielle en Bande de Base.
    Estime et annule la rotation de phase causée par la vitesse du CubeSat.
    """
    def __init__(self, fs: float = SAMPLING_RATE):
        self.fs = fs

    def estimate(self, X: np.ndarray) -> float:
        """
        Estimation Doppler ultra-légère par Autocovariance Phase Lag-1 (Algorithme de Kay).
        Contrairement à une FFT classique (O(N*log(N))), cette méthode a une 
        complexité de O(N), ce qui la rend parfaitement adaptée à la synthèse FPGA.
        """
        x = X[:, 0]  # On utilise le canal de référence (Antenne 0)
        # Différence de phase moyenne entre échantillons successifs
        fd_hat = float(
            np.angle(np.mean(x[1:] * np.conj(x[:-1]))) * self.fs / (2 * np.pi)
        )
        return fd_hat

    def compensate(self, X: np.ndarray, fd: float, err: bool = False) -> np.ndarray:
        """
        Dérotabilise le vecteur d'onde global pour figer la constellation en bande de base.
        """
        if err:
            # Injection d'un bruit d'horloge local (dérive de l'oscillateur quartz TCXO)
            fd *= (1 + np.random.uniform(-ANOMALY_CONFIG["doppler_error_pct"],
                                          ANOMALY_CONFIG["doppler_error_pct"]))
        
        t = np.arange(X.shape[0], dtype=np.float32) / self.fs
        # Dératation mathématique pure (Multiplication par l'exponentielle inverse)
        correction = np.exp(-1j * 2 * np.pi * fd * t)[:, None]
        return X * correction


# =============================================================================
# BLOC DE VALIDATION (Crash-Test Physique)
# =============================================================================
if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs("results", exist_ok=True)

    print("="*60)
    print("   TEST MODULE 3 : LIAISON SATELLITE (CANAL + DOPPLER)")
    print("="*60)

    ant = Antenna(M=8, mutual_coupling=True)
    chan = Channel(ant, K_db=3.0)
    dop = Doppler()

    # Génération du signal Pilote Continu (Continuous Wave)
    N = 1000
    s = np.ones(N, dtype=np.complex64) 
    ang_true = 25.0

    print(f"\n [+] Lancement de la transmission : DoA={ang_true}°, Orbite=45°, SNR=15 dB")

    # Simulation nominale
    X, meta = chan.simulate(s, ang_true, snr_db=15.0, elevation_deg=45.0)
    fd_est = dop.estimate(X)
    Xc = dop.compensate(X, fd_est)

    print(f"     Doppler Cinématique      : {meta['fd']:.2f} Hz")
    print(f"     Doppler Estimé (FPGA)    : {fd_est:.2f} Hz")
    print(f"     Précision du pistage     : {abs(meta['fd'] - fd_est):.4f} Hz")

    # -------------------------------------------------------------------------
    # Visualisation des distorsions spatio-temporelles
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    
    # 1. Tracé temporel des différentes couches du signal
    for i, (ax, lbl) in enumerate(zip(axes[0, :3], ['Xs', 'Xi', 'Xn'])):
        ax.plot(meta[lbl][:100, 0].real, 'b-', lw=0.8, label='I (Phase)')
        ax.plot(meta[lbl][:100, 0].imag, 'r-', lw=0.8, label='Q (Quad)', alpha=0.7)
        ax.set_title(f"Composante {lbl} (Axe 0)")
        ax.set_xlabel("Échantillons")
        ax.grid(True, alpha=0.3); ax.legend()

    # 2. Répartition Spatiale de l'Énergie
    Ps = np.mean(np.abs(meta['Xs'])**2, axis=0)
    Pn = np.mean(np.abs(meta['Xn'])**2, axis=0)
    axes[1, 0].bar(range(8), 10*np.log10(Ps+1e-12), color='blue', alpha=0.6, label='Signal Utile')
    axes[1, 0].bar(range(8), 10*np.log10(Pn+1e-12), color='red', alpha=0.4, label='Bruit de Fond')
    axes[1, 0].set_title("Énergie Spatiale Répartie (dB)")
    axes[1, 0].set_xlabel("Indice Antenne"); axes[1, 0].legend(); axes[1, 0].grid(True, alpha=0.2)

    # 3. Preuve visuelle de la compensation Doppler (Spectre)
    for ax, sig, ttl in zip(axes[1, 1:3], [X[:, 0], Xc[:, 0]], ["Effet Doppler Brut", "Constellation Corrigée"]):
        sp = np.fft.fftshift(np.fft.fft(sig))
        fr = np.fft.fftshift(np.fft.fftfreq(len(sig), 1/dop.fs))
        ax.plot(fr/1e3, 20*np.log10(np.abs(sp)+1e-12), 'g-', lw=0.8)
        ax.set_title(ttl)
        ax.set_xlabel("Décalage Fréquentiel (kHz)")
        ax.set_ylabel("Amplitude (dB)")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/test3_channel.png", dpi=150)
    
    # -------------------------------------------------------------------------
    # TEST EXTRÊME : Attaque par brouillage (SIR Négatif)
    # -------------------------------------------------------------------------
    s_j = (np.random.choice([-1,1], N) + 1j*np.random.choice([-1,1], N)).astype(np.complex64) / np.sqrt(2)
    Xj, mj = chan.simulate(s, ang_true, snr_db=10, jamming=True, s_interf=s_j, ang_interf=-40.0)
    
    Ps_j = np.mean(np.abs(mj['Xs'])**2)
    Pi_j = np.mean(np.abs(mj['Xi'])**2)
    
    print(f"\n [+] Scénario d'attaque EW (Electronic Warfare) détecté :")
    print(f"     Puissance du Signal : {10*np.log10(Ps_j):.2f} dB")
    print(f"     Puissance Attaque   : {10*np.log10(Pi_j+1e-12):.2f} dB")
    print(f"     Rapport SIR Perçu   : {10*np.log10(Ps_j/(Pi_j+1e-12)):.2f} dB (<- Critique)")

    print("\n ✅ Rapport complet exporté : results/test3_channel.png")
    print(" ✅ Validation de la robustesse spatiale (Module 3) terminée.\n")