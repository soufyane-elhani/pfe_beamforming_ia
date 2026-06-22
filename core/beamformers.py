"""
=============================================================================
MODULE      : beamformers.py (MODULE 4)
DESCRIPTION : Bibliothèque des algorithmes classiques de traitement spatial
              (Beamforming) et d'estimation des directions d'arrivée (DOA).
              Implémente les méthodes de référence OMP, MUSIC, et MVDR pour 
              servir de "Ground Truth" et de points de comparaison matérielle
              (Latence/DSP) vis-à-vis de la solution IA finale.
AUTEUR      : ELHANI SOUFYANE — PFE 2026
=============================================================================
"""

import numpy as np
import sys
import os

# Accès à la configuration globale de la mission
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (NUM_ANTENNAS, ANGLE_MIN, ANGLE_MAX, K_SPARSE)
from core.antenna import Antenna


# =============================================================================
# PRÉTRAITEMENT POUR L'IA (EXTRACTION DE CARACTÉRISTIQUES)
# =============================================================================
def features(X: np.ndarray, M: int = NUM_ANTENNAS) -> np.ndarray:
    """
    Extrait la signature spatiale du signal brut pour l'injecter dans le réseau de neurones.
    
    Problème : La matrice de covariance spatiale R est trop lourde (M x M nombres complexes)
               pour un petit MLP quantifié.
    Solution : Extraction d'un vecteur dense de dimension 3*M.
    
    Structure du vecteur de sortie (R^{3M}) :
      [ Re(e_dom) | Im(e_dom) | p_w ]
    
    Où :
      - e_dom : Vecteur propre dominant de R (Encode la phase et la direction de la cible principale)
      - p_w   : Diagonale de R (Profil de puissance par antenne, encode les pannes matérielles)
    """
    # 1. Calcul de la Matrice de Covariance (Moyenne temporelle)
    R = (X.conj().T @ X) / X.shape[0]
    
    # Régularisation de Tikhonov pour garantir l'inversibilité (Conditionnement de la matrice)
    R += 0.01 * np.trace(R) / M * np.eye(M)

    # 2. Décomposition en valeurs propres (EVD)
    eigenvalues, eigenvectors = np.linalg.eigh(R)
    # Extraction du vecteur propre associé à la plus grande énergie (Signal utile)
    e_dom = eigenvectors[:, np.argmax(eigenvalues)]

    # 3. Profil de puissance énergétique par élément rayonnant
    pw = np.real(np.diag(R)).copy()
    pw /= (np.linalg.norm(pw) + 1e-12)

    # 4. Concaténation (Vectorisation) et Normalisation L2
    f = np.concatenate([e_dom.real, e_dom.imag, pw])
    return f / (np.linalg.norm(f) + 1e-12)


# =============================================================================
# MÉTHODES DE RÉFÉRENCE (BASELINES)
# =============================================================================
def omp_full(X: np.ndarray, D: np.ndarray, angles: np.ndarray, k: int = K_SPARSE):
    """
    Beamforming par Poursuite de Correspondance Orthogonale (OMP).
    Méthode algébrique gloutonne par approximation parcimonieuse.
    
    Contrairement à MUSIC, OMP n'a pas besoin de décomposition EVD complète, 
    mais nécessite de nombreuses projections matricielles (A @ ws).
    """
    # Calcul du sous-espace signal dominant
    R = (X.conj().T @ X) / X.shape[0] + 1e-3 * np.eye(X.shape[1])
    y = np.linalg.eigh(R)[1][:, -1]

    support = []
    mask = np.zeros(len(angles), dtype=bool)
    residual = y.copy()

    for _ in range(k):
        # Corrélation du résidu énergétique avec le Dictionnaire Spatial D
        corr = np.abs(D.conj().T @ residual)
        corr[mask] = -np.inf  # Exclusion des atomes déjà sélectionnés

        # Filtre Field of View (FoV) pour rejeter les angles hors zone de couverture
        valid = (angles >= ANGLE_MIN) & (angles <= ANGLE_MAX)
        corr_v = corr.copy()
        corr_v[~valid] = -np.inf

        # Sélection de l'atome le plus corrélé (Cible détectée)
        best = int(np.argmax(corr_v))
        support.append(best)
        mask[best] = True

        # Projection orthogonale (Moindres Carrés) pour calculer le poids et le résidu
        A = D[:, support]
        ws, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        residual = y - A @ ws

    # Recomposition du vecteur de poids final
    w = D[:, support] @ ws
    w /= (np.linalg.norm(w) + 1e-12)

    # L'angle final correspond à l'atome du support ayant le coefficient de projection maximal
    ang_est = float(angles[support[int(np.argmax(np.abs(ws)))]])
    return w, support, ang_est


def music(X: np.ndarray, ant: Antenna, angles: np.ndarray, ns: int = 1):
    """
    Algorithme MUSIC (MUltiple SIgnal Classification).
    Méthode haute-résolution basée sur la séparation des sous-espaces (Signal vs Bruit).
    
    Très précis pour séparer des cibles proches, mais sa complexité cubique (calculs EVD/SVD) 
    le rend souvent inadapté pour des architectures FPGA limitées en énergie (Nanosatellites).
    """
    R = (X.conj().T @ X) / X.shape[0] + 1e-3 * np.eye(ant.M)

    # Décomposition EVD et Tri décroissant
    eigenvalues, eigenvectors = np.linalg.eigh(R)
    order = np.argsort(eigenvalues)[::-1]

    # Isolement du sous-espace Bruit (Vecteurs orthogonaux aux signaux)
    En = eigenvectors[:, order][:, min(ns, ant.M - 1):]

    # Calcul du Pseudo-Spectre Spatial MUSIC
    # La fonction tend vers l'infini (pic) lorsque a(θ) est orthogonal au sous-espace bruit
    spec = np.array([
        1.0 / (np.linalg.norm(En.conj().T @ ant.sv(a))**2 + 1e-12)
        for a in angles
    ])

    valid = (angles >= ANGLE_MIN) & (angles <= ANGLE_MAX)
    spec_v = spec.copy()
    spec_v[~valid] = -np.inf
    ang_est = float(angles[np.argmax(spec_v)])

    w = ant.sv(ang_est)
    w /= (np.linalg.norm(w) + 1e-12)
    return w, ang_est


def mvdr(X: np.ndarray, ant: Antenna, angles: np.ndarray):
    """
    Filtre Spatial MVDR (Minimum Variance Distortionless Response) dit "Filtre de Capon".
    
    Optimisation convexe :
        Minimise l'énergie totale reçue (w^H * R * w)
        Sous contrainte : Gain unitaire vers la cible (w^H * a(θ) = 1)
        
    Génère mathématiquement des "zéros profonds" (null-steering) dans la direction 
    des brouilleurs détectés.
    """
    R = (X.conj().T @ X) / X.shape[0] + 1e-3 * np.eye(ant.M)
    # Calcul de la matrice pseudo-inverse
    Ri = np.linalg.pinv(R)

    # Balayage du spectre de Capon
    spec = np.array([
        1.0 / np.real(ant.sv(a).conj().T @ Ri @ ant.sv(a) + 1e-12)
        for a in angles
    ])

    valid = (angles >= ANGLE_MIN) & (angles <= ANGLE_MAX)
    spec_v = spec.copy()
    spec_v[~valid] = -np.inf
    ang_est = float(angles[np.argmax(spec_v)])

    # Calcul des poids de Wiener optimaux
    a = ant.sv(ang_est)
    denom = a.conj().T @ Ri @ a + 1e-12
    w = Ri @ a / denom
    w /= (np.linalg.norm(w) + 1e-12)
    return w, ang_est


# =============================================================================
# BLOC DE VALIDATION COMPARATIVE
# =============================================================================
if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from core.channel import Channel, Doppler
    os.makedirs("results", exist_ok=True)

    print("="*60)
    print("   TEST MODULE 4 : BENCHMARK DES ALGORITHMES CLASSIQUES")
    print("="*60)

    ant = Antenna(M=NUM_ANTENNAS)
    chan = Channel(ant)
    dop = Doppler()
    D, angles = ant.dictionary()

    N = 500
    ANG_TRUE = 25.0
    ANG_INTERF = -25.0
    
    s = (np.random.choice([-1, 1], N) + 1j * np.random.choice([-1, 1], N)) / np.sqrt(2)
    s_j = (np.random.choice([-1, 1], N) + 1j * np.random.choice([-1, 1], N)) / np.sqrt(2)

    print(f"\n [+] Scénario : Cible à {ANG_TRUE}° | Brouilleur à {ANG_INTERF}° | SNR 15 dB")

    X, meta = chan.simulate(s, ANG_TRUE, snr_db=15, jamming=True,
                             s_interf=s_j, ang_interf=ANG_INTERF)
    fd = dop.estimate(X)
    Xc = dop.compensate(X, fd)

    # Test d'extraction d'état matériel (Features)
    f = features(Xc)
    print(f"\n [+] Extraction IA (Features) : Dimension {f.shape}, Norme {np.linalg.norm(f):.2f}")

    # Résolution spatiale : OMP vs MUSIC vs MVDR
    print("\n [+] Précision d'Estimation Spatiale :")
    w_omp, sup, ang_omp = omp_full(Xc, D, angles)
    print(f"     OMP   : {ang_omp:5.1f}° (Erreur: {abs(ang_omp - ANG_TRUE):.1f}°)")

    w_mus, ang_mus = music(Xc, ant, angles)
    print(f"     MUSIC : {ang_mus:5.1f}° (Erreur: {abs(ang_mus - ANG_TRUE):.1f}°)")

    w_mvd, ang_mvd = mvdr(Xc, ant, angles)
    print(f"     MVDR  : {ang_mvd:5.1f}° (Erreur: {abs(ang_mvd - ANG_TRUE):.1f}°)")

    # Calcul Qualité de Réception (SINR)
    def calculate_sinr(w, Xs, Xi, Xn):
        Ps = np.mean(np.abs(Xs @ w)**2)
        Pi = np.mean(np.abs(Xi @ w)**2)
        Pn = np.mean(np.abs(Xn @ w)**2)
        return 10 * np.log10(Ps / (Pi + Pn + 1e-12))

    print("\n [+] Performance de Réjection (SINR) :")
    for name, w in [("OMP", w_omp), ("MUSIC", w_mus), ("MVDR", w_mvd)]:
        s_val = calculate_sinr(w, meta["Xs"], meta["Xi"], meta["Xn"])
        print(f"     {name:<5} : {s_val:>6.2f} dB")

    # -------------------------------------------------------------------------
    # Visualisation des "Nulls" (Diagrammes de Rayonnement)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    test_angles = np.linspace(-90, 90, 361)

    for ax, (name, w_bf) in zip(axes, [("OMP", w_omp), ("MUSIC", w_mus), ("MVDR", w_mvd)]):
        af = np.array([np.abs(np.vdot(ant.sv(a), w_bf))**2 for a in test_angles])
        af_db = 10 * np.log10(af / (np.max(af) + 1e-12) + 1e-6)
        ax.plot(test_angles, af_db, 'b-', lw=1.5)
        ax.axvline(ANG_TRUE, color='g', ls='--', lw=2, label=f'Cible {ANG_TRUE}°')
        ax.axvline(ANG_INTERF, color='r', ls='--', lw=2, label=f'Jammer {ANG_INTERF}°')
        ax.set_xlim(-90, 90); ax.set_ylim(-50, 2)
        ax.set_title(f"Diagramme de {name}")
        ax.set_xlabel("Angle d'incidence (°)"); ax.set_ylabel("Gain (dB)")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/test4_beamformers.png", dpi=150)
    print("\n ✅ Rapport complet exporté : results/test4_beamformers.png")
    print(" ✅ Validation algorithmique (Module 4) terminée.\n")