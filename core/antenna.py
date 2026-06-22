"""
=============================================================================
MODULE      : antenna.py (MODULE 2)
DESCRIPTION : Modélisation physique d'un réseau d'antennes ULA (Uniform Linear Array).
              Génère les vecteurs de pointage (Steering Vectors) et calcule 
              le dictionnaire spatial utilisé par l'algorithme OMP.
              Intègre une matrice de couplage mutuel (Toeplitz) pour simuler
              les interactions électromagnétiques réelles entre les éléments.
AUTEUR      : ELHANI SOUFYANE — PFE 2026
=============================================================================
"""

import numpy as np
from typing import Tuple, Optional, Set
import sys
import os

# Permet l'importation propre du fichier de configuration global
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import NUM_ANTENNAS, FREQ_HZ, C_LIGHT, ANGLE_GRID


class Antenna:
    """
    Modèle mathématique du réseau linéaire uniforme (ULA).
    Gère la géométrie spatiale, les déphasages ondulatoires et les pannes matérielles.
    """
    def __init__(self, M: int = NUM_ANTENNAS, mutual_coupling: bool = True):
        """
        Initialise l'architecture de l'antenne.
        
        Args:
            M (int) : Nombre d'éléments radians sur le réseau.
            mutual_coupling (bool) : Activation des perturbations physiques de proximité.
        """
        self.M: int = M
        self.wl: float = C_LIGHT / FREQ_HZ     # Longueur d'onde (λ)
        self.d: float = self.wl / 2            # Espacement critique entre éléments (λ/2)
        self.failed: Set[int] = set()          # Registre des antennes hors-service
        self.mutual_coupling: bool = mutual_coupling

        # ---------------------------------------------------------------------
        # MODÉLISATION DU COUPLAGE MUTUEL ÉLECTROMAGNÉTIQUE
        # Les ondes émises/reçues par une antenne perturbent ses voisines.
        # Modélisé par une matrice de Toeplitz C_{m,n} = c_val^{|m-n|}
        # ---------------------------------------------------------------------
        self.C: np.ndarray = np.eye(self.M, dtype=np.complex128)
        if self.mutual_coupling:
            # Coefficient typique : atténuation de 0.3 et déphasage de 60° (π/3)
            c_val = 0.3 * np.exp(1j * np.pi / 3) 
            for i in range(self.M):
                for j in range(self.M):
                    self.C[i, j] = c_val ** abs(i - j)

    def reset(self) -> None:
        """Restaure l'intégrité matérielle de 100% des éléments du réseau."""
        self.failed = set()

    def set_fail(self, nf: int) -> None:
        """
        Détruit virtuellement 'nf' éléments du réseau (Pannes aléatoires).
        Utilisé dans robustness_benchmark.py pour tester la tolérance aux pannes du FPGA.
        """
        self.failed = set()
        if nf > 0:
            # Sélectionne sans remise 'nf' antennes à déconnecter
            chosen = np.random.choice(self.M, min(nf, self.M - 1), replace=False)
            self.failed = set(int(i) for i in chosen)
        if self.failed:
            print(f"   [!] ALERTE MATÉRIELLE : Antennes {sorted(self.failed)} déconnectées.")

    def sv(self, ang_deg: float) -> np.ndarray:
        """
        Calcule le Vecteur Directeur (Steering Vector) pour un angle d'arrivée.
        
        Formule mathématique : 
        a(θ) = [1, e^{-j(2π/λ)d*sin(θ)}, ..., e^{-j(2π/λ)(M-1)d*sin(θ)}]^T
        
        Si le couplage mutuel est activé : a_réel(θ) = C @ a(θ)
        """
        n = np.arange(self.M)
        
        # 1. Calcul du déphasage géométrique idéal
        phase = -1j * 2 * np.pi * self.d * np.sin(np.radians(ang_deg)) * n / self.wl
        v_ideal = np.exp(phase)
        
        # 2. Application de la distorsion électromagnétique (Couplage)
        v_coupled = self.C @ v_ideal

        # 3. Application du masque matériel (Antennes HS forcent le signal à 0)
        for i in self.failed:
            v_coupled[i] = 0.0
            
        return v_coupled

    def dictionary(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Génère la matrice de balayage D (Dictionnaire spatial).
        C'est cette matrice mathématique qui est utilisée par l'OMP FPGA pour
        comparer le signal reçu avec toutes les directions possibles de l'espace.
        
        Returns:
            D (np.ndarray) : Matrice normalisée (M lignes = Antennes, N colonnes = Angles)
            ANGLE_GRID (np.ndarray) : Vecteur des angles correspondants
        """
        D = np.array([self.sv(a) for a in ANGLE_GRID]).T   
        
        # Normalisation en norme L2 pour garantir la stabilité de l'algorithme OMP
        norms = np.linalg.norm(D, axis=0, keepdims=True)
        # Sécurité division par zéro (cas extrême où toutes les antennes sont HS)
        norms = np.where(norms < 1e-10, 1.0, norms)
        
        return D / norms, ANGLE_GRID

    def array_factor(self, ang_deg: float, w: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simule le Diagramme de Rayonnement spatial (Gain angulaire).
        Formule : AF(θ) = |w^H * a(θ)|²
        """
        # Si aucun poids n'est fourni, on utilise le pointage conjugué idéal
        if w is None:
            w = self.sv(ang_deg)
            w = w / (np.linalg.norm(w) + 1e-12)
            
        angles = np.linspace(-90, 90, 361)
        # vdot() calcule le produit scalaire complexe conjugué
        af = np.array([np.abs(np.vdot(self.sv(a), w))**2 for a in angles])
        
        return angles, af / (np.max(af) + 1e-12)

    def info(self) -> None:
        """Affiche les paramètres structuraux et l'état de santé du matériel."""
        print(f"\n📡 Architecture ULA : M={self.M} éléments | Espacement d={self.d*100:.1f} cm")
        print(f"   Fréquence Porteuse : {FREQ_HZ/1e9:.2f} GHz (λ={self.wl*100:.1f} cm)")
        print(f"   Modélisation Électromagnétique (Couplage Toeplitz) : {'ACTIVÉE' if self.mutual_coupling else 'DÉSACTIVÉE'}")
        
        if self.failed:
            print(f"   Statut : DÉGRADÉ (Éléments HS : {sorted(self.failed)})")
        else:
            print("   Statut : NOMINAL (100% opérationnel)")


# =============================================================================
# BLOC DE TEST UNITAIRE ET GÉNÉRATION DE RAPPORTS VISUELS
# =============================================================================
if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs("results", exist_ok=True)

    print("="*60)
    print("   TEST MODULE 2 : PHYSIQUE DE L'ANTENNE ET DIAGRAMMES")
    print("="*60)

    ant = Antenna(M=NUM_ANTENNAS, mutual_coupling=True)
    ant.info()

    # 1. Validation de l'équation vectorielle
    sv_30 = ant.sv(30.0)
    print(f"\n [+] Vecteur Directeur sv(30°) - Composante Réelle : \n     {np.round(sv_30.real, 3)}")

    # 2. Validation de la génération du dictionnaire
    D, angles_grid = ant.dictionary()
    print(f"\n [+] Intégrité du Dictionnaire OMP : Matrice D générée {D.shape}")

    # 3. Tracés radiométriques
    print(" [+] Exportation du diagramme de rayonnement vers 'results/'...")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    test_angles = [0.0, 30.0, -45.0]

    for ax, ang in zip(axes, test_angles):
        theta, af = ant.array_factor(ang)
        af_db = 10 * np.log10(af + 1e-6)  # Plancher dynamique à -60dB
        
        ax.plot(theta, af_db, 'b-', lw=2, label='Diagramme de Puissance')
        ax.axvline(ang, color='r', ls='--', lw=1.5, label=f'Cible = {ang}°')
        ax.axhline(-3, color='g', ls=':', alpha=0.8, label='Largeur Faisceau -3 dB')
        
        ax.set_xlim(-90, 90)
        ax.set_ylim(-40, 2)
        ax.set_xlabel("Angle d'Incidence (°)")
        ax.set_ylabel("Gain Relatif (dB)")
        ax.set_title(f"Pointage Mécanique : {ang}°")
        ax.legend(loc='lower center', fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/test2_antenna.png", dpi=150)
    
    # 4. Simulation d'Avarie
    print("\n [+] Simulation d'impact météorologique/débris (Pertes matérielles)...")
    ant.set_fail(2)
    sv_fail = ant.sv(30.0)
    print(f"     Vecteur sv(30°) après destruction de 2 éléments : \n     {np.round(sv_fail, 2)}")

    print("\n ✅ Rapport visuel sauvegardé : results/test2_antenna.png")
    print(" ✅ Validation du Module 2 terminée.\n")