"""
=============================================================================
MODULE      : test_multiple_angles.py
DESCRIPTION : Balayage angulaire complet pour évaluer la précision du 
              DeepBeamformer sur toute la plage de vue de l'antenne (-60° à +60°).
=============================================================================
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib.pyplot as plt
from config import NUM_ANTENNAS
from core.lora_loader import LoRaSignalLoader
from core.antenna import Antenna
from core.channel import Channel, Doppler
from core.beamformers import features
from models.neural_models import DeepBeamformer

print("="*60)
print(" 📊 BANC DE TEST MULTI-ANGLES (BALAYAGE SPATIAL) 📊")
print("="*60)

# =============================================================================
# 1. INITIALISATION MATÉRIELLE ET CHARGEMENT IA
# =============================================================================
ant = Antenna(M=NUM_ANTENNAS, mutual_coupling=True)
chan = Channel(ant, K_db=3.0)
dop = Doppler()
lora_loader = LoRaSignalLoader(n=1)

input_dim = 3 * NUM_ANTENNAS
model = DeepBeamformer(input_dim=input_dim, M=NUM_ANTENNAS)
chemin_poids = "results/deep_beamformer_lora_robust.pth"

if os.path.exists(chemin_poids):
    model.load_state_dict(torch.load(chemin_poids))
    model.eval()
    print(f"[+] Modèle chargé : {chemin_poids}")
else:
    print(f"[!] ERREUR : Poids introuvables.")
    sys.exit()

# =============================================================================
# 2. DÉFINITION DU BALAYAGE (ANGLES À TESTER)
# =============================================================================
# On teste de -60° à +60° avec un pas de 4° (soit 31 points de test)
angles_cibles = np.arange(-60, 61, 4)
erreurs_moyennes_par_angle = []

print(f"[+] Lancement du balayage sur {len(angles_cibles)} angles distincts...")

# =============================================================================
# 3. BOUCLE DE BALAYAGE SPATIAL
# =============================================================================
with torch.no_grad():
    for angle in angles_cibles:
        erreurs_local = []
        
        # Pour chaque angle, on fait 10 essais avec des fragments LoRa différents 
        # pour moyenner l'effet du bruit
        for _ in range(10):
            s_raw = lora_loader.rand(n=200)
            X_rx, _ = chan.simulate(s_raw, float(angle), snr_db=5.0) # SNR réaliste
            fd_hat = dop.estimate(X_rx)
            X_comp = dop.compensate(X_rx, fd_hat)
            
            f_in = features(X_comp, M=NUM_ANTENNAS)
            x_tensor = torch.FloatTensor(f_in).unsqueeze(0)
            wr, wi = model(x_tensor)
            
            w_ia = wr.numpy().flatten() + 1j * wi.numpy().flatten()
            
            # Extraction de l'angle estimé
            diff_phase = np.angle(w_ia[1]) - np.angle(w_ia[0])
            diff_phase = (diff_phase + np.pi) % (2 * np.pi) - np.pi 
            angle_predit = np.degrees(np.arcsin(np.clip(diff_phase / (-np.pi), -1.0, 1.0)))
            
            erreurs_local.append(abs(angle - angle_predit))
            
        erreurs_moyennes_par_angle.append(np.mean(erreurs_local))

# =============================================================================
# 4. GÉNÉRATION DU GRAPHIQUE COMPORTEMENTAL
# =============================================================================
plt.figure(figsize=(10, 5.5))

# Zone verte : Précision excellente sous le HPBW (Largeur de faisceau)
plt.fill_between([-60, 60], [0, 0], [4.5, 4.5], color='green', alpha=0.1, label='Zone opérationnelle (HPBW Tolérance)')

# Courbe des erreurs
plt.plot(angles_cibles, erreurs_moyennes_par_angle, 'ro-', lw=2, ms=5, label='Erreur Absolue de l\'IA')

plt.title("Analyse Mathématique de l'Erreur de Pointage en fonction de l'Angle d'Incidence", fontsize=12, fontweight='bold')
plt.xlabel("Angle Réel de la Source LoRa (°)", fontsize=10)
plt.ylabel("Erreur Absolue de Prédiction (°)", fontsize=10)
plt.xlim(-65, 65)
plt.ylim(0, max(erreurs_moyennes_par_angle) + 2)
plt.grid(True, which='both', linestyle='--', alpha=0.5)
plt.legend(loc='upper center')

# Sauvegarde de la figure
os.makedirs("results", exist_ok=True)
plt.tight_layout()
plt.savefig("results/multi_angles_performance.png", dpi=150)

print("\n" + "="*60)
print(" 📊 BILAN DU BALAYAGE SPATIAL")
print("="*60)
print(f" -> Erreur minimale obtenue : {np.min(erreurs_moyennes_par_angle):.2f}° à {angles_cibles[np.argmin(erreurs_moyennes_par_angle)]}°")
print(f" -> Erreur maximale obtenue : {np.max(erreurs_moyennes_par_angle):.2f}° aux limites du réseau.")
print("="*60)
print(" ✅ Courbe de performance sauvegardée sous -> results/multi_angles_performance.png")
print("="*60)