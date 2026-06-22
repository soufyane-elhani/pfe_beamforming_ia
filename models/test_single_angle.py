"""
=============================================================================
MODULE      : test_single_angle.py
DESCRIPTION : Test d'inférence manuel de l'IA sur un angle précis choisi 
              par l'utilisateur, avec génération du diagramme de rayonnement.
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
print(" 🎯 TEST MANUEL DU DEEP BEAMFORMER 🎯")
print("="*60)

# =============================================================================
# 1. PARAMÈTRE UTILISATEUR : CHOISIS TON ANGLE ICI !
# =============================================================================
ANGLE_CIBLE_TEST = 30.0  # <--- Change cette valeur entre -60 et +60 !

# =============================================================================
# 2. CHARGEMENT DU SYSTÈME ET DE L'IA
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
else:
    print(f"[!] ERREUR : Poids introuvables ({chemin_poids})")
    sys.exit()

# =============================================================================
# 3. GÉNÉRATION DU SIGNAL ET INFÉRENCE IA
# =============================================================================
print(f"\n[+] Simulation d'un signal LoRa provenant de : {ANGLE_CIBLE_TEST}°")

with torch.no_grad():
    # Création du signal physique
    s_raw = lora_loader.rand(n=200)
    X_rx, _ = chan.simulate(s_raw, ANGLE_CIBLE_TEST, snr_db=5.0) # Bruit ambiant
    fd_hat = dop.estimate(X_rx)
    X_comp = dop.compensate(X_rx, fd_hat)
    
    # L'IA "écoute" et génère les poids d'antenne
    f_in = features(X_comp, M=NUM_ANTENNAS)
    x_tensor = torch.FloatTensor(f_in).unsqueeze(0)
    wr, wi = model(x_tensor)
    
    # Reconstitution du vecteur complexe
    w_ia = wr.numpy().flatten() + 1j * wi.numpy().flatten()

# =============================================================================
# 4. CALCUL DE L'ANGLE ET DESSIN DU FAISCEAU
# =============================================================================
# Calcul mathématique de l'angle estimé
diff_phase = np.angle(w_ia[1]) - np.angle(w_ia[0])
diff_phase = (diff_phase + np.pi) % (2 * np.pi) - np.pi 
angle_predit = np.degrees(np.arcsin(np.clip(diff_phase / (-np.pi), -1.0, 1.0)))

erreur = abs(ANGLE_CIBLE_TEST - angle_predit)

print(f" -> L'IA estime que le signal vient de : {angle_predit:.2f}°")
print(f" -> Erreur absolue : {erreur:.2f}°")

# Génération du graphique pour prouver que ça marche
angles_plot = np.linspace(-90, 90, 361)
af_ia = np.zeros(len(angles_plot))

# Calcul du diagramme de rayonnement (Gain spatial)
w_norm = w_ia / (np.linalg.norm(w_ia) + 1e-12)
for i, a in enumerate(angles_plot):
    a_vec = ant.sv(a)
    af_ia[i] = np.abs(np.vdot(a_vec, w_norm))**2

af_ia_db = 10 * np.log10(af_ia / np.max(af_ia) + 1e-12)
af_ia_db = np.clip(af_ia_db, -40, 5)

plt.figure(figsize=(8, 5))
plt.plot(angles_plot, af_ia_db, 'b-', lw=2, label="Faisceau généré par l'IA")
plt.axvline(ANGLE_CIBLE_TEST, color='g', linestyle='--', lw=2, label=f"Position Réelle ({ANGLE_CIBLE_TEST}°)")
plt.title(f"Test Manuel : Cible à {ANGLE_CIBLE_TEST}° | Erreur: {erreur:.2f}°")
plt.xlabel("Angle d'Incidence (°)")
plt.ylabel("Gain (dB)")
plt.xlim(-90, 90)
plt.ylim(-40, 2)
plt.grid(True, alpha=0.3)
plt.legend()

os.makedirs("results", exist_ok=True)
plt.tight_layout()
plt.savefig("results/test_single_angle.png", dpi=150)
print("\n ✅ Graphique du faisceau généré -> results/test_single_angle.png")