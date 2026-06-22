"""
=============================================================================
MODULE      : evaluate_lora.py
DESCRIPTION : Évaluation finale du DeepBeamformer sur 100 signaux inconnus.
=============================================================================
"""

import os
import sys

# Ajouter le dossier parent au chemin Python
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from config import NUM_ANTENNAS
from core.lora_loader import LoRaSignalLoader
from core.antenna import Antenna
from core.channel import Channel, Doppler
from core.beamformers import features
from models.neural_models import DeepBeamformer

print("="*60)
print(" 🎯 ÉVALUATION FINALE DU MODÈLE DEEP BEAMFORMER (EXPERT) 🎯")
print("="*60)

# 1. INITIALISATION MATÉRIELLE
ant = Antenna(M=NUM_ANTENNAS, mutual_coupling=True)
chan = Channel(ant, K_db=3.0)
dop = Doppler()
lora_loader = LoRaSignalLoader(n=5)

# 2. CHARGEMENT DU CERVEAU ENTRAÎNÉ
input_dim = 3 * NUM_ANTENNAS
model = DeepBeamformer(input_dim=input_dim, M=NUM_ANTENNAS)
chemin_poids = "results/deep_beamformer_lora_robust.pth"

if os.path.exists(chemin_poids):
    model.load_state_dict(torch.load(chemin_poids))
    model.eval()  # Mode Test (bloque l'apprentissage)
    print(f"[+] Modèle Expert chargé avec succès depuis : {chemin_poids}")
else:
    print(f"[!] ERREUR : Le fichier {chemin_poids} n'existe pas.")
    sys.exit()

# 3. BOUCLE DE TEST (100 Scénarios aléatoires)
N_TESTS = 100
erreurs_absolues = []

print(f"\n[+] Lancement de {N_TESTS} tests sur des signaux LoRa inconnus (Bruit fort : SNR=5dB)...")

with torch.no_grad(): # Inférence pure, pas de calcul de gradients
    for i in range(N_TESTS):
        # Angle cible aléatoire
        angle_vrai = float(np.random.uniform(-50, 50))
        
        # Signal LoRa et perturbations
        s_raw = lora_loader.rand(n=200)
        X_rx, _ = chan.simulate(s_raw, angle_vrai, snr_db=5.0) 
        fd_hat = dop.estimate(X_rx)
        X_comp = dop.compensate(X_rx, fd_hat)
        
        # Extraction IA
        f_in = features(X_comp, M=NUM_ANTENNAS)
        x_tensor = torch.FloatTensor(f_in).unsqueeze(0)
        
        # Prédiction des poids d'antenne par l'IA
        wr, wi = model(x_tensor)
        w_complexe = wr.numpy().flatten() + 1j * wi.numpy().flatten()
        
        # Retrouver l'angle équivalent à partir des poids générés (Inversion trigonométrique)
        diff_phase = np.angle(w_complexe[1]) - np.angle(w_complexe[0])
        # Correction d'emballage de phase pour éviter les NaN
        diff_phase = (diff_phase + np.pi) % (2 * np.pi) - np.pi 
        angle_predit = np.degrees(np.arcsin(np.clip(diff_phase / (-np.pi), -1.0, 1.0)))
        
        erreur = abs(angle_vrai - angle_predit)
        erreurs_absolues.append(erreur)

# 4. BILAN DES PERFORMANCES
erreur_moyenne = np.mean(erreurs_absolues)
erreur_max = np.max(erreurs_absolues)
precision_sous_2_deg = np.sum(np.array(erreurs_absolues) < 2.0) / N_TESTS * 100

print("\n" + "="*60)
print(" 📊 BILAN DES PERFORMANCES (Jeu de Test Inconnu)")
print("="*60)
print(f" -> Erreur Angulaire Moyenne (RMSE) : {erreur_moyenne:.2f}°")
print(f" -> Erreur Maximale (Pire Scénario) : {erreur_max:.2f}°")
print(f" -> Taux de réussite (Erreur < 2°)  : {precision_sous_2_deg:.1f} %")
print("="*60)

if erreur_moyenne < 3.0:
    print(" ✅ CONCLUSION : Le modèle est robuste et prêt pour la quantification FPGA !")
else:
    print(" ⚠️ CONCLUSION : L'erreur est encore un peu élevée.")