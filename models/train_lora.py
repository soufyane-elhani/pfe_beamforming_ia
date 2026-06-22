"""
=============================================================================
MODULE      : train_lora.py
DESCRIPTION : Script d'entraînement et de validation du DeepBeamformer
              sur de vrais signaux LoRa pré-traités et bruités.
              VERSION EXPERT : Entraînement robuste (Faible SNR, 200 Époques)
=============================================================================
"""

import os
import sys

# Ajouter le dossier parent au chemin Python pour trouver 'config'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from config import NUM_ANTENNAS
from core.lora_loader import LoRaSignalLoader
from core.antenna import Antenna
from core.channel import Channel, Doppler
from core.beamformers import features
from models.neural_models import DeepBeamformer, bf_loss

# =============================================================================
# 1. INITIALISATION DES COMPOSANTS PHYSIQUES ET CHARGEMENT RAM
# =============================================================================
print("[+] Chargement des composants matériels et des fichiers LoRa...")
ant = Antenna(M=NUM_ANTENNAS, mutual_coupling=True)
chan = Channel(ant, K_db=3.0)
dop = Doppler()

# Instanciation de ton chargeur orienté objet (charge les fichiers en RAM 1 seule fois)
lora_loader = LoRaSignalLoader(n=5) 

input_dim = 3 * NUM_ANTENNAS
model = DeepBeamformer(input_dim=input_dim, M=NUM_ANTENNAS)

# Optimiseur Adam (taux d'apprentissage standard)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# =============================================================================
# 2. PIPELINE DE CRÉATION DE LA DONNÉE (Dataset Generator)
# =============================================================================
def generate_real_lora_batch(batch_size=64):
    """Génère un batch de caractéristiques spatiales à partir des signaux réels"""
    x_batch = []
    sv_r_target = []
    sv_i_target = []
    
    for _ in range(batch_size):
        angle_cible = float(np.random.uniform(-60, 60))
        
        # Tirage stochastique d'un fragment LoRa
        s_raw = lora_loader.rand(n=200) 
        
        # MODIFICATION 1 : "Train Hard, Fight Easy"
        # On force un SNR très faible (3.0 dB) pour obliger l'IA à extraire 
        # les motifs enfouis dans le bruit.
        X_received, meta = chan.simulate(s_raw, angle_cible, snr_db=3.0)
        
        # Compensation Doppler
        fd_hat = dop.estimate(X_received)
        X_compensated = dop.compensate(X_received, fd_hat)
        
        # Extraction des caractéristiques matérielles (Features)
        f = features(X_compensated, M=NUM_ANTENNAS)
        x_batch.append(f)
        
        # Vérité terrain (Ground Truth)
        a_target = ant.sv(angle_cible)
        sv_r_target.append(a_target.real)
        sv_i_target.append(a_target.imag)
        
    return (torch.FloatTensor(np.array(x_batch)), 
            torch.FloatTensor(np.array(sv_r_target)), 
            torch.FloatTensor(np.array(sv_i_target)))

# =============================================================================
# 3. BOUCLE D'ENTRAÎNEMENT OPÉRATIONNELLE (MODE EXPERT)
# =============================================================================
if __name__ == "__main__":
    print("="*60)
    print(" 🚀 DÉBUT DE L'ENTRAÎNEMENT DU RÉSEAU DE NEURONES (V2) 🚀")
    print("="*60)
    
    model.train()
    
    # MODIFICATION 2 : On laisse le temps à l'IA d'apprendre (200 époques)
    TOTAL_EPOCHS = 200
    
    for epoch in range(TOTAL_EPOCHS):
        
        # MODIFICATION 3 : Batch plus large (64) pour des gradients plus stables
        x, sv_r, sv_i = generate_real_lora_batch(batch_size=64)
        
        optimizer.zero_grad()
        wr, wi = model(x)
        
        # Calcul de la perte physique invariante à la phase
        loss = bf_loss(wr, wi, sv_r, sv_i)
        
        loss.backward()
        optimizer.step()
        
        # Affichage tous les 10 époques pour suivre la progression
        if (epoch + 1) % 10 == 0:
            print(f"    Époque {epoch+1:3d}/{TOTAL_EPOCHS} | Erreur Spatiale (Loss) : {loss.item():.5f}")

    # =========================================================================
    # 4. SAUVEGARDE DU MODÈLE ROBUSTE
    # =========================================================================
    os.makedirs("results", exist_ok=True)
    chemin_sauvegarde = "results/deep_beamformer_lora_robust.pth"
    torch.save(model.state_dict(), chemin_sauvegarde)
    
    print("="*60)
    print(f" ✅ SUCCÈS ! Cerveau IA Expert sauvegardé sous '{chemin_sauvegarde}'")
    print("="*60)
    print("\n[!] Prochaine étape : Relancer 'evaluate_lora.py' pour constater l'amélioration.")