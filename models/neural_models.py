"""
=============================================================================
MODULE      : neural_models.py
DESCRIPTION : Bibliothèque d'Architectures Deep Learning (PyTorch).
              Contient deux approches d'Intelligence Artificielle Spatiale :
              
              1. DOAEstimator : Prédit la direction d'arrivée (DoA) via une 
                 régression sin/cos continue. Inclus un pipeline de quantification
                 INT8 pour générer des fichiers d'en-tête (.h) compatibles FPGA.
              
              2. DeepBeamformer : Architecture de type "End-to-End" qui ingère 
                 le signal et recrache directement les poids complexes d'antenne,
                 entraînée par une fonction de perte (bf_loss) invariante à la phase.
AUTEUR      : ELHANI SOUFYANE — PFE 2026
=============================================================================
"""

import torch
import torch.nn as nn
import numpy as np
import sys
import os

# Accès au répertoire parent
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import NUM_ANTENNAS


# =============================================================================
# 1. DOA ESTIMATOR (Prédiction d'Angle par Régression)
# =============================================================================
class DOAEstimator(nn.Module):
    """
    Réseau de Neurones Profond pour l'estimation de la Direction d'Arrivée (DoA).
    
    Astuce Mathématique (Régression Sin/Cos) :
    Prédire un angle brut génère des discontinuités (ex: la distance entre -179° 
    et +179° est perçue comme immense par une fonction MSE, alors qu'elle est de 2°).
    En prédisant le vecteur [cos(θ), sin(θ)], la fonction d'erreur (Loss) devient 
    géométriquement cohérente partout.
    """
    def __init__(self, input_dim, num_classes=None):
        super().__init__()
        # Architecture Feed-Forward profonde optimisée
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),       # Accélère la convergence et réduit l'Internal Covariate Shift
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        # La tête de sortie force les prédictions dans l'espace bidimensionnel [-1, 1]²
        self.head = nn.Linear(128, 2) 

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Passe avant. Retourne un tenseur contenant (cos(θ_hat), sin(θ_hat))."""
        return torch.tanh(self.head(self.net(x)))

    def predict_angle(self, feat_np: np.ndarray) -> float:
        """
        Inférence en production.
        Prend des features NumPy, fait passer l'information dans le réseau, 
        et recombine le cosinus/sinus via l'arc tangente (atan2).
        """
        self.eval() # Désactive le Dropout et fixe le BatchNorm
        with torch.no_grad():
            x = torch.FloatTensor(feat_np).unsqueeze(0)
            y = self(x).squeeze(0)
            # Recomposition de l'angle à partir de ses composantes vectorielles
            angle = torch.atan2(y[1], y[0]).item() * 180.0 / np.pi
        return float(angle)

    def count_parameters(self) -> int:
        """Profilage de la mémoire du modèle (Utile pour évaluer le SWaP)."""
        return sum(p.numel() for p in self.parameters())

    def export_weights_int8(self, output_dir="fpga_weights"):
        """
        Quantification Post-Entraînement (PTQ) pour Synthèse Matérielle.
        
        Convertit les poids Float32 (32 bits) en Int8 (8 bits), divisant la 
        mémoire RAM requise par 4 sur le FPGA (Zynq-7000).
        Génère directement le fichier C header (`doa_estimator_weights.h`) 
        pour Vivado / Vitis HLS.
        """
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "doa_estimator_weights.h")
        
        with open(path, "w") as f:
            f.write("/* ===================================================== */\n")
            f.write("/* AUTOGÉNÉRÉ : POIDS INT8 QUANTIFIÉS POUR VITIS HLS     */\n")
            f.write("/* ===================================================== */\n")
            f.write("#ifndef DOA_EST_H\n#define DOA_EST_H\n\n")
            
            for name, param in self.named_parameters():
                arr = param.detach().cpu().numpy()
                
                # Formule de quantification symétrique : w_q = round( (127 / max|w|) * w )
                scale = 127.0 / (np.max(np.abs(arr)) + 1e-12)
                q = np.round(arr * scale).astype(np.int8)
                
                safe_name = name.replace('.', '_')
                f.write(f"// Tensor: {name} | Shape: {arr.shape} | Scale Factor: {scale:.4f}\n")
                f.write(f"const signed char {safe_name}[] = {{")
                f.write(",".join(str(int(v)) for v in q.flatten()))
                f.write("};\n\n")
                
            f.write("#endif  // DOA_EST_H\n")
        print(f" [+] SUCCÈS : Fichier C Header (INT8) généré pour le FPGA -> {path}")


# =============================================================================
# 2. DEEP BEAMFORMER (Synthèse Directe des Poids par IA)
# =============================================================================
class DeepBeamformer(nn.Module):
    """
    Réseau "End-to-End".
    Apprend à générer les poids d'antennes complexes (Amplitude + Phase) 
    sans intermédiaire géométrique.
    """
    def __init__(self, input_dim, M=NUM_ANTENNAS):
        super().__init__()
        self.M = M
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),  # Prévention du sur-apprentissage (Overfitting)
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        # Séparation de la sortie en deux têtes (Réel et Imaginaire)
        self.w_real = nn.Linear(64, M)
        self.w_imag = nn.Linear(64, M)

    def forward(self, x: torch.Tensor):
        """Retourne (w_r, w_i) sous contrainte de norme unitaire (||w|| = 1)."""
        h = self.encoder(x)
        wr = self.w_real(h)
        wi = self.w_imag(h)
        # Normalisation L2 explicite pour garantir le respect du bilan de liaison
        norm = torch.sqrt(torch.sum(wr**2 + wi**2, dim=-1, keepdim=True) + 1e-12)
        return wr / norm, wi / norm

    def predict_weights(self, feat_np: np.ndarray) -> np.ndarray:
        """Inférence : Retourne un vecteur numpy complexe de dimension M."""
        self.eval()
        with torch.no_grad():
            x = torch.FloatTensor(feat_np).unsqueeze(0)
            wr, wi = self(x)
            w = wr.numpy().flatten() + 1j * wi.numpy().flatten()
        return w / (np.linalg.norm(w) + 1e-12)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# =============================================================================
# 3. FONCTION DE PERTE INVARIANTE À LA PHASE (bf_loss)
# =============================================================================
def bf_loss(wr: torch.Tensor, wi: torch.Tensor, sv_r: torch.Tensor, sv_i: torch.Tensor) -> torch.Tensor:
    """
    Loss personnalisée pour l'entraînement du DeepBeamformer.
    L = 1 - E[|a^H * w|²]
    
    C'est une loss physique (Physics-Informed) :
    La "Phase Absolue" du signal n'a aucune importance en télécommunications,
    seule la différence de phase relative entre les antennes (qui crée le faisceau)
    compte. Cette fonction est mathématiquement invariante à la rotation de phase globale.
    """
    norm = torch.sqrt(torch.sum(wr**2 + wi**2, dim=-1, keepdim=True) + 1e-12)
    wr_n = wr / norm
    wi_n = wi / norm

    # Développement du produit scalaire complexe conjugué
    real_part = torch.sum(sv_r * wr_n + sv_i * wi_n, dim=-1)
    imag_part = torch.sum(sv_r * wi_n - sv_i * wr_n, dim=-1)
    
    # Gain spatial généré par l'antenne dans la direction voulue
    gain = real_part**2 + imag_part**2
    
    # On minimise l'inverse du gain (Objectif : Gain = 1 -> Loss = 0)
    return 1.0 - torch.mean(gain)


# =============================================================================
# BLOC DE VALIDATION : ENTRAÎNEMENT ET QUANTIFICATION
# =============================================================================
if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs("results", exist_ok=True)

    print("="*60)
    print("   TEST MODULE 5.2 : PYTORCH DEEP BEAMFORMING & QUANTIFICATION")
    print("="*60)

    input_dim = 3 * NUM_ANTENNAS   # 24 features pour 8 antennes
    M = NUM_ANTENNAS

    # --- Évaluation de l'Architecture ---
    model_doa = DOAEstimator(input_dim)
    print("\n [+] Modèle 1 : DOA Estimator (Régression Sin/Cos)")
    print(f"     Charge mémoire : {model_doa.count_parameters():,} paramètres Float32")

    model_dbf = DeepBeamformer(input_dim, M)
    print("\n [+] Modèle 2 : Deep Beamformer (End-to-End)")
    print(f"     Charge mémoire : {model_dbf.count_parameters():,} paramètres Float32")

    x_test = torch.randn(4, input_dim)

    # --- Preuve de concept : Apprentissage du Deep Beamformer ---
    print("\n [+] Démonstration d'Apprentissage (Descente de Gradient ADAM) :")
    optimizer = torch.optim.Adam(model_dbf.parameters(), lr=0.01)

    # Scénario : On demande à l'IA d'apprendre à pointer un faisceau vers 30°
    ang_tgt = 30.0
    ant_sv = np.exp(-1j * np.pi * np.sin(np.radians(ang_tgt)) * np.arange(M))
    ant_sv /= np.linalg.norm(ant_sv)
    
    sv_r_tgt = torch.FloatTensor(ant_sv.real).unsqueeze(0).repeat(4, 1)
    sv_i_tgt = torch.FloatTensor(ant_sv.imag).unsqueeze(0).repeat(4, 1)
    
    losses = []
    for step in range(10):
        optimizer.zero_grad()
        wr_t, wi_t = model_dbf(x_test)
        loss = bf_loss(wr_t, wi_t, sv_r_tgt, sv_i_tgt)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if (step + 1) % 3 == 0:
            print(f"     Epoch {step+1:2d} | Loss : {loss.item():.5f} (Le faisceau se focalise...)")

    # --- Traduction Vitis HLS ---
    print("\n [+] Exécution de la routine de Quantification (Float32 -> INT8)")
    model_doa.export_weights_int8("results/fpga_test")

    # --- Rapport Visuel ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Graphe 1 : Courbe de chute de la Loss
    axes[0].plot(losses, 'r-o', lw=2, ms=6)
    axes[0].set_xlabel("Epochs d'apprentissage")
    axes[0].set_ylabel("Erreur Spatiale (bf_loss)")
    axes[0].set_title("Apprentissage du Faisceau (Cible 30°)")
    axes[0].grid(True, alpha=0.3)

    # Graphe 2 : Morphologie des Poids Générés
    with torch.no_grad():
        wr_f, wi_f = model_dbf(x_test[0:1])
    w_complex = wr_f.numpy().flatten() + 1j * wi_f.numpy().flatten()
    
    axes[1].bar(range(M), np.abs(w_complex), color='steelblue', alpha=0.8, label='Amplitude |w|')
    axes[1].bar(range(M), np.angle(w_complex) / np.pi, color='orange', alpha=0.6, label='Phase Relative (∠w/π)')
    axes[1].set_xlabel("Index de l'Antenne (M)")
    axes[1].set_ylabel("Valeur Numérique")
    axes[1].set_title("Cartographie des Poids Complexes Générés")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/test5_neural_models.png", dpi=150)
    print("\n ✅ Rapport complet exporté : results/test5_neural_models.png")
    print(" ✅ Validation algorithmique (Module 5.2) terminée.\n")
    torch.save(model_dbf.state_dict(), "results/deep_beamformer_trained.pth")
    print(" [+] Cerveau de l'IA sauvegardé avec succès !")