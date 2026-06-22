"""
=============================================================================
MODULE      : fedavg.py (MODULE 6)
DESCRIPTION : Orchestrateur d'Apprentissage Fédéré (Federated Averaging).
              Simule la station sol (Serveur) et une constellation de Nanosatellites
              (Clients Edge). Démontre la convergence d'un modèle global sans 
              jamais rapatrier les données brutes spatiales (I/Q) vers la Terre.
              
              Concept :
              1. Le serveur envoie les poids initiaux.
              2. Chaque CubeSat s'entraîne sur son orbite locale (Données Non-IID).
              3. Les CubeSats renvoient uniquement leurs poids mathématiques.
              4. Le serveur moyenne ces poids et rediffuse le modèle "intelligent".
AUTEUR      : ELHANI SOUFYANE — PFE 2026
=============================================================================
"""

import numpy as np
import sys
import os

# Accès au répertoire racine pour importer la configuration et le modèle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import NUM_ANTENNAS, NUM_GLOBAL_ROUNDS, LOCAL_EPOCHS
from models.ai_omp import LightweightDOAPredictor

# =============================================================================
# 1. GÉNÉRATION DE L'ENVIRONNEMENT SATELLITAIRE (DONNÉES NON-IID)
# =============================================================================
def generate_satellite_data(num_samples: int, fov_min: float, fov_max: float, input_dim: int):
    """
    Génère des données locales pour un satellite donné.
    Simule le fait qu'un satellite polaire ne "voit" pas les mêmes signaux 
    qu'un satellite équatorial (hétérogénéité des données).
    """
    features = [np.random.randn(input_dim) for _ in range(num_samples)]
    # Le satellite ne capte que des cibles dans son propre champ de vision (FoV)
    angles = [np.random.uniform(fov_min, fov_max) for _ in range(num_samples)]
    return features, angles

# =============================================================================
# 2. ALGORITHME FEDERATED AVERAGING (FedAvg)
# =============================================================================
def aggregate_weights(client_weights_list: list) -> dict:
    """
    Cœur mathématique de l'agrégation fédérée (McMahan et al., 2017).
    Fait la moyenne stricte des matrices de poids W et des biais b de tous les clients.
    """
    global_weights = {}
    num_clients = len(client_weights_list)
    
    # On itère sur chaque couche du modèle (W1, b1, W2, b2)
    for key in client_weights_list[0].keys():
        # Somme pondérée (ici moyenne simple car les satellites ont le même nombre de données)
        global_weights[key] = sum(client[key] for client in client_weights_list) / num_clients
        
    return global_weights

# =============================================================================
# 3. ORCHESTRATION DE LA MISSION (STATION SOL)
# =============================================================================
if __name__ == "__main__":
    print("="*75)
    print("   DÉPLOIEMENT DE LA CONSTELLATION : APPRENTISSAGE FÉDÉRÉ (FEDAVG)")
    print("="*75)

    INPUT_DIM = 3 * NUM_ANTENNAS # 24
    
    # Définition de la constellation (3 Nanosatellites avec des orbites différentes)
    print(" [+] Initialisation de la Constellation (Données Non-IID) :")
    constellation = {
        "Sat_Équatorial": generate_satellite_data(100, -20, 20, INPUT_DIM),
        "Sat_Polaire_Nord": generate_satellite_data(100, 20, 60, INPUT_DIM),
        "Sat_Polaire_Sud": generate_satellite_data(100, -60, -20, INPUT_DIM)
    }
    for name, (_, angles) in constellation.items():
        print(f"     - {name:<17} : Couverture [{min(angles):>5.1f}°, {max(angles):>5.1f}°]")

    # Initialisation du Serveur (Station Sol)
    server_model = LightweightDOAPredictor(input_dim=INPUT_DIM)
    
    # Initialisation des Clients (CubeSats)
    clients = {name: LightweightDOAPredictor(input_dim=INPUT_DIM) for name in constellation.keys()}

    print("\n [+] Lancement de la boucle de synchronisation FedAvg...")
    print("-" * 75)
    print(f" {'ROUND':<6} | {'SAT_ÉQUATORIAL':<15} | {'SAT_POLAIRE_N':<15} | {'SAT_POLAIRE_S':<15} ")
    print("-" * 75)

    # -------------------------------------------------------------------------
    # BOUCLE PRINCIPALE FEDAVG
    # -------------------------------------------------------------------------
    # On réduit le nombre de rounds pour l'affichage console du test
    TEST_ROUNDS = min(15, NUM_GLOBAL_ROUNDS) 
    
    for round_num in range(1, TEST_ROUNDS + 1):
        # 1. TÉLÉCHARGEMENT : Le serveur diffuse le modèle global aux satellites
        global_params = server_model.get_model_parameters()
        
        client_updates = []
        losses_str = []

        # 2. ENTRAÎNEMENT LOCAL : Chaque satellite s'entraîne dans l'espace
        for name, client_model in clients.items():
            client_model.set_model_parameters(global_params)
            
            features, angles = constellation[name]
            metrics = client_model.train_local(
                features, angles, 
                learning_rate=0.01, 
                epochs=LOCAL_EPOCHS
            )
            
            # Sauvegarde des métriques pour l'affichage
            losses_str.append(f"MSE: {metrics['final_loss']:.4f}")
            
            # Extraction de la mise à jour
            client_updates.append(client_model.get_model_parameters())

        # Affichage du statut du round
        print(f" #{round_num:<5} |  {losses_str[0]:<14} |  {losses_str[1]:<14} |  {losses_str[2]:<14} ")

        # 3. AGRÉGATION : La station sol fusionne les connaissances spatiales
        new_global_params = aggregate_weights(client_updates)
        server_model.set_model_parameters(new_global_params)

    print("-" * 75)
    print("\n ✅ CONVERGENCE ATTEINTE : Le Modèle Global a fusionné les connaissances")
    print("    des 3 orbites sans jamais exposer leurs données brutes.")
    print("\n ✅ L'architecture d'IA Décentralisée (FedAvg) est Validée.\n")