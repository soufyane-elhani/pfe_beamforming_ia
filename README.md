pfe_modular/
├── config.py                 # Configuration globale (Physique, SWaP, Hyperparamètres)
├── README.md                 # Documentation technique du projet
├── core/                     # Moteur Physique et RF
│   ├── antenna.py            # Modèle ULA, couplage mutuel et pannes matérielles
│   ├── beamformers.py        # Algorithmes de référence (OMP, MUSIC, MVDR)
│   ├── channel.py            # Canal de Rician, bruit thermique et Doppler
│   ├── lora_loader.py        # Ingestion des signaux I/O LoRa bruts
│   └── test_multi_signals.py # Validation théorique (Music & Multi-user)
├── data/lora_part001/        # Jeux de données bruts (.bin)
├── evaluation/
│   └── metrics.py            # Calcul des KPIs (SNR, BER, RMSE)
├── models/                   # Cœur Hybride IA & Orchestration
│   ├── ai_omp.py             # Modèle IA (MLP) et exécution OMP Guidé
│   ├── fedavg.py             # Simulateur de constellation (Apprentissage Fédéré)
│   ├── neural_models.py      # Modèles PyTorch et export quantifié INT8
│   ├── robustness_benchmark.py # Crash-tests (Anomalies spatiales)
│   └── test_collision.py     # Simulation collision spatiale (MU-MIMO)
└── results/                  # Exports (graphiques)


Dossier/Fichier,Rôle Principal
config.py,"Définit toutes les constantes physiques (10 GHz, 8 antennes, SWaP) utilisées par tout le projet."

core/,"Contient la physique ""réaliste"". C'est ici que tu simules le signal radio, les antennes (avec leurs pannes) et le canal de propagation (avec son Doppler)."

data/,Contient les signaux radio LoRa réels. Le lora_loader.py s'occupe de les normaliser pour tes tests.

evaluation/,"Contient le calcul des performances finales (SNR, taux d'erreur binaire) pour ton rapport."

models/,Le cerveau du système. Il fusionne l'IA (le MLP qui prédit la direction) avec l'algorithme OMP pour le beamforming rapide.

results/,Récupère tous tes graphiques de test et tes fichiers .h (weights INT8) générés pour le FPGA.

