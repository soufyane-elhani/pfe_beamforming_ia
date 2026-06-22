# Formation de Faisceaux Adaptative Pilotée par l'IA pour Nanosatellites
**توجيه الحزم التكيفي المدعوم بالذكاء الاصطناعي لاتصالات الأقمار الصناعية النانوية**

## Description / وصف المشروع
Ce dépôt contient le code source de mon Projet de Fin d'Études (PFE) d'ingénieur d'État en Systèmes Intelligents, Communicants et Mobiles (SICoM). Il propose une architecture hybride pour l'antennage adaptatif (Beamforming) embarqué sur nanosatellites (CubeSats) en orbite basse (LEO).

يحتوي هذا المستودع على الكود المصدري لمشروع التخرج. يقترح هذا المشروع بنية هجينة لتوجيه الحزم الهوائية (Beamforming) المدمجة على الأقمار الصناعية النانوية باستخدام الذكاء الاصطناعي لمعالجة الإشارات.

**Technologies clés / التقنيات الأساسية:**
* **Deep Learning (PyTorch) :** Modèle prédictif ultra-léger quantifié en INT8.
* **Algorithme OMP (Orthogonal Matching Pursuit) :** Optimisation parcimonieuse (Sparse Beamforming).
* **Federated Learning (FedAvg) :** Apprentissage distribué (التعلم الموحد) pour constellations satellites.
* **Co-Design Hardware/Software :** Synthèse HLS et implémentation sur SoC AMD Xilinx Zynq UltraScale+ (Kria K26C).

---

## Structure du Dépôt / هيكل المستودع

* `/software` : Code Python (Traitement du signal LoRa, réseaux de neurones, canal de propagation).
* `/hardware_hls` : Code C/C++ pour la Synthèse de Haut Niveau (Vitis HLS) de l'accélérateur matériel.
* `/hardware_vivado` : Scripts TCL pour régénérer le Block Design (Architecture matérielle SoC).

## Installation & Exécution / التثبيت والتشغيل

### 1. Environnement Logiciel (Python)
Pour installer les dépendances et lancer l'entraînement du modèle :
```bash
pip install -r requirements.txt
cd software
python train_lora.py