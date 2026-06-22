// ============================================================================
// Fichier : hls_doa_estimator.cpp
// Description : Inférence HLS de l'IA DOAEstimator pour Xilinx Zynq
// PFE 2026 - Architecture Hybride Edge AI
// ============================================================================

#include "hls_math.h" 
#include <cmath>
#include "doa_estimator_weights.h" 

// --- Paramètres de l'Architecture ---
#define INPUT_DIM 24   
#define L1_DIM 256
#define L2_DIM 256
#define L3_DIM 128
#define OUTPUT_DIM 2   // La head sort (cos, sin)

typedef float data_t;

// Fonction ReLU
data_t relu(data_t x) {
    return (x > 0) ? x : (data_t)0.0;
}

// ============================================================================
// Fonction Principale (Top-Level Function)
// ============================================================================
void doa_estimator_hw(const data_t input_features[INPUT_DIM], data_t* estimated_angle) {
    
    // INTERFACES : Tout en AXI-Lite (Contourne le bug du driver aarch64 sur Windows)
    #pragma HLS INTERFACE s_axilite port=return bundle=CTRL
    #pragma HLS INTERFACE s_axilite port=input_features bundle=CTRL
    #pragma HLS INTERFACE s_axilite port=estimated_angle bundle=CTRL
    
    // Création d'un registre matériel local ultra-rapide sur le FPGA
    data_t local_features[INPUT_DIM];
    #pragma HLS ARRAY_PARTITION variable=local_features complete dim=1

    // Buffers pour les couches cachées
    data_t a1[L1_DIM];
    data_t a2[L2_DIM];
    data_t a3[L3_DIM];
    
    // 0. CHARGEMENT (Le FPGA lit les données envoyées par l'ARM)
    Load_Loop: for(int i = 0; i < INPUT_DIM; i++) {
        #pragma HLS PIPELINE II=1
        local_features[i] = input_features[i];
    }

    // --- COUCHE 1 (net.0) ---
    L1_Loop: for (int i = 0; i < L1_DIM; i++) {
        data_t z = (data_t)net_0_bias[i] / 622.4774f; 
        for (int j = 0; j < INPUT_DIM; j++) {
            z += local_features[j] * ((data_t)net_0_weight[i * INPUT_DIM + j] / 622.4138f);
        }
        a1[i] = relu(z);
    }

    // --- COUCHE 2 (net.3) ---
    L2_Loop: for (int i = 0; i < L2_DIM; i++) {
        data_t z = (data_t)net_3_bias[i] / 2034.7479f;
        for (int j = 0; j < L1_DIM; j++) {
            z += a1[j] * ((data_t)net_3_weight[i * L1_DIM + j] / 2032.0089f);
        }
        a2[i] = relu(z);
    }

    // --- COUCHE 3 (net.6) ---
    L3_Loop: for (int i = 0; i < L3_DIM; i++) {
        data_t z = (data_t)net_6_bias[i] / 2058.8198f;
        for (int j = 0; j < L2_DIM; j++) {
            z += a2[j] * ((data_t)net_6_weight[i * L2_DIM + j] / 2032.0593f);
        }
        a3[i] = relu(z);
    }

    // --- SORTIE (head) ---
    data_t cos_sin[OUTPUT_DIM];
    Head_Loop: for (int i = 0; i < OUTPUT_DIM; i++) {
        data_t z = (data_t)head_bias[i] / 3524.8228f;
        for (int j = 0; j < L3_DIM; j++) {
            z += a3[j] * ((data_t)head_weight[i * L3_DIM + j] / 1459.9639f);
        }
        cos_sin[i] = hls::tanh(z); 
    }
    
    // --- TRIGONOMÉTRIE FINALE ---
    data_t angle_rad = hls::atan2(cos_sin[1], cos_sin[0]);
    *estimated_angle = angle_rad * (180.0f / M_PI);
}