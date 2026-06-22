# =============================================================================
# evaluation/metrics.py — Métriques DOA et Beamforming
# =============================================================================
"""
MODULE 7 : Métriques
---------------------
Calcule toutes les métriques de performance :
  DOA  : RMSE, R², P_det, CI95
  BF   : SNR, SINR, BER, Null depth
  FPGA : DSP, puissance, latence

Test indépendant : python evaluation/metrics.py
"""
import numpy as np
import math
try:
    from sklearn.metrics import mean_squared_error, r2_score
except Exception:
    # Fallback implementations when scikit-learn is not available
    def mean_squared_error(y_true, y_pred):
        y_t = np.array(y_true, dtype=float)
        y_p = np.array(y_pred, dtype=float)
        return float(np.mean((y_t - y_p) ** 2))

    def r2_score(y_true, y_pred):
        y_t = np.array(y_true, dtype=float)
        y_p = np.array(y_pred, dtype=float)
        ss_res = np.sum((y_t - y_p) ** 2)
        ss_tot = np.sum((y_t - np.mean(y_t)) ** 2)
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        return float(1.0 - ss_res / ss_tot)
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import DETECTION_THRESHOLD_DEG, NUM_ANTENNAS, K_SPARSE


# =============================================================================
# OUTILS STATISTIQUES
# =============================================================================
def ci95(values):
    """Intervalle de confiance 95% pour la moyenne."""
    v = np.array(values, dtype=np.float64)
    if len(v) <= 1:
        return float(v.mean()), 0.0
    return float(np.mean(v)), float(1.96 * np.std(v, ddof=1) / np.sqrt(len(v)))


def ci95_rmse(y_true, y_pred, n_bootstrap=40):
    """
    RMSE avec IC95% par bootstrap.
    Robuste aux distributions non-gaussiennes.
    """
    yt, yp = np.array(y_true), np.array(y_pred)
    n = len(yt)
    if n <= 1:
        return float(np.sqrt(mean_squared_error(yt, yp))), 0.0

    rmse_list = []
    for _ in range(n_bootstrap):
        idx = np.random.randint(0, n, n)
        rmse_list.append(np.sqrt(mean_squared_error(yt[idx], yp[idx])))

    return float(np.mean(rmse_list)), float(1.96 * np.std(rmse_list, ddof=1))


# =============================================================================
# MÉTRIQUES DOA
# =============================================================================
class Metrics:

    @staticmethod
    def rmse(y_true, y_pred):
        """Root Mean Square Error en degrés."""
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))

    @staticmethod
    def r2(y_true, y_pred):
        """Coefficient de détermination R² (≥ 0 par convention)."""
        return float(max(0.0, r2_score(y_true, y_pred)))

    @staticmethod
    def pdet(y_true, y_pred, threshold=DETECTION_THRESHOLD_DEG):
        """
        Probabilité de détection : fraction d'estimations
        avec erreur < threshold degrés.
        """
        errors = np.abs(np.array(y_true) - np.array(y_pred))
        return float(np.mean(errors < threshold) * 100)

    @staticmethod
    def bf(meta, w, ant, ang_target, ang_interf=None):
        """
        Calcule les métriques de beamforming pour un vecteur de poids w.

        Sorties :
          snr   : SNR en sortie du beamformer (dB)
          sinr  : SINR en sortie (dB)
          ber   : Taux d'erreur binaire (BPSK, approximation Q-function)
          null  : Null depth vers le brouilleur (dB) si ang_interf fourni
        """
        Ps = np.mean(np.abs(meta["Xs"] @ w)**2)   # puissance signal
        Pi = np.mean(np.abs(meta["Xi"] @ w)**2)   # puissance interférence
        Pn = np.mean(np.abs(meta["Xn"] @ w)**2)   # puissance bruit

        snr  = 10 * np.log10(Ps / (Pn + 1e-12))
        sinr = 10 * np.log10(Ps / (Pi + Pn + 1e-12))

        # BER approximation BPSK
        sinr_lin = max(10**(sinr / 10), 1e-12)
        ber = float(np.clip(0.5 * math.erfc(math.sqrt(sinr_lin)), 1e-8, 0.5))

        # Gain vers la cible
        g_target = np.abs(np.vdot(ant.sv(ang_target), w))**2

        # Null depth vers le brouilleur
        null_depth = None
        if ang_interf is not None:
            g_interf   = np.abs(np.vdot(ant.sv(ang_interf), w))**2
            null_depth = float(10 * np.log10((g_target + 1e-12) / (g_interf + 1e-12)))

        return {
            "snr"  : float(snr),
            "sinr" : float(sinr),
            "ber"  : ber,
            "null" : null_depth,
        }

    @staticmethod
    def fpga(n_params, M=NUM_ANTENNAS, k=K_SPARSE):
        """
        Estimation analytique des ressources FPGA (Xilinx Artix-7 typique).
        NOTE : estimation simplifiée, pas de résultat post-synthèse Vivado.
        """
        dsp       = min(24, M * 2) + min(24, n_params // 200)
        power_w   = round(0.8 + dsp * 0.008, 2)
        # Latence estimée en µs
        ops       = M * len(np.arange(-90, 91, 2)) * 4 * k + n_params * 2
        latency   = round(ops // (max(dsp, 1) * 2) / 100.0, 2)

        return {
            "dsp"        : int(dsp),
            "dsp_total"  : 220,
            "power_w"    : power_w,
            "latency_us" : latency,
            "NOTE"       : "Analytical estimate, not post-synthesis Vivado results",
        }

    @staticmethod
    def print_doa_summary(results, methods):
        """Affiche un tableau récapitulatif des métriques DOA."""
        print(f"\n   {'Méthode':<10} {'RMSE':>8} {'±CI95':>7} {'R²':>6} {'Pdet%':>8}")
        print("   " + "-"*45)
        for mn in methods:
            d = results["doa"][mn]
            print(f"   {mn:<10} {d['rmse']:>7.2f}° "
                  f"{d['ci95']:>6.2f}° "
                  f"{d['r2']:>5.3f} "
                  f"{d['pdet']:>7.1f}%")


# =============================================================================
# TEST INDÉPENDANT
# =============================================================================
if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from core.antenna import Antenna
    from core.channel import Channel, Doppler
    from core.beamformers import mvdr, music, omp_full, features

    os.makedirs("results", exist_ok=True)
    ant  = Antenna(M=8)
    chan = Channel(ant)
    dop  = Doppler()
    D, angles = ant.dictionary()

    print("="*60)
    print("TEST MODULE 7 : Métriques")
    print("="*60)

    # Simulation
    N = 1000
    ANG = 20.0; ANG_J = -35.0
    s   = (np.random.choice([-1,1],N)+1j*np.random.choice([-1,1],N))/np.sqrt(2)
    s_j = (np.random.choice([-1,1],N)+1j*np.random.choice([-1,1],N))/np.sqrt(2)
    X, meta = chan.simulate(s, ANG, snr_db=15, jamming=True,
                             s_interf=s_j, ang_interf=ANG_J)
    fd = dop.estimate(X)
    Xc = dop.compensate(X, fd)

    w_mvd, ang_mvd = mvdr(Xc, ant, angles)
    w_mus, ang_mus = music(Xc, ant, angles)
    w_omp, _, ang_omp = omp_full(Xc, D, angles)

    # Test métriques DOA
    print(f"\n   Métriques DOA (angle vrai = {ANG}°) :")
    for name, ang_est in [("MVDR",ang_mvd),("MUSIC",ang_mus),("OMP",ang_omp)]:
        err = abs(ang_est - meta["ang_eff"])
        print(f"   {name:<8} angle={ang_est:.1f}°  erreur={err:.2f}°")

    # Simulation de 50 estimations pour RMSE/Pdet
    true_a, pred_a = [], []
    for _ in range(50):
        ang_r = np.random.uniform(-60, 60)
        s_r   = (np.random.choice([-1,1],200)+1j*np.random.choice([-1,1],200))/np.sqrt(2)
        Xr, mr = chan.simulate(s_r, ang_r, snr_db=15)
        _, ang_est_r = mvdr(Xr, ant, angles)
        true_a.append(mr["ang_eff"])
        pred_a.append(ang_est_r)

    rmse_v = Metrics.rmse(true_a, pred_a)
    r2_v   = Metrics.r2(true_a, pred_a)
    pdet_v = Metrics.pdet(true_a, pred_a)
    rm_bs, ci = ci95_rmse(true_a, pred_a)

    print(f"\n   MVDR sur 50 tests (angles aléatoires) :")
    print(f"   RMSE     = {rmse_v:.2f}°")
    print(f"   RMSE±CI95 = {rm_bs:.2f}° ± {ci:.2f}°")
    print(f"   R²       = {r2_v:.4f}")
    print(f"   Pdet     = {pdet_v:.1f}%")

    # Test métriques BF
    print(f"\n   Métriques BF (brouilleur à {ANG_J}°) :")
    for name, w in [("MVDR", w_mvd), ("MUSIC", w_mus), ("OMP", w_omp)]:
        b = Metrics.bf(meta, w, ant, meta["ang_eff"], ANG_J)
        print(f"   {name:<8} SNR={b['snr']:+.2f}dB  "
              f"SINR={b['sinr']:+.2f}dB  "
              f"BER={b['ber']:.4f}  "
              f"Null={b['null']:.2f}dB")

    # FPGA
    fpga = Metrics.fpga(100994)
    print(f"\n   FPGA (DOAEstimator, 100994 params) :")
    print(f"   DSP={fpga['dsp']}/{fpga['dsp_total']}  "
          f"Puissance={fpga['power_w']}W  "
          f"Latence={fpga['latency_us']}µs")
    print(f"   ⚠️  {fpga['NOTE']}")

    # Visualisation
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    errors_sorted = sorted(np.abs(np.array(true_a) - np.array(pred_a)))
    axes[0].plot(errors_sorted, 'b-o', ms=4, lw=1.5)
    axes[0].axhline(DETECTION_THRESHOLD_DEG, color='r', ls='--',
                    label=f'Seuil {DETECTION_THRESHOLD_DEG}°')
    axes[0].set_xlabel("Échantillon (trié)"); axes[0].set_ylabel("Erreur (°)")
    axes[0].set_title("Distribution des erreurs DOA (MVDR, 50 tests)")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].scatter(true_a, pred_a, s=20, alpha=0.6, c='steelblue')
    lim = [-65, 65]
    axes[1].plot(lim, lim, 'r--', lw=1.5, label='Idéal')
    axes[1].set_xlabel("Angle réel (°)"); axes[1].set_ylabel("Angle estimé (°)")
    axes[1].set_title("Prédit vs Réel (MVDR)")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim(lim); axes[1].set_ylim(lim)

    plt.tight_layout()
    plt.savefig("results/test7_metrics.png", dpi=150)
    print("\n   ✅ Figure sauvegardée : results/test7_metrics.png")
    print("   ✅ MODULE 7 OK\n")
