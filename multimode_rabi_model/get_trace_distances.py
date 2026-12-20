import os
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import jv, erf
from scipy.optimize import curve_fit
from scipy.stats import gaussian_kde
from scipy.signal import periodogram
from scipy.ndimage import gaussian_filter
from quspin.basis import boson_basis_1d, spin_basis_1d, tensor_basis, coherent_state

data_type = np.complex64

omegax = 0.7
omegay = 0.4
omega1 = 2.0
g1 = 5.0
nc = 19
theta = 0
phi = 0

results_root = "."  # Base directory containing simulation output folders
folder = os.path.join(
    results_root,
    f"omegax_{omegax}_omegay_{omegay}",
    f"omega1_{omega1}",
    f"g1_{g1}",
    f"theta_{theta}_phi_{phi}",
    f"nc_{nc}",
)

E = np.load(os.path.join(folder, "E.npz"))["E"]
T = np.load(os.path.join(folder, "T.npz"))["T"]
N = len(E)

evolution_folder = os.path.join(folder, "evolution")
data = np.load(os.path.join(evolution_folder, "evolution.npz"))
t = data["t"]

spin_basis = spin_basis_1d(L=1, pauli=False)
boson_basis = boson_basis_1d(L=3, sps=nc + 1)
basis = tensor_basis(spin_basis, boson_basis)

states_n = np.linspace(3.5, 5, 16) #was 6
states_r0 = np.linspace(0.5, 1.0, 16)

# Precompute evolution factors
exp_iEt = np.exp(1j * np.outer(E, t)).astype(data_type)
half_N = N // 2
T0 = T[:half_N, :]
T1 = T[half_N:, :]

total=len(states_n)*len(states_r0)

idx=0
t0=time.time()
for n_bar_num in states_n:
    for r0 in states_r0:
        print(f"Calculating state {idx}/{total}, elapsed time: {(time.time()-t0)/60:.2f} min",end="\r")
        idx+=1
        n_grid = np.arange(nc + 1)
        n_bar=[n_bar_num,n_bar_num,n_bar_num]
        p0 = (n_bar[0] / (n_bar[0] + 1.0)) ** n_grid / (n_bar[0] + 1.0)
        p1 = (n_bar[1] / (n_bar[1] + 1.0)) ** n_grid / (n_bar[1] + 1.0)
        p2 = (n_bar[2] / (n_bar[2] + 1.0)) ** n_grid / (n_bar[2] + 1.0)
        d_boson = np.kron(np.kron(p0[::-1], p1[::-1]), p2[::-1])

        rho_spin = 0.5 * np.array([
            [1 + r0 * np.cos(theta), r0 * np.sin(theta) * np.exp(-1j * phi)],
            [r0 * np.sin(theta) * np.exp(1j * phi), 1 - r0 * np.cos(theta)]
        ], dtype=data_type)

        p_diag = np.concatenate([
            0.5 * (1 + r0) * d_boson,
            0.5 * (1 - r0) * d_boson
        ]).real

        r00, r01 = rho_spin[0, 0], rho_spin[0, 1]
        r10, r11 = rho_spin[1, 0], rho_spin[1, 1]
        d_col = d_boson[:, None]
        V0 = d_col * (r00 * T0 + r01 * T1)
        V1 = d_col * (r10 * T0 + r11 * T1)
        pE = np.sum(T0.conj() * V0, axis=0) + np.sum(T1.conj() * V1, axis=0)

        sigma_samples = 20
        pE_smooth = gaussian_filter(np.real(pE), sigma=sigma_samples)

        sum_pE = np.sum(pE)
        chi_val = (pE @ exp_iEt) / sum_pE
        chi_sq = np.abs(chi_val) ** 2

        sum_pE_smooth = np.sum(pE_smooth)
        chi_smooth_val = (pE_smooth @ exp_iEt) / sum_pE_smooth

        sum_p_diag = np.sum(p_diag)
        sigmazt = 2 * (p_diag @ data["A"]) / sum_p_diag
        sigmaxt = (p_diag @ data["sigmax"]) / sum_p_diag
        sigmayt = (p_diag @ data["sigmay"]) / sum_p_diag

        w = 50
        sigmax_de = np.mean(sigmaxt[-w:])
        sigmay_de = np.mean(sigmayt[-w:])
        sigmaz_de = np.mean(sigmazt[-w:])

        trace_distance = np.sqrt(
            (sigmaxt - sigmax_de) ** 2 +
            (sigmayt - sigmay_de) ** 2 +
            (sigmazt - sigmaz_de) ** 2
        )

        r2 = sigmaxt ** 2 + sigmayt ** 2 + sigmazt ** 2
        r2de = sigmax_de ** 2 + sigmay_de ** 2 + sigmaz_de ** 2
        fidelity = 0.5 * (
            1 + sigmaxt * sigmax_de + sigmayt * sigmay_de + sigmazt * sigmaz_de
            + np.sqrt(np.maximum(0.0, (1 - r2) * (1 - r2de)))
        )

        sigmax_th = (sigmaxt[0] - sigmax_de) * chi_sq + sigmax_de
        sigmay_th = (sigmayt[0] - sigmay_de) * chi_sq + sigmay_de
        sigmaz_th = (sigmazt[0] - sigmaz_de) * chi_sq + sigmaz_de
        r2th = sigmax_th ** 2 + sigmay_th ** 2 + sigmaz_th ** 2

        fidelity_th = 0.5 * (
            1 + sigmax_th * sigmax_de + sigmay_th * sigmay_de + sigmaz_th * sigmaz_de
            + np.sqrt(np.maximum(0.0, (1 - r2th) * (1 - r2de)))
        )

        dx = np.diff(sigmaxt)
        dy = np.diff(sigmayt)
        dz = np.diff(sigmazt)
        x = 0.5 * (sigmaxt[1:] + sigmaxt[:-1])
        y = 0.5 * (sigmayt[1:] + sigmayt[:-1])
        z = 0.5 * (sigmazt[1:] + sigmazt[:-1])
        denom = np.maximum(1e-12, 1 - x ** 2 - y ** 2 - z ** 2)
        ds2 = 0.25 * (dx ** 2 + dy ** 2 + dz ** 2 + (x * dx + y * dy + z * dz) ** 2 / denom)
        l = np.concatenate(([0.0], np.cumsum(np.sqrt(np.maximum(0.0, ds2)))))

        r0_vec = np.array([sigmaxt[0], sigmayt[0], sigmazt[0]])
        rde_vec = np.array([sigmax_de, sigmay_de, sigmaz_de])
        rfrak_vec = r0_vec - rde_vec
        rfrak_norm = np.linalg.norm(rfrak_vec)
        trace_distance_theory = rfrak_norm * chi_sq

        rde_cross_rfrak2 = (rfrak_vec @ rfrak_vec) * (rde_vec @ rde_vec) - (rde_vec @ rfrak_vec) ** 2
        factor = rfrak_norm / np.sqrt(np.maximum(1e-12, rfrak_norm ** 2 - rde_cross_rfrak2))

        zeta_t = np.clip(factor * (rfrak_norm * chi_sq + (rfrak_vec @ rde_vec) / rfrak_norm), -1.0, 1.0)
        zeta_0 = np.clip(factor * ((rfrak_vec @ rde_vec) / rfrak_norm), -1.0, 1.0)
        zeta_1 = np.clip(factor * (rfrak_norm + (rfrak_vec @ rde_vec) / rfrak_norm), -1.0, 1.0)

        R_th = 1 / (2 * factor) * (np.arcsin(zeta_t) - np.arcsin(zeta_0))
        l_th = 1 / (2 * factor) * (np.arcsin(zeta_1) - np.arcsin(zeta_t))
        R_th_simple = 0.5 * np.arcsin(np.clip(np.linalg.norm(r0_vec) * chi_sq, -1.0, 1.0))

        save_path = os.path.join(evolution_folder, f"n_bar{n_bar}_r0_{r0}")
        os.makedirs(save_path, exist_ok=True)
        np.savez(
            os.path.join(save_path, "distances_evolution.npz"),
            pE=pE,
            pE_smooth=pE_smooth,
            chi=chi_val,
            chi_smooth=chi_smooth_val,
            sigmax=sigmaxt,
            sigmay=sigmayt,
            sigmaz=sigmazt,
            sigmax_de=sigmax_de,
            sigmay_de=sigmay_de,
            sigmaz_de=sigmaz_de,
            A=sigmazt / 2.0,
            Ade=sigmaz_de / 2.0,
            trace_distance=trace_distance,
            trace_distance_theory=trace_distance_theory,
            fidelity=fidelity,
            fidelity_theory=fidelity_th,
            l=l,
            l_theory=l_th,
            R_theory=R_th,
            R_theory_simple=R_th_simple,
        )
