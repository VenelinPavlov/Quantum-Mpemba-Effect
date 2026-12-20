import os
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

def exponent(x,k,A):
    return A*np.exp(-k*x)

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
evolution_folder = os.path.join(folder, "evolution")
plot_dir = os.path.join(evolution_folder, "intersection_plots")
os.makedirs(plot_dir, exist_ok=True)

E = np.real(np.load(os.path.join(folder, "E.npz"))["E"])
data = np.load(os.path.join(evolution_folder, "evolution.npz"))
t = np.real(data["t"])

states_n = np.linspace(3.5, 5, 16)
states_r0 = np.linspace(0.5, 1.0, 16)

state_records = []

for n_bar_num in states_n:
    for r0 in states_r0:
        n_bar = [n_bar_num, n_bar_num, n_bar_num]
        path = os.path.join(evolution_folder, f"n_bar{n_bar}_r0_{r0}", "distances_evolution.npz")
        if os.path.exists(path):
            npz = np.load(path)
            d = np.real(npz["trace_distance"])
            pE = np.real(npz["pE"])

            sum_pE = np.sum(pE)
            mean_E = np.sum(pE * E) / sum_pE
            var_E = np.sum(pE * (E ** 2)) / sum_pE - mean_E ** 2
            delta_E = float(np.sqrt(np.maximum(0.0, var_E)))
            d0 = float(d[0])

            popt,pcov=curve_fit(exponent,E,pE,p0=[1/delta_E,1/delta_E])
            k=popt[0]
            DeltaE_exp=1/k

            state_records.append({
                "n_bar": n_bar_num,
                "r0": r0,
                "curve": d,
                "D0": d0,
                "DeltaE": delta_E,
                "var_E": var_E,
                "k": k,
                "DeltaE_exp": DeltaE_exp
            })

def find_intersections(t_arr, y1, y2):
    diff = y1 - y2
    sign_prod = diff[:-1] * diff[1:]
    cross_idx = np.where(sign_prod < 0)[0]
    exact_idx = np.where(diff == 0)[0]

    t_cross = []
    for k in cross_idx:
        t_interp = t_arr[k] - diff[k] * (t_arr[k + 1] - t_arr[k]) / (diff[k + 1] - diff[k])
        t_cross.append(float(np.real(t_interp)))

    for k in exact_idx:
        t_cross.append(float(np.real(t_arr[k])))

    return np.unique(np.sort(t_cross))

records = []
max_intersections = 0
plots_saved = 0

for s1, s2 in itertools.combinations(state_records, 2):
    c1, c2 = s1["curve"], s2["curve"]
    t_vals = find_intersections(t, c1, c2)

    if len(t_vals) > max_intersections:
        max_intersections = len(t_vals)

    denom = s1["var_E"] - s2["var_E"]
    if denom != 0.0 and s1["D0"] > 0 and s2["D0"] > 0:
        tau = np.sqrt(float((1.0 / denom) * np.log(s1["D0"] / s2["D0"])))
    else:
        tau = np.nan

    row = {
        "n_bar_1": s1["n_bar"],
        "r0_1": s1["r0"],
        "D0_1": s1["D0"],
        "DeltaE_1": s1["DeltaE"],
        "k_1": s1["k"],
        "DeltaE_exp_1": s1["DeltaE_exp"],
        "n_bar_2": s2["n_bar"],
        "r0_2": s2["r0"],
        "D0_2": s2["D0"],
        "DeltaE_2": s2["DeltaE"],
        "k_2": s2["k"],
        "DeltaE_exp_2": s2["DeltaE_exp"],
        "tau": tau,
    }

    for idx, t_val in enumerate(t_vals, start=1):
        row[f"t_crossing_{idx}"] = t_val

    records.append(row)
    '''
    if len(t_vals) > 0:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(t, c1, label=rf"State 1: $\bar{{n}}={s1['n_bar']:.2f}, r_0={s1['r0']:.2f}$")
        ax.plot(t, c2, label=rf"State 2: $\bar{{n}}={s2['n_bar']:.2f}, r_0={s2['r0']:.2f}$")

        for k, t_int in enumerate(t_vals):
            lbl = f"Intersection: $t={t_int:.3f}$" if k == 0 else f"$t={t_int:.3f}$"
            ax.axvline(x=t_int, color="black", linestyle="--", alpha=0.7, label=lbl)

        ax.set_xlabel("Time $t$")
        ax.set_ylabel("Trace Distance $D(t)$")
        ax.set_title(
            f"Trace Distance Comparison\n"
            f"({s1['n_bar']:.2f}, {s1['r0']:.2f}) vs ({s2['n_bar']:.2f}, {s2['r0']:.2f}) | "
            rf"$\tau={tau:.3f}$"
        )
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()

        filename = f"pair_n1_{s1['n_bar']:.2f}_r1_{s1['r0']:.2f}__n2_{s2['n_bar']:.2f}_r2_{s2['r0']:.2f}.png"
        fig.savefig(os.path.join(plot_dir, filename), dpi=150)
        plt.close(fig)
        plots_saved += 1'''

fixed_cols = [
    "n_bar_1", "r0_1", "D0_1", "DeltaE_1", "k_1", "DeltaE_exp_1",
    "n_bar_2", "r0_2", "D0_2", "DeltaE_2", "k_2", "DeltaE_exp_2",
    "tau"
]
crossing_cols = [f"t_crossing_{k}" for k in range(1, max_intersections + 1)]

df = pd.DataFrame(records)
df = df.reindex(columns=fixed_cols + crossing_cols)

csv_path = os.path.join(evolution_folder, "trace_distance_intersections_wide.csv")
df.to_csv(csv_path, index=False)
print(f"Saved {len(df)} pair records to {csv_path}")
print(f"Saved {plots_saved} intersection plots to {plot_dir}")

intersecting_df = df.dropna(subset=["t_crossing_1", "tau"]).copy()
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(intersecting_df["tau"], intersecting_df["t_crossing_1"], color="royalblue", edgecolor="black", alpha=0.75, s=40)
ax.set_xlabel(r"$\tau = \frac{1}{\Delta E_1^2 - \Delta E_2^2} \ln(D_{0,1} / D_{0,2})$")
ax.set_ylabel(r"First Crossing Time $t_1^*$")
ax.set_title("First Crossing Time vs. Theoretical Timescale $\\tau$")
ax.grid(True, alpha=0.3)
fig.tight_layout()

comparison_plot_path = os.path.join(evolution_folder, "tau_vs_first_crossing.png")
fig.savefig(comparison_plot_path, dpi=150)
plt.show()
