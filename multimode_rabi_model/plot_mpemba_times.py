import os
import itertools
import numpy as np
import matplotlib
# If running headless, Agg is appropriate. To display on desktop, switch to TkAgg.
# matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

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

data = np.load(os.path.join(evolution_folder, "evolution.npz"))
t = np.real(data["t"])

states_n = np.linspace(3.5, 5, 6)
states_r0 = np.linspace(0.5, 1.0, 6)

curves = []
labels = []

for n_bar_num in states_n:
    for r0 in states_r0:
        n_bar = [n_bar_num, n_bar_num, n_bar_num]
        path = os.path.join(evolution_folder, f"n_bar{n_bar}_r0_{r0}", "distances_evolution.npz")
        if os.path.exists(path):
            d = np.real(np.load(path)["trace_distance"])
            curves.append(d)
            labels.append((n_bar_num, r0))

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

count = 0
for (i, j) in itertools.combinations(range(len(curves)), 2):
    (n_bar_1, r0_1) = labels[i]
    (n_bar_2, r0_2) = labels[j]
    c1, c2 = curves[i], curves[j]

    t_vals = find_intersections(t, c1, c2)

    # Skip pairs that never intersect
    if len(t_vals) == 0:
        continue

    count += 1
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(t, c1, label=rf"State 1: $\bar{{n}}={n_bar_1:.2f}, r_0={r0_1:.2f}$")
    ax.plot(t, c2, label=rf"State 2: $\bar{{n}}={n_bar_2:.2f}, r_0={r0_2:.2f}$")

    for k, t_int in enumerate(t_vals):
        lbl = f"Intersection: $t={t_int:.3f}$" if k == 0 else f"$t={t_int:.3f}$"
        ax.axvline(x=t_int, color="black", linestyle="--", alpha=0.7, label=lbl)

    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Trace Distance $D(t)$")
    ax.set_title(f"Trace Distance Comparison\nPair: ({n_bar_1:.2f}, {r0_1:.2f}) vs ({n_bar_2:.2f}, {r0_2:.2f})")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    # If you want interactive inspection on a machine with a working display backend:
    # plt.show()

    # Save to disk and immediately free figure resources to avoid memory leaks
    filename = f"pair_n1_{n_bar_1:.2f}_r1_{r0_1:.2f}__n2_{n_bar_2:.2f}_r2_{r0_2:.2f}.png"
    fig.savefig(os.path.join(plot_dir, filename), dpi=150)
    plt.close(fig)

print(f"Generated and saved {count} intersection plots into {plot_dir}")
