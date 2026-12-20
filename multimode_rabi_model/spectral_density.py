import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

def calculate_eigenvalue_density(E,folder):
    kde = gaussian_kde(E, bw_method='scott')
    rho = kde.evaluate(E)
    factor = kde.factor
    np.savez(os.path.join(folder,"kde.npz"), rho=rho, factor=factor)

    fig = plt.figure()
    plt.hist(E, alpha=0.5, density=True, bins=int(np.sqrt(len(E))))
    plt.plot(E, rho, "red")
    plt.xlabel(r"$E$")
    plt.ylabel(r"$\rho(E)$")
    plt.savefig(os.path.join(folder,"eigenvalue_density.jpg"), dpi=500)
    plt.close(fig)