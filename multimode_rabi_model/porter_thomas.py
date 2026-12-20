import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf
from scipy.stats import gaussian_kde,kstest

def pt_cdf(x):
    return erf(np.sqrt(x/2))

def exp_cdf(x):
    return 1-np.exp(-x)

def porter_thomas_all_eigenvectors(T,N,folder,eigenvector="all"):
    '''
    eigenvector="all" or int<N
    '''
    if eigenvector=="all":
        T_flat = T.ravel()
        eta = N * (T_flat.real**2 + T_flat.imag**2)
    else:
        col = T[:, eigenvector]
        eta = N * (col.real**2 + col.imag**2)

    eta_use = eta[eta < 10]
    num_bins = min(int(np.sqrt(len(eta_use))), 500)
    fig = plt.figure()
    plt.hist(eta_use, bins=num_bins, density=True, alpha=0.5, label="Histogram")
    plt.xlabel(r"$\eta$")
    plt.ylabel(r"$\rho(\eta)$")
    xmax = 5
    plt.xlim(0, xmax)
    plt.ylim(0, 3)
    x = np.linspace(0, xmax, 1000)
    plt.plot(x, np.exp(-x/2)/np.sqrt(2*np.pi*x), color="red", label="Orthogonal")
    plt.plot(x, np.exp(-x), color="purple", label="Unitary")
    plt.legend()
    plt.savefig(os.path.join(folder, f"porter_thomas_eigenvector_{eigenvector}.pdf"), bbox_inches="tight")
    plt.close(fig)
    '''if model=="GOE":
        res = kstest(eta, pt_cdf) #stats.chi2.cdf, args=(1, 0, 1))
    elif model=="GUE":
        res=kstest(eta, exp_cdf)
    r
    np.savez(
        os.path.join(folder,"eigenvector_kstest.npz"),
        statistic=res.statistic,
        pvalue=res.pvalue,
        statistic_location=res.statistic_location,
        statistic_sign=res.statistic_sign,
    )'''
