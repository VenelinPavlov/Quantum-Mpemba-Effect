import numpy as np
from scipy.sparse import csr_matrix


def thermal_2_modes(config_dict,model_dict):
    '''
    r0,theta,phi are the spherical coordinates of the initial Bloch vector of the spin
    '''
    for key, value in config_dict.items():
        globals()[key] = value
    for key, value in model_dict.items():
        globals()[key] = value

    n0 = np.arange(nc + 1)
    p0 = (n_bar[0] / (n_bar[0] + 1.0)) ** n0
    p0 /= (n_bar[0] + 1.0)#np.sum(p0)
    rho_b0 = np.diag(p0[::-1]) #quspin labels them in opposite order

    n1 = np.arange(nc + 1)
    p1 = (n_bar[1] / (n_bar[1] + 1.0)) ** n1
    p1 /= (n_bar[1] + 1.0)#np.sum(p1)
    rho_b1 = np.diag(p1[::-1])

    rho_boson = np.kron(rho_b0, rho_b1)

    rho_spin = np.array([[1+r0*np.cos(theta),r0*np.sin(theta)*np.exp(-1j*phi)],
                       [r0*np.sin(theta)*np.exp(1j*phi),1-r0*np.cos(theta)]], dtype=data_type)

    # 4. Full initial density matrix rho(0)
    rho_0_arr = np.kron(rho_spin, rho_boson)
    #rho_0=csr_matrix(rho_0_arr)

    return rho_0_arr

def thermal_3_modes(config_dict, model_dict):
    '''
    r0, theta, phi are the spherical coordinates of the initial Bloch vector of the spin.
    '''
    for key, value in config_dict.items():
        globals()[key] = value
    for key, value in model_dict.items():
        globals()[key] = value

    n0 = np.arange(nc + 1)
    p0 = (n_bar[0] / (n_bar[0] + 1.0)) ** n0
    p0 /= np.sum(p0)
    rho_b0 = np.diag(p0[::-1]) #quspin labels them in opposite order

    n1 = np.arange(nc + 1)
    p1 = (n_bar[1] / (n_bar[1] + 1.0)) ** n1
    p1 /= np.sum(p1)
    rho_b1 = np.diag(p1[::-1])

    n2 = np.arange(nc + 1)
    p2 = (n_bar[2] / (n_bar[2] + 1.0)) ** n2
    p2 /= np.sum(p2)
    rho_b2 = np.diag(p2[::-1])

    rho_boson = np.kron(rho_b0, rho_b1)
    rho_boson = np.kron(rho_boson, rho_b2)

    rho_spin = 0.5 * np.array([[1 + r0 * np.cos(theta), r0 * np.sin(theta) * np.exp(-1j * phi)],
                               [r0 * np.sin(theta) * np.exp(1j * phi), 1 - r0 * np.cos(theta)]], dtype=data_type)

    # 4. Full initial density matrix rho(0)
    rho_0_arr = np.kron(rho_spin, rho_boson)

    return rho_0_arr