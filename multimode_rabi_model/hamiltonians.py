import numpy as np
from quspin.basis import boson_basis_1d, spin_basis_1d, tensor_basis
from quspin.operators import hamiltonian

def one_spin_three_modes(config,no_z_field=False):
    '''Ion trap spin-phonon Hamiltonian in the Lamb-Dicke regime'''
    omega1 = config["omega1"]
    omegax = config["omegax"]
    omegay = config["omegay"]
    nc = config["nc"]
    g1 = config["g1"]

    muk = np.array([1.00, 3, 29/5])
    b1k = np.array([1/np.sqrt(3), -1/np.sqrt(2), 1/np.sqrt(6)])

    omega2 = omega1 * np.sqrt(muk[1])
    omega3 = omega1 * np.sqrt(muk[2])

    omegaz = 1 # spin flip/atomic transition energy
    if no_z_field:
        omegaz=0

    g1_scaled = g1 * np.sqrt(omega1 * omegaz) # spin-boson interaction parameter
    g2 = g1_scaled * np.sqrt(3) * b1k[1] / np.sqrt(muk[1])
    g3 = g1_scaled * np.sqrt(3) * b1k[2] / np.sqrt(muk[2])

    ### basis
    spin_basis = spin_basis_1d(L=1, pauli=False)
    boson_basis = boson_basis_1d(L=3, sps=nc + 1)
    basis = tensor_basis(spin_basis, boson_basis)

    data_type = np.complex64
    N = basis.Ns # Hilbert space dimension

    # Static operators combined in single construction
    z_energy = [[omegaz, 0]]
    x_energy = [[omegax, 0]]
    y_energy = [[omegay, 0]]
    boson_energy = [[omega1, 0], [omega2, 1], [omega3, 2]]
    Dicke_coup = [[g1_scaled, 0, 0], [g2, 0, 1], [g3, 0, 2]]

    static = [
        ["z|", z_energy],
        ["x|", x_energy],
        ["y|", y_energy],
        ["|n", boson_energy],
        ["+|+", Dicke_coup],
        ["+|-", Dicke_coup],
        ["-|+", Dicke_coup],
        ["-|-", Dicke_coup]
    ]

    H = hamiltonian(static, [], basis=basis, dtype=data_type, check_herm=False, check_pcon=False, check_symm=False)

    res_dict = {
        "data_type": data_type,
        "spin_basis": spin_basis,
        "boson_basis": boson_basis,
        "basis": basis,
        "N": N,
        "H": H
    }

    return res_dict


def one_spin_two_modes(config):
    '''Ion trap spin-phonon Hamiltonian in the Lamb-Dicke regime with 2 modes'''
    omega1 = config["omega1"]
    omegax = config.get("omegax", 0.0)
    omegay = config.get("omegay", 0.0)
    nc = config["nc"]
    g1 = config["g1"]

    muk = np.array([1.00, 3.0])
    b1k = np.array([1/np.sqrt(2), -1/np.sqrt(2)])

    omega2 = omega1 * np.sqrt(muk[1])
    omegaz = config.get("omegaz", 1.0)

    g1_scaled = g1 * np.sqrt(omega1 * omegaz)
    g2 = g1_scaled * np.sqrt(2) * b1k[1] / np.sqrt(muk[1])

    spin_basis = spin_basis_1d(L=1, pauli=False)
    boson_basis = boson_basis_1d(L=2, sps=nc + 1)
    basis = tensor_basis(spin_basis, boson_basis)

    data_type = config.get("data_type", np.complex64)
    N = basis.Ns

    z_energy = [[omegaz, 0]]
    x_energy = [[omegax, 0]]
    y_energy = [[omegay, 0]]
    boson_energy = [[omega1, 0], [omega2, 1]]
    Dicke_coup = [[g1_scaled, 0, 0], [g2, 0, 1]]

    static = [
        ["z|", z_energy],
        ["x|", x_energy],
        ["y|", y_energy],
        ["|n", boson_energy],
        ["+|+", Dicke_coup],
        ["+|-", Dicke_coup],
        ["-|+", Dicke_coup],
        ["-|-", Dicke_coup]
    ]

    H = hamiltonian(static, [], basis=basis, dtype=data_type, check_herm=False, check_pcon=False, check_symm=False)

    res_dict = {
        "data_type": data_type,
        "spin_basis": spin_basis,
        "boson_basis": boson_basis,
        "basis": basis,
        "N": N,
        "H": H
    }

    return res_dict


