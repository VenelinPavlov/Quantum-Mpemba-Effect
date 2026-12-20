import numpy as np
from quspin.basis import boson_basis_1d, spin_basis_1d, tensor_basis, coherent_state
from quspin.operators import hamiltonian,exp_op
from quspin.tools.measurements import obs_vs_time
import matplotlib.pyplot as plt
import os

def evolve_single_state(config_dict, model_dict, evolution_folder, psi_0,state_name):
    coupling = config_dict["g1"]
    theta_deg = config_dict.get("theta", 0.0)
    phi_deg = config_dict.get("phi", 0.0)
    theta = theta_deg * np.pi / 180.0
    phi = phi_deg * np.pi / 180.0

    basis = model_dict["basis"]
    data_type = model_dict["data_type"]
    N = model_dict["N"]
    H = model_dict["H"]

    Astatic = [["z|", [[1.0, 0]]]]
    A = hamiltonian(Astatic, [], basis=basis, dtype=data_type,
                    check_herm=False, check_pcon=False, check_symm=False)

    nstatic1 = [["|n", [[1, 0]]]]
    n_phonons1 = hamiltonian(nstatic1, [], basis=basis, dtype=data_type,
                             check_herm=False, check_pcon=False, check_symm=False)

    nstatic2 = [["|n", [[1, 1]]]]
    n_phonons2 = hamiltonian(nstatic2, [], basis=basis, dtype=data_type,
                             check_herm=False, check_pcon=False, check_symm=False)

    nstatic3 = [["|n", [[1, 2]]]]
    n_phonons3 = hamiltonian(nstatic3, [], basis=basis, dtype=data_type,
                             check_herm=False, check_pcon=False, check_symm=False)

    sigmaz_static = [["z|", [[2.0, 0]]]]
    sigmaz = hamiltonian(sigmaz_static, [], basis=basis, dtype=data_type,
                         check_herm=False, check_pcon=False, check_symm=False)

    sigmax_static = [["x|", [[2.0, 0]]]]
    sigmax = hamiltonian(sigmax_static, [], basis=basis, dtype=data_type,
                         check_herm=False, check_pcon=False, check_symm=False)

    sigmay_static = [["y|", [[2.0, 0]]]]
    sigmay = hamiltonian(sigmay_static, [], basis=basis, dtype=data_type,
                         check_herm=False, check_pcon=False, check_symm=False)

    tS = 1.0 / coupling
    t0 = 0.0
    tmax = 1.2 * tS
    Ntimes = 100
    t = np.linspace(t0, tmax, Ntimes)

    psi_t=H.evolve(psi_0, t0, t)

    res_pure = obs_vs_time(psi_t, t, dict(sigmaz=sigmaz,
                                    sigmax=sigmax,
                                    sigmay=sigmay,
                                    n_phonons1=n_phonons1,
                                    n_phonons2=n_phonons2,
                                    n_phonons3=n_phonons3))        

    np.savez(os.path.join(evolution_folder,f"{state_name}.npz"),t=t,tS=tS,
             psi_0=psi_0,
             sigmaz=res_pure["sigmaz"],sigmax=res_pure["sigmax"],sigmay=res_pure["sigmay"],
             n1=res_pure["n_phonons1"],n2=res_pure["n_phonons2"],n3t=res_pure["n_phonons3"])




def evolve_all_basis_states_3_modes(config_dict, model_dict, T, evolution_folder=None, E=None,
                                    start_idx=None, end_idx=None, chunk_id=None):
    coupling = config_dict["g1"]
    theta_deg = config_dict.get("theta", 0.0)
    phi_deg = config_dict.get("phi", 0.0)
    theta = theta_deg * np.pi / 180.0
    phi = phi_deg * np.pi / 180.0

    basis = model_dict["basis"]
    data_type = model_dict["data_type"]
    N = model_dict["N"]
    H = model_dict["H"]

    if start_idx is None:
        start_idx = 0
    if end_idx is None:
        end_idx = N
    start_idx = max(0, min(start_idx, N))
    end_idx = max(start_idx, min(end_idx, N))
    num_states = end_idx - start_idx

    if E is None:
        if "E" in model_dict:
            E = model_dict["E"]
        elif evolution_folder and os.path.exists(os.path.join(evolution_folder, "..", "E.npz")):
            E = np.load(os.path.join(evolution_folder, "..", "E.npz"))["E"]
        else:
            E, _ = H.eigh()
    E = np.asarray(E, dtype=np.float32)

    Astatic = [["z|", [[1.0, 0]]]]
    A = hamiltonian(Astatic, [], basis=basis, dtype=data_type,
                    check_herm=False, check_pcon=False, check_symm=False)

    nstatic1 = [["|n", [[1, 0]]]]
    n_phonons1 = hamiltonian(nstatic1, [], basis=basis, dtype=data_type,
                             check_herm=False, check_pcon=False, check_symm=False)

    nstatic2 = [["|n", [[1, 1]]]]
    n_phonons2 = hamiltonian(nstatic2, [], basis=basis, dtype=data_type,
                             check_herm=False, check_pcon=False, check_symm=False)

    nstatic3 = [["|n", [[1, 2]]]]
    n_phonons3 = hamiltonian(nstatic3, [], basis=basis, dtype=data_type,
                             check_herm=False, check_pcon=False, check_symm=False)

    sigmaz_static = [["z|", [[2.0, 0]]]]
    sigmaz = hamiltonian(sigmaz_static, [], basis=basis, dtype=data_type,
                         check_herm=False, check_pcon=False, check_symm=False)

    sigmax_static = [["x|", [[2.0, 0]]]]
    sigmax = hamiltonian(sigmax_static, [], basis=basis, dtype=data_type,
                         check_herm=False, check_pcon=False, check_symm=False)

    sigmay_static = [["y|", [[2.0, 0]]]]
    sigmay = hamiltonian(sigmay_static, [], basis=basis, dtype=data_type,
                         check_herm=False, check_pcon=False, check_symm=False)

    A1 = A
    B1 = A
    A2 = 0.5 * (sigmaz**2 + sigmaz)
    B2 = 0.5 * (sigmaz**2 - sigmaz)
    A1B1 = A1 * B1
    A2B2 = A2 * B2

    tS = 1.0 / coupling
    t0 = 0.0
    tmax = 1.2 * tS
    Ntimes = 100
    t = np.linspace(t0, tmax, Ntimes)

    t0c = 0.0
    tmaxc = 0.2 * tmax
    Nt = 8
    tc = np.linspace(t0c, tmaxc, Nt)

    tau0 = 0.0
    taumax = tmax
    Ntau = 100
    tau = np.linspace(tau0, taumax, Ntau)

    # 1. Vectorized calculation of diagonal expectations in eigenbasis:
    A_diag = A.expt_value(T, enforce_pure=True).astype(data_type)
    sigmax_diag = sigmax.expt_value(T, enforce_pure=True).astype(data_type)
    sigmay_diag = sigmay.expt_value(T, enforce_pure=True).astype(data_type)
    A1_diag = A_diag
    B1_diag = A_diag
    A2_diag = A2.expt_value(T, enforce_pure=True).astype(data_type)
    B2_diag = B2.expt_value(T, enforce_pure=True).astype(data_type)
    A1B1_diag = A1B1.expt_value(T, enforce_pure=True).astype(data_type)
    A2B2_diag = A2B2.expt_value(T, enforce_pure=True).astype(data_type)

    # 2. Vectorized initial state expectation values (spin-only observables):
    psi_plus = np.array([np.cos(theta / 2.0), np.sin(theta / 2.0) * np.exp(1j * phi)], dtype=data_type)
    psi_minus = np.array([np.sin(theta / 2.0), -np.cos(theta / 2.0) * np.exp(1j * phi)], dtype=data_type)
    Sz_spin = np.array([[0.5, 0.0], [0.0, -0.5]], dtype=data_type)
    P_up = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=data_type)
    P_down = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=data_type)

    A10_plus = np.vdot(psi_plus, Sz_spin @ psi_plus)
    A10_minus = np.vdot(psi_minus, Sz_spin @ psi_minus)
    A20_plus = np.vdot(psi_plus, P_up @ psi_plus)
    A20_minus = np.vdot(psi_minus, P_up @ psi_minus)
    B20_plus = np.vdot(psi_plus, P_down @ psi_plus)
    B20_minus = np.vdot(psi_minus, P_down @ psi_minus)

    A10 = np.empty(N, dtype=data_type)
    B10 = np.empty(N, dtype=data_type)
    A1B10 = np.full(N, 0.25, dtype=data_type)
    A20 = np.empty(N, dtype=data_type)
    B20 = np.empty(N, dtype=data_type)
    A2B20 = np.zeros(N, dtype=data_type)

    half_N = N // 2
    A10[:half_N] = A10_plus
    A10[half_N:] = A10_minus
    B10[:half_N] = A10_plus
    B10[half_N:] = A10_minus
    A20[:half_N] = A20_plus
    A20[half_N:] = A20_minus
    B20[:half_N] = B20_plus
    B20[half_N:] = B20_minus

    # 3. Precompute phase factors and operators in the eigenbasis:
    T = np.ascontiguousarray(T, dtype=data_type)
    exp_Et = np.ascontiguousarray(np.exp(-1j * np.outer(E, t)), dtype=data_type)
    exp_E_tau = np.ascontiguousarray(np.exp(-1j * np.outer(E, tau)), dtype=data_type)
    exp_E_tc = np.ascontiguousarray(np.exp(-1j * np.outer(E, tc)), dtype=data_type)
    exp_E_titau_list = [np.ascontiguousarray(np.exp(-1j * np.outer(E, ti + tau)), dtype=data_type) for ti in tc]

    # Precompute A1 in eigenbasis (MA1 = T^\dagger A1 T)
    A1_diag_vec = A1.diagonal().astype(data_type)
    MA1 = np.ascontiguousarray(T.T.conj() @ (A1_diag_vec[:, None] * T), dtype=data_type)
    MB1 = MA1

    # 4. Result arrays for this chunk/slice:
    At_arr = np.empty((num_states, Ntimes), dtype=np.complex128)
    sigmax_arr = np.empty((num_states, Ntimes), dtype=np.complex128)
    sigmay_arr = np.empty((num_states, Ntimes), dtype=np.complex128)
    n1t_arr = np.empty((num_states, Ntimes), dtype=np.complex128)
    n2t_arr = np.empty((num_states, Ntimes), dtype=np.complex128)
    n3t_arr = np.empty((num_states, Ntimes), dtype=np.complex128)
    C1_arr = np.empty((num_states, Nt, Ntau), dtype=data_type)
    C2_arr = np.empty((num_states, Nt, Ntau), dtype=data_type)

    cos_half = np.cos(theta / 2.0)
    sin_half = np.sin(theta / 2.0)
    exp_phi = np.exp(1j * phi)
    sin_half_exp = sin_half * exp_phi
    cos_half_exp = cos_half * exp_phi

    # Pre-extract conjugate rows of T for fast O(N) c0 computation:
    T_upper_conj = np.ascontiguousarray(T[:half_N, :].conj())
    T_lower_conj = np.ascontiguousarray(T[half_N:, :].conj())

    log_interval = max(1, num_states // 10)

    for idx in range(start_idx, end_idx):
        local_idx = idx - start_idx
        i_spin = idx // half_N
        i_boson = idx % half_N

        if local_idx % log_interval == 0 or local_idx == num_states - 1:
            tag = f"[Chunk {chunk_id}] " if chunk_id is not None else ""
            print(f"{tag}State {local_idx + 1}/{num_states} (global {idx + 1}/{N}) ({(local_idx + 1) * 100 / num_states:.1f}%)")

        # Direct O(N) calculation of c0 = T^\dagger \psi_0:
        if i_spin == 0:
            c0 = cos_half * T_upper_conj[i_boson] + sin_half_exp * T_lower_conj[i_boson]
        else:
            c0 = sin_half * T_upper_conj[i_boson] - cos_half_exp * T_lower_conj[i_boson]

        # 4a. Wavefunction evolution and observable expectation values:
        c_t = c0[:, None] * exp_Et
        psi_t = T @ c_t # (N, Ntimes)
        At_arr[local_idx] = np.sum(psi_t.conj() * A.dot(psi_t), axis=0)
        sigmax_arr[local_idx] = np.sum(psi_t.conj() * sigmax.dot(psi_t), axis=0)
        sigmay_arr[local_idx] = np.sum(psi_t.conj() * sigmay.dot(psi_t), axis=0)
        n1t_arr[local_idx] = np.sum(psi_t.conj() * n_phonons1.dot(psi_t), axis=0)
        n2t_arr[local_idx] = np.sum(psi_t.conj() * n_phonons2.dot(psi_t), axis=0)
        n3t_arr[local_idx] = np.sum(psi_t.conj() * n_phonons3.dot(psi_t), axis=0)

        # 4b. Two-point correlation functions C1 and C2:
        c_right_all = c0[:, None] * exp_E_tc # (N, Nt)
        d1_all = MB1 @ c_right_all           # (N, Nt)
        d2_all = 0.5 * c_right_all - d1_all  # (N, Nt) using exact identity MB2 = 0.5*I - MA1

        for i in range(Nt):
            c_left = exp_E_titau_list[i] * c0[:, None]
            c_r1 = exp_E_tau * d1_all[:, i:i+1]
            c_r2 = exp_E_tau * d2_all[:, i:i+1]
            c_both = np.hstack([c_r1, c_r2])

            MA1_both = MA1 @ c_both
            MA1_c1 = MA1_both[:, :Ntau]
            MA1_c2 = MA1_both[:, Ntau:]
            MA2_c2 = MA1_c2 + 0.5 * c_r2

            C1_arr[local_idx, i] = np.sum(c_left.conj() * MA1_c1, axis=0)
            C2_arr[local_idx, i] = np.sum(c_left.conj() * MA2_c2, axis=0)

    A10_out = A10[start_idx:end_idx]
    A20_out = A20[start_idx:end_idx]
    B10_out = B10[start_idx:end_idx]
    B20_out = B20[start_idx:end_idx]
    A1B10_out = A1B10[start_idx:end_idx]
    A2B20_out = A2B20[start_idx:end_idx]

    if evolution_folder is not None:
        if chunk_id is not None:
            chunks_dir = os.path.join(evolution_folder, "chunks")
            os.makedirs(chunks_dir, exist_ok=True)
            chunk_file = os.path.join(chunks_dir, f"chunk_{chunk_id}.npz")
            np.savez(chunk_file,
                     start_idx=start_idx, end_idx=end_idx, chunk_id=chunk_id, N=N,
                     t=t, tS=tS, tau=tau, tc=tc,
                     A=At_arr, sigmax=sigmax_arr, sigmay=sigmay_arr,
                     n1=n1t_arr, n2=n2t_arr, n3t=n3t_arr,
                     C1=C1_arr, C2=C2_arr,
                     A10=A10_out, A20=A20_out, B10=B10_out, B20=B20_out,
                     A1B10=A1B10_out, A2B20=A2B20_out,
                     A_diag=A_diag, sigmax_diag=sigmax_diag, sigmay_diag=sigmay_diag,
                     A1_diag=A1_diag, A2_diag=A2_diag, B1_diag=B1_diag, B2_diag=B2_diag,
                     A1B1_diag=A1B1_diag, A2B2_diag=A2B2_diag)
            print(f"Saved chunk {chunk_id} ({start_idx}:{end_idx}) to {chunk_file}")
        else:
            np.savez(os.path.join(evolution_folder, "evolution.npz"),
                     t=t, tS=tS, tau=tau, tc=tc,
                     A=At_arr, sigmax=sigmax_arr, sigmay=sigmay_arr,
                     n1=n1t_arr, n2=n2t_arr, n3t=n3t_arr,
                     C1=C1_arr, C2=C2_arr,
                     A10=A10_out, A20=A20_out, B10=B10_out, B20=B20_out,
                     A1B10=A1B10_out, A2B20=A2B20_out,
                     A_diag=A_diag, sigmax_diag=sigmax_diag, sigmay_diag=sigmay_diag,
                     A1_diag=A1_diag, A2_diag=A2_diag, B1_diag=B1_diag, B2_diag=B2_diag,
                     A1B1_diag=A1B1_diag, A2B2_diag=A2B2_diag)


def merge_evolution_chunks(evolution_folder, total_chunks, clean=True):
    chunks_dir = os.path.join(evolution_folder, "chunks")
    if not os.path.isdir(chunks_dir):
        raise FileNotFoundError(f"Chunks directory {chunks_dir} not found.")

    chunk_files = []
    for c_id in range(1, total_chunks + 1):
        c_path = os.path.join(chunks_dir, f"chunk_{c_id}.npz")
        if not os.path.exists(c_path):
            raise FileNotFoundError(f"Missing chunk file: {c_path}")
        chunk_files.append(c_path)

    loaded = [np.load(cf) for cf in chunk_files]
    # Verify continuous coverage
    loaded.sort(key=lambda d: int(d["start_idx"]))

    expected_start = 0
    for d in loaded:
        if int(d["start_idx"]) != expected_start:
            raise ValueError(f"Chunk gap or overlap: expected start {expected_start}, got {int(d['start_idx'])}")
        expected_start = int(d["end_idx"])

    first = loaded[0]
    merged_data = {
        "t": first["t"],
        "tS": first["tS"],
        "tau": first["tau"],
        "tc": first["tc"],
        "A": np.concatenate([d["A"] for d in loaded], axis=0),
        "sigmax": np.concatenate([d["sigmax"] for d in loaded], axis=0),
        "sigmay": np.concatenate([d["sigmay"] for d in loaded], axis=0),
        "n1": np.concatenate([d["n1"] for d in loaded], axis=0),
        "n2": np.concatenate([d["n2"] for d in loaded], axis=0),
        "n3t": np.concatenate([d["n3t"] for d in loaded], axis=0),
        "C1": np.concatenate([d["C1"] for d in loaded], axis=0),
        "C2": np.concatenate([d["C2"] for d in loaded], axis=0),
        "A10": np.concatenate([d["A10"] for d in loaded], axis=0),
        "A20": np.concatenate([d["A20"] for d in loaded], axis=0),
        "B10": np.concatenate([d["B10"] for d in loaded], axis=0),
        "B20": np.concatenate([d["B20"] for d in loaded], axis=0),
        "A1B10": np.concatenate([d["A1B10"] for d in loaded], axis=0),
        "A2B20": np.concatenate([d["A2B20"] for d in loaded], axis=0),
        "A_diag": first["A_diag"],
        "sigmax_diag": first["sigmax_diag"],
        "sigmay_diag": first["sigmay_diag"],
        "A1_diag": first["A1_diag"],
        "A2_diag": first["A2_diag"],
        "B1_diag": first["B1_diag"],
        "B2_diag": first["B2_diag"],
        "A1B1_diag": first["A1B1_diag"],
        "A2B2_diag": first["A2B2_diag"]
    }

    out_file = os.path.join(evolution_folder, "evolution.npz")
    np.savez(out_file, **merged_data)
    print(f"Successfully merged {total_chunks} chunks into {out_file}")

    if clean:
        for d in loaded:
            d.close()
        for cf in chunk_files:
            try:
                os.remove(cf)
            except OSError:
                pass
        try:
            os.rmdir(chunks_dir)
        except OSError:
            pass


def evolve_all_basis_states_2_modes(config_dict,model_dict,T,evolution_folder=None):
    for key, value in config_dict.items():
        globals()[key] = value
    for key, value in model_dict.items():
        globals()[key] = value

    Astatic=[["z|",[[1.0,0]]]]
    A=hamiltonian(Astatic,[],basis=basis,dtype=data_type,
                check_herm=True,check_pcon=False,check_symm=False)

    nstatic1=[["|n",[[1,0]]]]
    n_phonons1=hamiltonian(nstatic1,[],basis=basis,dtype=data_type,
                        check_herm=True,check_pcon=False,check_symm=False)

    nstatic2=[["|n",[[1,1]]]]
    n_phonons2=hamiltonian(nstatic2,[],basis=basis,dtype=data_type,
                        check_herm=True,check_pcon=False,check_symm=False)

    tS=1/g1

    t0=0
    tmax=1.2*tS
    Ntimes=100
    t=np.linspace(t0,tmax,Ntimes) #simulation times

    sigmaz_static=[["z|",[[2.0,0]]]]
    sigmaz=hamiltonian(sigmaz_static,[],basis=basis,dtype=data_type,check_herm=True,check_pcon=False,check_symm=False)

    A1=A
    B1=A

    A2=0.5*(sigmaz**2+sigmaz)
    B2=0.5*(sigmaz**2-sigmaz)

    t0c=0
    tmaxc=0.2*tmax
    Nt=8
    tc=np.linspace(t0c,tmaxc,Nt)

    tau0=0
    taumax=tmax
    Ntau=100
    tau=np.linspace(tau0,taumax,Ntau)#

    #saving psi_t as list consumes too much memory for cutoff>30
    #psi_t_list=[]
    At_list=[]
    n1t_list=[]
    n2t_list=[]
    C1_list=[]
    C2_list=[]

    A10=np.zeros(N,dtype=data_type)
    B10=np.zeros(N,dtype=data_type)
    A1B10=np.zeros(N,dtype=data_type)

    A20=np.zeros(N,dtype=data_type)
    B20=np.zeros(N,dtype=data_type)
    A2B20=np.zeros(N,dtype=data_type)


    for idx in range(N):
        print(f"\nCalculating psi(t) and observables for basis index {idx}...")
        # Basis state |idx>
        psi_0 = np.zeros(N, dtype=data_type)
        psi_0[idx] = 1.0

        A10[idx]=A1.expt_value(psi_0)
        B10[idx]=B1.expt_value(psi_0)
        A1B10[idx]=(A1*B1).expt_value(psi_0)

        A20[idx]=A2.expt_value(psi_0)
        B20[idx]=B2.expt_value(psi_0)
        A2B20[idx]=(A2*B2).expt_value(psi_0)
        
        # Evolve wavefunction: shape (N, len(times))
        psi_t = H.evolve(psi_0, t0, t)
        np.savez(os.path.join(evolution_folder,f"basis_{idx}.npz"),psi_t=psi_t)

        #psi_t_list.append(psi_t)
        
        # Compute expectation values for this specific trajectory
        res_pure = obs_vs_time(psi_t, t, dict(A=A,n_phonons1=n_phonons1,n_phonons2=n_phonons2))        
        At_list.append(res_pure["A"])
        n1t_list.append(res_pure["n_phonons1"])
        n2t_list.append(res_pure["n_phonons2"])


        ### 2-point correlation function

        print("\nComputing two-point correlation functions...")

        C1=np.zeros((Nt,Ntau),dtype=data_type)
        C2=np.zeros((Nt,Ntau),dtype=data_type)

        
        for i in range(Nt):
            ti=tc[i]
            Ut=exp_op(H,a=-1j*ti)
            Utau=exp_op(H,a=-1j,start=tau0,stop=taumax,num=Ntau)
            Ut_tau=exp_op(H,a=-1j,start=tau0+ti,stop=taumax+ti,num=Ntau)
            left=Ut_tau.dot(psi_0)
            right=Ut.dot(psi_0)
            right1=B1.dot(right)
            right2=B2.dot(right)
            #right3=B3.dot(right)
            #right4=B4.dot(right)
            right1=Utau.dot(right1)
            right2=Utau.dot(right2)
            #right3=Utau.dot(right3)
            #right4=Utau.dot(right4)
            Ci1=np.array([A1.matrix_ele(left[:,i],right1[:,i]) for i in range(Ntau)],dtype=data_type)
            Ci2=np.array([A2.matrix_ele(left[:,i],right2[:,i]) for i in range(Ntau)],dtype=data_type)
            #Ci3=np.array([A3.matrix_ele(left[:,i],right3[:,i]) for i in range(Ntau)])
            #Ci4=np.array([A4.matrix_ele(left[:,i],right4[:,i]) for i in range(Ntau)])
            #C3.append(Ci3)
            #C4.append(Ci4)
            C1[i]=Ci1
            C2[i]=Ci2

        C1_list.append(C1)
        C2_list.append(C2)

    A1_diag=np.array([A1.expt_value(T[:,i]) for i in range(N)])
    A2_diag=np.array([A2.expt_value(T[:,i]) for i in range(N)])
    B1_diag=np.array([B1.expt_value(T[:,i]) for i in range(N)])
    B2_diag=np.array([B2.expt_value(T[:,i]) for i in range(N)])
    A1B1_diag=np.array([(A1*B1).expt_value(T[:,i]) for i in range(N)])
    A2B2_diag=np.array([(A2*B2).expt_value(T[:,i]) for i in range(N)])

    np.savez(os.path.join(evolution_folder,"evolution.npz"),t=t,tS=tS,tau=tau,tc=tc,
             #psi_t=psi_t_list,
             A=At_list,n1=n1t_list,n2=n2t_list,C1=C1_list,C2=C2_list,
             A10=A10,A20=A20,B10=B10,B20=B20,A1B10=A1B10,A2B20=A2B20,
             A1_diag=A1_diag,A2_diag=A2_diag,B1_diag=B1_diag,B2_diag=B2_diag,A1B1_diag=A1B1_diag,A2B2_diag=A2B2_diag)


def observable_evolution_2_modes(config_dict,model_dict,rho_0,E,T,evolution_folder=None):
    for key, value in config_dict.items():
        globals()[key] = value
    for key, value in model_dict.items():
        globals()[key] = value

    Astatic=[["z|",[[1.0,0]]]]
    A=hamiltonian(Astatic,[],basis=basis,dtype=data_type,
                check_herm=True,check_pcon=False,check_symm=False)

    nstatic1=[["|n",[[1,0]]]]
    n_phonons1=hamiltonian(nstatic1,[],basis=basis,dtype=data_type,
                        check_herm=True,check_pcon=False,check_symm=False)

    nstatic2=[["|n",[[1,1]]]]
    n_phonons2=hamiltonian(nstatic2,[],basis=basis,dtype=data_type,
                        check_herm=True,check_pcon=False,check_symm=False)

    tS=1/g1

    t0=0
    tmax=tS
    Ntimes=100
    t=np.linspace(t0,tmax,Ntimes) #simulation times

    # Extract diagonal populations from the initial density matrix
    p_diag_threshold=1e-5
    p_diag = np.diag(rho_0).real
    active_indices = np.where(p_diag > p_diag.max()*p_diag_threshold)[0]
    print(f"Active indices: {len(active_indices)}")

    # Initialize output dictionary
    At = np.zeros(Ntimes,dtype=data_type)
    n1t = np.zeros(Ntimes,dtype=data_type)
    n2t = np.zeros(Ntimes,dtype=data_type)

    for idx in active_indices:
        weight = p_diag[idx]
        
        # Basis state |idx>
        psi_0 = np.zeros(N, dtype=data_type)
        psi_0[idx] = 1.0
        
        # Evolve wavefunction: shape (N, len(times))
        psi_t = H.evolve(psi_0, t0, t)
        
        # Compute expectation values for this specific trajectory
        res_pure = obs_vs_time(psi_t, t, dict(A=A,n_phonons1=n_phonons1,n_phonons2=n_phonons2))        
        At += weight * res_pure["A"]
        n1t += weight * res_pure["n_phonons1"]
        n2t += weight * res_pure["n_phonons2"]


    def phi(time,center=N//2,window=N//2):
        return 1 / (2*window) * np.sum(np.exp(1j * E[center-window:center+window, np.newaxis] * time), axis=0)

    def chi(time):
        return np.sum(pE[:,np.newaxis]*np.exp(1j * E[:, np.newaxis] * time), axis=0)/np.sum(pE)

    rho_0_E=T.T.conj()@rho_0@T
    pE=np.diag(rho_0_E)

    Amc=np.sum([A.expt_value(T[:,i])*pE[i] for i in range(N)])

    np.savez(os.path.join(evolution_folder,"At.npz"),rho_0=rho_0,rho_0_E=rho_0_E,tS=tS,t=t,At=At,n1t=n1t,n2t=n2t,
             phi=phi(t),chi=chi(t),Amc=Amc,p_diag_threshold=p_diag_threshold,Tr_rho_0=np.trace(rho_0))

    plt.figure()
    plt.plot(t/tS,(At[0]-Amc)*np.abs(phi(t))**2+Amc,"--",color="red",label=r"$\varphi(t)$",alpha=1)
    plt.plot(t/tS,(At[0]-Amc)*np.abs(chi(t))**2+Amc,"--",color="magenta",label=r"$\chi(t)$",alpha=1)

    plt.plot(t/tS,At,label="Numerical",color="blue",alpha=0.7)
    plt.xlabel(r"$g_1t$")
    plt.ylabel(r"$\langle S^z\rangle$")
    plt.legend()
    plt.savefig(os.path.join(evolution_folder,"Sz.jpg"),dpi=500)

    plt.figure()
    plt.plot(t/tS,n1t,color="blue",alpha=0.7,label="Mode 1")
    plt.plot(t/tS,n2t,color="red",alpha=0.7,label="Mode 2")
    plt.xlabel(r"$g_1t$")
    plt.ylabel(r"$\langle n \rangle$")
    plt.title(r"$\mathrm{Tr}\rho_0=$"+f"{np.trace(rho_0):.3f}")
    plt.legend()
    plt.savefig(os.path.join(evolution_folder,"n12t.jpg"),dpi=500)

    ### 2-point correlation function

    print("\nComputing two-point correlation functions...")

    sigmaz_static=[["z|",[[2.0,0]]]]
    sigmaz=hamiltonian(sigmaz_static,[],basis=basis,dtype=data_type,check_herm=True,check_pcon=False,check_symm=False)


    A1=A
    B1=A

    A2=0.5*(sigmaz**2+sigmaz)
    B2=0.5*(sigmaz**2-sigmaz)

    t0c=0
    tmaxc=0.3*tmax
    Nt=8
    tc=np.linspace(t0c,tmaxc,Nt)

    tau0=0
    taumax=0.5*tmax
    Ntau=50
    tau=np.linspace(tau0,taumax,Ntau)#

    C1=np.zeros((Nt,Ntau),dtype=data_type)
    C2=np.zeros((Nt,Ntau),dtype=data_type)

    for idx in active_indices:
        weight = p_diag[idx]
        
        # Basis state |idx>
        psi_init = np.zeros(N, dtype=data_type)
        psi_init[idx] = 1.0
        
        for i in range(Nt):
            ti=tc[i]
            Ut=exp_op(H,a=-1j*ti)
            Utau=exp_op(H,a=-1j,start=tau0,stop=taumax,num=Ntau)
            Ut_tau=exp_op(H,a=-1j,start=tau0+ti,stop=taumax+ti,num=Ntau)
            left=Ut_tau.dot(psi_init)
            right=Ut.dot(psi_init)
            right1=B1.dot(right)
            right2=B2.dot(right)
            #right3=B3.dot(right)
            #right4=B4.dot(right)
            right1=Utau.dot(right1)
            right2=Utau.dot(right2)
            #right3=Utau.dot(right3)
            #right4=Utau.dot(right4)
            Ci1=np.array([A1.matrix_ele(left[:,i],right1[:,i]) for i in range(Ntau)],dtype=data_type)
            Ci2=np.array([A2.matrix_ele(left[:,i],right2[:,i]) for i in range(Ntau)],dtype=data_type)
            #Ci3=np.array([A3.matrix_ele(left[:,i],right3[:,i]) for i in range(Ntau)])
            #Ci4=np.array([A4.matrix_ele(left[:,i],right4[:,i]) for i in range(Ntau)])
            #C3.append(Ci3)
            #C4.append(Ci4)
            C1[i]+=weight*Ci1
            C2[i]+=weight*Ci2

    A10B10=(A1*B1).expt_value(rho_0)
    B10=B1.expt_value(rho_0)
    A10=A1.expt_value(rho_0)

    A1mc=np.sum([A1.expt_value(T[:,i])*pE[i] for i in range(N)])
    B1mc=np.sum([B1.expt_value(T[:,i])*pE[i] for i in range(N)])
    A1B1mc=np.sum([(A1*B1).expt_value(T[:,i])*pE[i] for i in range(N)])

    A20B20=(A2*B2).expt_value(rho_0)
    B20=B2.expt_value(rho_0)
    A20=A2.expt_value(rho_0)

    A2mc=np.sum([A2.expt_value(T[:,i])*pE[i] for i in range(N)])
    B2mc=np.sum([B2.expt_value(T[:,i])*pE[i] for i in range(N)])
    A2B2mc=np.sum([(A2*B2).expt_value(T[:,i])*pE[i] for i in range(N)])

    A0B0=A10B10
    B0=B10
    A0=A10
    Amc=A1mc
    Bmc=B1mc
    ABmc=A1B1mc

    plt.figure()
    colors=["blue","orange","magenta","darkgreen","blue","orange","magenta","darkgreen"]
    [plt.plot(tau,np.real(C1[i]),label=f"$t={tc[i]:.3f}$",alpha=0.7,color=colors[i]) for i in range(Nt)]

    def phi(a,b,c):
        return chi(a) #very dumb fix, but I don't want to rename things

    center=67
    corr_window=67 #not needed, artifact of old definition of phi

    unlabeled=True
    for _t in tc:
        theory=Amc*Bmc*(1-np.abs(phi(_t,center,corr_window))**2-np.abs(phi(tau,center,corr_window))**2-np.abs(phi(_t+tau,center,corr_window))**2+2*phi(_t+tau,center,corr_window)*np.conj(phi(_t,center,corr_window))*np.conj(phi(tau,center,corr_window)))
        theory+=A0B0*phi(_t+tau,center,corr_window)*np.conj(phi(_t,center,corr_window))*np.conj(phi(tau,center,corr_window))
        theory+=Amc*B0*(np.abs(phi(_t,center,corr_window))**2-phi(_t+tau,center,corr_window)*np.conj(phi(_t,center,corr_window))*np.conj(phi(tau,center,corr_window)))
        theory+=ABmc*(np.abs(phi(tau,center,corr_window))**2-phi(_t+tau,center,corr_window)*np.conj(phi(_t,center,corr_window))*np.conj(phi(tau,center,corr_window)))
        theory+=A0*Bmc*(np.abs(phi(_t+tau,center,corr_window))**2-phi(_t+tau,center,corr_window)*np.conj(phi(_t,center,corr_window))*np.conj(phi(tau,center,corr_window)))
        if unlabeled:
            plt.plot(tau,np.real(theory),"r--",label=f"Typical thermalisation")
            unlabeled=False
        else:
            plt.plot(tau,np.real(theory),"r--")

    plt.legend()
    plt.xlabel(r"$\tau$")
    plt.ylabel(r"$\mathrm{Re}\langle S^z(t+\tau)S^z(t)\rangle$")
    plt.savefig(os.path.join(evolution_folder,"S_z_S_z.jpg"),dpi=500)

    A0B0=A20B20
    B0=B20
    A0=A20
    Amc=A2mc
    Bmc=B2mc
    ABmc=A2B2mc

    plt.figure()
    colors=["blue","orange","magenta","darkgreen","blue","orange","magenta","darkgreen"]
    [plt.plot(tau,np.real(C2[i]),label=f"$t={tc[i]:.3f}$",alpha=0.7,color=colors[i]) for i in range(Nt)]

    def phi(a,b,c):
        return chi(a) #very dumb fix, but I don't want to rename things

    center=67
    corr_window=67 #not needed, artifact of old definition of phi

    unlabeled=True
    for _t in tc:
        theory=Amc*Bmc*(1-np.abs(phi(_t,center,corr_window))**2-np.abs(phi(tau,center,corr_window))**2-np.abs(phi(_t+tau,center,corr_window))**2+2*phi(_t+tau,center,corr_window)*np.conj(phi(_t,center,corr_window))*np.conj(phi(tau,center,corr_window)))
        theory+=A0B0*phi(_t+tau,center,corr_window)*np.conj(phi(_t,center,corr_window))*np.conj(phi(tau,center,corr_window))
        theory+=Amc*B0*(np.abs(phi(_t,center,corr_window))**2-phi(_t+tau,center,corr_window)*np.conj(phi(_t,center,corr_window))*np.conj(phi(tau,center,corr_window)))
        theory+=ABmc*(np.abs(phi(tau,center,corr_window))**2-phi(_t+tau,center,corr_window)*np.conj(phi(_t,center,corr_window))*np.conj(phi(tau,center,corr_window)))
        theory+=A0*Bmc*(np.abs(phi(_t+tau,center,corr_window))**2-phi(_t+tau,center,corr_window)*np.conj(phi(_t,center,corr_window))*np.conj(phi(tau,center,corr_window)))
        if unlabeled:
            plt.plot(tau,np.real(theory),"r--",label=f"Typical thermalisation")
            unlabeled=False
        else:
            plt.plot(tau,np.real(theory),"r--")

    plt.legend()
    plt.xlabel(r"$\tau$")
    plt.ylabel(r"$\mathrm{Re}\langle P_\uparrow(t+\tau)P_\downarrow(t)\rangle$")
    plt.savefig(os.path.join(evolution_folder,"proj_up_proj_down.jpg"),dpi=500)

    np.savez(os.path.join(evolution_folder,"C1C2.npz"),tc=tc,tau=tau,C1=C1,C2=C2,A10=A10,A20=A20,
             B10=B10,B20=B20,A10B10=A10B10,A20B20=A20B20,A1mc=A1mc,A2mc=A2mc,B1mc=B1mc,B2mc=B2mc,
             A1B1mc=A1B1mc,A2B2mc=A2B2mc)
    del At,n1t,n2t,rho_0,rho_0_E,C1,C2

def observable_evolution_3_modes(config_dict,model_dict,rho_0,folder=None):
    for key, value in config_dict.items():
        globals()[key] = value
    for key, value in model_dict.items():
        globals()[key] = value

    Astatic=[["z|",[[1.0,0]]]]
    A=hamiltonian(Astatic,[],basis=basis,dtype=data_type,
                check_herm=True,check_pcon=False,check_symm=False)

    nstatic1=[["|n",[[1,0]]]]
    n_phonons1=hamiltonian(nstatic1,[],basis=basis,dtype=data_type,
                        check_herm=True,check_pcon=False,check_symm=False)

    nstatic2=[["|n",[[1,1]]]]
    n_phonons2=hamiltonian(nstatic2,[],basis=basis,dtype=data_type,
                        check_herm=True,check_pcon=False,check_symm=False)

    nstatic3=[["|n",[[1,2]]]]
    n_phonons3=hamiltonian(nstatic3,[],basis=basis,dtype=data_type,
                        check_herm=True,check_pcon=False,check_symm=False)

    tS=1/g1

    t0=0
    tmax=1.2*tS
    Ntimes=100
    t=np.linspace(t0,tmax,Ntimes) #simulation times

    # Extract diagonal populations from the initial density matrix
    p_diag = np.diag(rho_0).real
    active_indices = np.where(p_diag > p_diag.max()*0.01)[0]
    print(f"Active indices: {len(active_indices)}")

    # Initialize output dictionary
    At = np.zeros(Ntimes,dtype=data_type)
    n1t = np.zeros(Ntimes,dtype=data_type)
    n2t = np.zeros(Ntimes,dtype=data_type)
    n3t = np.zeros(Ntimes,dtype=data_type)

    for idx in active_indices:
        weight = p_diag[idx]
        
        # Basis state |idx>
        psi_0 = np.zeros(N, dtype=data_type)
        psi_0[idx] = 1.0
        
        # Evolve wavefunction: shape (N, len(times))
        psi_t = H.evolve(psi_0, t0, t)
        
        # Compute expectation values for this specific trajectory
        res_pure = obs_vs_time(psi_t, t, dict(A=A,n_phonons1=n_phonons1,n_phonons2=n_phonons2,n_phonons3=n_phonons3))        
        At += weight * res_pure["A"]
        n1t += weight * res_pure["n_phonons1"]
        n2t += weight * res_pure["n_phonons2"]
        n3t += weight * res_pure["n_phonons3"]

    np.savez(os.path.join(folder,"evolution.npz"),psi_0=psi_0,tS=tS,t=t,At=At,n1t=n1t,n2t=n2t,n3t=n3t)

    plt.figure()
    plt.plot(t/tS,At,label="Numerical",color="blue",alpha=0.7)
    plt.xlabel(r"$t/\tau_S$")
    plt.ylabel(r"$\langle \sigma^z\rangle$")
    plt.legend()
    plt.savefig(os.path.join(folder,"sigmaz.jpg"),dpi=500)

    plt.figure()
    plt.plot(t/tS,n1t,color="blue",alpha=0.7,label="Mode 1")
    plt.plot(t/tS,n2t,color="red",alpha=0.7,label="Mode 2")
    plt.plot(t/tS,n3t,color="green",alpha=0.7,label="Mode 3")
    plt.xlabel(r"$t/\tau_S$")
    plt.ylabel(r"$\langle n \rangle$")
    plt.savefig(os.path.join(folder,"n123t.jpg"),dpi=500)