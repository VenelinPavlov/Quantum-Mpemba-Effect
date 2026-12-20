import os, sys
# Respect SGE allocation ($NSLOTS) or existing OMP_NUM_THREADS if set
if "NSLOTS" in os.environ and "OMP_NUM_THREADS" not in os.environ:
    os.environ["OMP_NUM_THREADS"] = os.environ["NSLOTS"]

import json, itertools, threading, time, gc, ctypes, argparse
import numpy as np
from hamiltonians import one_spin_three_modes
from evolution import evolve_all_basis_states_3_modes, merge_evolution_chunks
from porter_thomas import porter_thomas_all_eigenvectors
from spectral_density import calculate_eigenvalue_density

def parse_args():
    parser = argparse.ArgumentParser(
        description="QuSpin simulation of one spin coupled to three vibrational modes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--diag-only", action="store_true",
        help="Stage 1: Only build Hamiltonian, diagonalize (save E.npz, T.npz), calculate spectral statistics, and exit."
    )
    group.add_argument(
        "--chunk", nargs=2, type=int, metavar=("CHUNK_ID", "TOTAL_CHUNKS"),
        help="Stage 2: Evolve only a subset of basis states for chunk CHUNK_ID (1-indexed) out of TOTAL_CHUNKS."
    )
    group.add_argument(
        "--merge", type=int, metavar="TOTAL_CHUNKS",
        help="Stage 3: Merge all chunk files (1..TOTAL_CHUNKS) into evolution.npz."
    )
    parser.add_argument(
        "--no-clean", action="store_true",
        help="Do not delete temporary chunk files after merging."
    )
    return parser.parse_args()


def get_chunk_range(N, chunk_id, total_chunks):
    """
    Evenly partition N states into total_chunks contiguous ranges.
    chunk_id is 1-indexed (1 <= chunk_id <= total_chunks).
    """
    base = N // total_chunks
    rem = N % total_chunks
    if chunk_id <= rem:
        start_idx = (chunk_id - 1) * (base + 1)
        end_idx = start_idx + (base + 1)
    else:
        start_idx = rem * (base + 1) + (chunk_id - 1 - rem) * base
        end_idx = start_idx + base
    return start_idx, end_idx


def monitor_elapsed(stop_event):
    start_time = time.perf_counter()
    is_tty = sys.stdout.isatty()
    last_print = 0
    while not stop_event.is_set():
        now = time.perf_counter()
        elapsed = now - start_time
        if is_tty:
            print(f"\rElapsed: {elapsed/60:.1f} min", end="", flush=True)
            time.sleep(1.0)
        else:
            # On HPC batch jobs, log periodically without flooding output with \r
            if now - last_print >= 30.0:
                print(f"Elapsed: {elapsed/60:.1f} min", flush=True)
                last_print = now
            time.sleep(1.0)


def loop_function(config, args, model_func=None):
    t_start = time.time()
    for key, value in config.items():
        print(key, value)

    omegax = config.get("omegax", 0.0)
    omegay = config.get("omegay", 0.0)
    omega1 = config["omega1"]
    theta = config.get("theta", 0.0)
    phi = config.get("phi", 0.0)
    nc = config["nc"]

    if "g1" not in config:
        raise ValueError("Invalid configuration: 'g1' must be defined in config!")

    g1 = config["g1"]
    folder = f"omegax_{omegax}_omegay_{omegay}/omega1_{omega1}/g1_{g1}/theta_{theta}_phi_{phi}/nc_{nc}"
    if model_func is None:
        model_func = one_spin_three_modes

    os.makedirs(folder, exist_ok=True)
    evolution_folder = os.path.join(folder, "evolution")
    os.makedirs(evolution_folder, exist_ok=True)

    # -------------------------------------------------------------
    # Stage 3: Merge chunks
    # -------------------------------------------------------------
    if args.merge is not None:
        total_chunks = args.merge
        final_file = os.path.join(evolution_folder, "evolution.npz")
        if os.path.exists(final_file):
            print(f"Evolution file already exists at {final_file}, skipping merge.")
        else:
            print(f"Merging {total_chunks} chunks in {evolution_folder}...")
            merge_evolution_chunks(evolution_folder, total_chunks, clean=not args.no_clean)
        return

    with open(os.path.join(folder, "job_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    # -------------------------------------------------------------
    # Stage 2: Chunked evolution
    # -------------------------------------------------------------
    if args.chunk is not None:
        chunk_id, total_chunks = args.chunk
        chunks_dir = os.path.join(evolution_folder, "chunks")
        chunk_file = os.path.join(chunks_dir, f"chunk_{chunk_id}.npz")
        final_file = os.path.join(evolution_folder, "evolution.npz")

        if os.path.exists(final_file):
            print(f"Final evolution file {final_file} already exists, skipping chunk {chunk_id}.")
            return
        if os.path.exists(chunk_file):
            print(f"Chunk file {chunk_file} already exists, skipping chunk {chunk_id}.")
            return

        e_path = os.path.join(folder, "E.npz")
        t_path = os.path.join(folder, "T.npz")
        if not os.path.exists(e_path) or not os.path.exists(t_path):
            raise FileNotFoundError(
                f"Missing {e_path} or {t_path}. Please run Stage 1 (--diag-only) before running chunked evolution."
            )

        print(f"Loading E and T for chunk {chunk_id}/{total_chunks}...")
        E = np.load(e_path)["E"]
        T = np.load(t_path)["T"]

        model_dict = model_func(config)
        N = model_dict["N"]

        start_idx, end_idx = get_chunk_range(N, chunk_id, total_chunks)
        print(f"Beginning chunk {chunk_id}/{total_chunks}: states {start_idx} to {end_idx - 1} "
              f"({end_idx - start_idx}/{N} states) for config {config}")

        stop_signal = threading.Event()
        timer = threading.Thread(target=monitor_elapsed, args=(stop_signal,), daemon=True)
        timer.start()
        try:
            evolve_all_basis_states_3_modes(
                config, model_dict, T, evolution_folder, E=E,
                start_idx=start_idx, end_idx=end_idx, chunk_id=chunk_id
            )
        finally:
            stop_signal.set()
            timer.join()
            print("\nDone.")

        del E, T, model_dict
        t_end = time.time()
        print(f"Total time for chunk {chunk_id}: {(t_end - t_start) / 60:.3f} min")
        return

    # -------------------------------------------------------------
    # Stage 1 or Default: Diagonalize
    # -------------------------------------------------------------

    config_0 = config.copy()
    config_0["g1"] = 0.0
    config_0peter = config.copy()
    config_0peter["g1"] = 0.0
    config_0peter["omegay"] = 0.0

    model_dict = model_func(config)
    model_dict_0 = model_func(config_0)
    model_dict_0peter = model_func(config_0peter, no_z_field=True)

    H = model_dict["H"]
    H0 = model_dict_0["H"]
    H0peter = model_dict_0peter["H"]
    N = model_dict["N"]
    data_type = model_dict["data_type"]

    print(f"Beginning calculations for config {config}\nHilbert space dimension is {N}")

    e_path = os.path.join(folder, "E.npz")
    t_path = os.path.join(folder, "T.npz")
    e0_path = os.path.join(folder, "E0.npz")
    t0_path = os.path.join(folder, "T0.npz")
    e0p_path = os.path.join(folder, "E0peter.npz")
    t0p_path = os.path.join(folder, "T0peter.npz")
    c_path = os.path.join(folder, "c_mu_alpha.npz")
    cp_path = os.path.join(folder, "c_mu_alpha_peter.npz")

    needs_diag_work = not all(
        os.path.exists(p)
        for p in (e_path, t_path, e0_path, t0_path, e0p_path, t0p_path, c_path, cp_path)
    )

    if not needs_diag_work:
        print("Found existing eigenvalues, reference eigenbases, and overlap matrices.")
        E = np.load(e_path)["E"]
        T = np.load(t_path)["T"]
    else:
        print("Diagonalising / computing reference overlaps...")
        stop_signal = threading.Event()
        timer = threading.Thread(target=monitor_elapsed, args=(stop_signal,), daemon=True)
        timer.start()
        try:
            if not (os.path.exists(e_path) and os.path.exists(t_path)):
                E, T = H.eigh()
                np.savez(e_path, E=E)
                np.savez(t_path, T=T)
            else:
                E = np.load(e_path)["E"]
                T = np.load(t_path)["T"]

            if not (os.path.exists(e0_path) and os.path.exists(t0_path)):
                E0, T0 = H0.eigh()
                np.savez(e0_path, E0=E0)
                np.savez(t0_path, T0=T0)
            else:
                E0 = np.load(e0_path)["E0"]
                T0 = np.load(t0_path)["T0"]

            if not (os.path.exists(e0p_path) and os.path.exists(t0p_path)):
                E0peter, T0peter = H0peter.eigh()
                np.savez(e0p_path, E0=E0peter)
                np.savez(t0p_path, T0=T0peter)
            else:
                E0peter = np.load(e0p_path)["E0"]
                T0peter = np.load(t0p_path)["T0"]

            if not os.path.exists(c_path):
                c_mat = T.T.conj() @ T0
                np.savez(c_path, c_mat=c_mat)

                g_folder = os.path.join(folder, "g_alpha")
                os.makedirs(g_folder, exist_ok=True)
                t_galpha = np.linspace(0, 0.5, 100)
                exp_iEt = np.exp(-1j * np.outer(E, t_galpha)).astype(data_type)
                for alpha in range(N):
                    print(f"Calculating g_alpha(t) for alpha={alpha}")
                    Lambda = np.abs(c_mat[:, alpha]) ** 2
                    galpha = Lambda @ exp_iEt
                    galpha *= np.exp(1j * E0[alpha] * t_galpha)
                    np.savez(os.path.join(g_folder, f"alpha_{alpha}.npz"), Lambda=Lambda, galpha=galpha)

            if not os.path.exists(cp_path):
                c_mat = T.T.conj() @ T0peter
                np.savez(cp_path, c_mat=c_mat)

                g_folder = os.path.join(folder, "g_alpha_H0peter")
                os.makedirs(g_folder, exist_ok=True)
                t_galpha = np.linspace(0, 0.5, 100)
                exp_iEt = np.exp(-1j * np.outer(E, t_galpha)).astype(data_type)
                for alpha in range(N):
                    print(f"Calculating g_alpha(t) for alpha={alpha}")
                    Lambda = np.abs(c_mat[:, alpha]) ** 2
                    galpha = Lambda @ exp_iEt
                    galpha *= np.exp(1j * E0peter[alpha] * t_galpha)
                    np.savez(os.path.join(g_folder, f"alpha_{alpha}.npz"), Lambda=Lambda, galpha=galpha)

        finally:
            stop_signal.set()
            timer.join()
            print("\nDone.")

    if not os.path.exists(os.path.join(folder, "porter_thomas_eigenvector_all.pdf")):
        print("Calculating eigenvector statistics...")
        stop_signal = threading.Event()
        timer = threading.Thread(target=monitor_elapsed, args=(stop_signal,), daemon=True)
        timer.start()
        try:
            porter_thomas_all_eigenvectors(T, N, folder)
            porter_thomas_all_eigenvectors(T, N, folder, N // 2)
            porter_thomas_all_eigenvectors(T, N, folder, N // 4)
            porter_thomas_all_eigenvectors(T, N, folder, (3 * N) // 4)
        finally:
            stop_signal.set()
            timer.join()
            print("\nDone.")

    if not os.path.exists(os.path.join(folder, "kde.npz")):
        print("Calculating eigenvalue density...")
        stop_signal = threading.Event()
        timer = threading.Thread(target=monitor_elapsed, args=(stop_signal,), daemon=True)
        timer.start()
        try:
            calculate_eigenvalue_density(E, folder)
        finally:
            stop_signal.set()
            timer.join()
            print("\nDone.")

    if args.diag_only:
        del E, T, H, model_dict
        t_end = time.time()
        print(f"Stage 1 (--diag-only) completed. Total time: {(t_end - t_start) / 60:.3f} min")
        return

    # -------------------------------------------------------------
    # Default Full Evolution (single execution, all states)
    # -------------------------------------------------------------
    if os.path.exists(os.path.join(evolution_folder, "evolution.npz")):
        print("Found evolution data, skipping.")
    else:
        print("Evolving observables...")
        stop_signal = threading.Event()
        timer = threading.Thread(target=monitor_elapsed, args=(stop_signal,), daemon=True)
        timer.start()
        try:
            evolve_all_basis_states_3_modes(config, model_dict, T, evolution_folder, E=E)
        finally:
            stop_signal.set()
            timer.join()
            print("\nDone.")

    del E, T, H, model_dict
    t_end = time.time()
    print(f"Total time: {(t_end - t_start) / 60:.3f} min")


def release_memory():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


if __name__ == "__main__":
    args = parse_args()

    # Automatic SGE task array detection if no explicit flags are passed
    if not args.diag_only and args.chunk is None and args.merge is None:
        if "SGE_TASK_ID" in os.environ:
            task_id = int(os.environ["SGE_TASK_ID"])
            total_tasks = int(os.environ.get("SGE_TASK_LAST", 1))
            args.chunk = [task_id, total_tasks]
            print(f"Detected SGE environment: running as chunk {task_id} of {total_tasks}")

    if args.chunk is not None:
        c_id, c_total = args.chunk
        if c_id < 1 or c_id > c_total:
            sys.exit(f"Error: chunk_id ({c_id}) must be between 1 and {c_total}.")

    if args.merge is not None and args.merge < 1:
        sys.exit(f"Error: merge total_chunks ({args.merge}) must be >= 1.")

    with open("job.json") as f:
        params = json.load(f)

    if "g1" not in params:
        raise ValueError(
            "Missing coupling parameter in job.json: 'g1' was not found!"
        )

    selected_model = one_spin_three_modes

    keys = list(params.keys())
    combinations = [
        dict(zip(keys, values))
        for values in itertools.product(*params.values())
    ]

    for config in combinations:
        loop_function(config, args, selected_model)
        release_memory()