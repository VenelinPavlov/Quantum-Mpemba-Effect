import os, sys
# Respect SGE allocation ($NSLOTS) or existing OMP_NUM_THREADS if set
if "NSLOTS" in os.environ and "OMP_NUM_THREADS" not in os.environ:
    os.environ["OMP_NUM_THREADS"] = os.environ["NSLOTS"]

import json, itertools, threading, time, gc, ctypes, argparse
import numpy as np
from hamiltonians import one_spin_three_modes
from evolution import evolve_single_state
from porter_thomas import porter_thomas_all_eigenvectors
from spectral_density import calculate_eigenvalue_density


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


def loop_function(config, model_func=None):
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

    E = np.load(os.path.join(folder,"E.npz"))["E"]
    T = np.load(os.path.join(folder,"T.npz"))["T"]
    E0 = np.load(os.path.join(folder,"E0.npz"))["E0"]
    T0 = np.load(os.path.join(folder,"T0.npz"))["T0"]
    T0peter=np.load(os.path.join(folder,"T0peter.npz"))["T0"]

    model_dict = model_func(config)
    N = model_dict["N"]

    stop_signal = threading.Event()
    timer = threading.Thread(target=monitor_elapsed, args=(stop_signal,), daemon=True)
    timer.start()
    try:
        for alpha in [N//10,2*N//10,3*N//10,4*N//10,5*N//10, 6*N//10, 7*N//10, 8*N//10]:
        #for alpha in range(N):
            print(f"\nCalculating for alpha={alpha}...")
            evolve_single_state(config,model_dict,evolution_folder,T0peter[:,alpha],f"eigenstate_{alpha}_H0_peter")
    finally:
        stop_signal.set()
        timer.join()
        print("\nDone.")

    del E, T, model_dict
    t_end = time.time()
    print(f"Total time: {(t_end - t_start) / 60:.3f} min")


def release_memory():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


if __name__ == "__main__":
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
        loop_function(config, selected_model)
        release_memory()