import os
from os.path import join
from sys import argv, platform

import xgi
from filelock import FileLock
from joblib import Parallel, delayed

from hypersample import *

timeout = 99999
hypergraphs_folder = "data/hypergraphs"
realizations = 1000
regenerate = False

dataset = argv[1]
simple = argv[2].lower() == "true"

if simple:
    data_folder = "data/burn-in-sequences-simple"
else:
    data_folder = "data/burn-in-sequences"

if platform == "linux" or platform == "linux2":
    num_threads = len(os.sched_getaffinity(0))
elif platform == "darwin" or platform == "win32":
    num_threads = os.cpu_count()


def run_burn_in(hypergraphs_folder, dataset, filepath, simple):
    LOCK_FILE = filepath + ".lock"
    H = xgi.read_hif(join(hypergraphs_folder, f"{dataset}.json"))
    if simple:
        H.merge_duplicate_edges()
    print("Loaded hypergraph!", flush=True)
    b = burn_in(H)
    print("Burn-in calculated!", flush=True)
    with FileLock(LOCK_FILE):
        with open(filepath, "a", encoding="utf-8") as f:
            f.write(f"{b}\n")
    print("Saved to file!", flush=True)


os.makedirs(data_folder, exist_ok=True)
if f"burn-in_sequences_{dataset}.txt" not in os.listdir(data_folder) or regenerate:
    remaining_realizations = realizations
    run = True
elif f"burn-in_sequences_{dataset}.txt" in os.listdir(data_folder):
    with open(join(data_folder, f"burn-in_sequences_{dataset}.txt")) as f:
        completed_realizations = len(f.readlines()) - 1

    if completed_realizations < realizations:
        remaining_realizations = realizations - completed_realizations
        run = True
    else:
        run = False

else:
    run = False

os.makedirs(hypergraphs_folder, exist_ok=True)
if run:
    if not f"{dataset}.json" in os.listdir(hypergraphs_folder):
        H = xgi.load_xgi_data(dataset)
        xgi.write_hif(H, join(hypergraphs_folder, f"{dataset}.json"))
    filepath = f"{data_folder}/burn-in_sequences_{dataset}.txt"
    Parallel(n_jobs=num_threads, timeout=timeout)(
        delayed(run_burn_in)(hypergraphs_folder, dataset, filepath, simple)
        for _ in range(remaining_realizations)
    )
    os.remove(filepath + ".lock")
