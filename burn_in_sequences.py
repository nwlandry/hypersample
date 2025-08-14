import os
from os.path import join
from sys import argv, platform

import xgi
from filelock import FileLock
from joblib import Parallel, delayed

from hypersample import *

timeout = 99999
data_folder = "data/burn-in-sequences"
realizations = 1000
regenerate = False

dataset = argv[1]

if platform == "linux" or platform == "linux2":
    num_threads = len(os.sched_getaffinity(0))
elif platform == "darwin" or platform == "win32":
    num_threads = os.cpu_count()


def run_burn_in(dataset, filepath):
    LOCK_FILE = filepath + ".lock"
    H = xgi.load_xgi_data(dataset)
    b = burn_in(H)
    with FileLock(LOCK_FILE):
        with open(filepath, "a", encoding="utf-8") as f:
            f.write(f"{b}\n")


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


if run:
    filepath = f"{data_folder}/burn-in_sequences_{dataset}.txt"
    Parallel(n_jobs=num_threads, timeout=timeout)(
        delayed(run_burn_in)(dataset, filepath) for _ in range(remaining_realizations)
    )
    os.remove(filepath + ".lock")
