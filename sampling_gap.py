import os
from os.path import join
from sys import argv, platform

import numpy as np
import xgi
from filelock import FileLock
from joblib import Parallel, delayed

from hypersample import *


def run_burn_in(hypergraphs_folder, dataset, filepath):
    LOCK_FILE = filepath + ".lock"
    H = xgi.read_hif(join(hypergraphs_folder, f"{dataset}.json"))
    sg = sampling_gap(H)
    with FileLock(LOCK_FILE):
        with open(filepath, "a", encoding="utf-8") as f:
            f.write(f"{sg}\n")


timeout = 99999
data_folder = "data/sampling-gap"
hypergraphs_folder = "data/hypergraphs"
realizations = 100
regenerate = False

dataset = argv[1]


filepath = join(data_folder, f"sampling_gap_{dataset}.txt")

if platform == "linux" or platform == "linux2":
    num_threads = len(os.sched_getaffinity(0))
elif platform == "darwin" or platform == "win32":
    num_threads = os.cpu_count()

os.makedirs(data_folder, exist_ok=True)
if f"sampling_gap_{dataset}.txt" not in os.listdir(data_folder) or regenerate:
    remaining_realizations = 1000
    run = True
elif f"sampling_gap_{dataset}.txt" in os.listdir(data_folder):
    with open(join(data_folder, f"sampling_gap_{dataset}.txt")) as f:
        completed_realizations = len(f.readlines()) - 1

    if completed_realizations < realizations:
        remaining_realizations = realizations - completed_realizations
        run = True
    else:
        run = False

else:
    run = False

if run:
    if not f"{dataset}.json" in os.listdir(hypergraphs_folder):
        H = xgi.load_xgi_data(dataset)
        xgi.write_hif(H, join(hypergraphs_folder, f"{dataset}.json"))

    Parallel(n_jobs=num_threads, timeout=timeout)(
        delayed(sampling_gap)(hypergraphs_folder, dataset, filepath)
        for _ in range(remaining_realizations)
    )
    os.remove(filepath + ".lock")
