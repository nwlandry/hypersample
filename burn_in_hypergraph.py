import os
from sys import argv, platform

import numpy as np
import xgi
from joblib import Parallel, delayed

from hypersample import *

timeout = 99999
data_folder = "data/burn-in-hypergraph"

realizations = 1000

dataset = argv[1]

if platform == "linux" or platform == "linux2":
    num_threads = len(os.sched_getaffinity(0))
elif platform == "darwin" or platform == "win32":
    num_threads = os.cpu_count()

os.makedirs(data_folder, exist_ok=True)
if f"{data_folder}/burn-in_hypergraph_{dataset}.txt" not in os.listdir(data_folder):
    H = xgi.load_xgi_data(dataset)

    bi = Parallel(n_jobs=num_threads, timeout=timeout)(
        delayed(burn_in)(
            H.copy(),
        )
        for _ in range(realizations)
    )

    np.savetxt(f"{data_folder}/burn-in_hypergraph_{dataset}.txt", bi, fmt="%d")
