import os
from sys import argv, platform

import numpy as np
import xgi
from joblib import Parallel, delayed

from hypersample import *

timeout = 99999
data_folder = "data/sampling-gap"

realizations = 100

dataset = argv[1]

if platform == "linux" or platform == "linux2":
    num_threads = len(os.sched_getaffinity(0))
elif platform == "darwin" or platform == "win32":
    num_threads = os.cpu_count()

os.makedirs(data_folder, exist_ok=True)
if f"{data_folder}/sampling_gap_{dataset}.txt" not in os.listdir(data_folder):
    H = xgi.load_xgi_data(dataset)

    sg = Parallel(n_jobs=num_threads, timeout=timeout)(
        delayed(sampling_gap)(
            H.copy(),
        )
        for _ in range(realizations)
    )

    np.savetxt(f"{data_folder}/sampling_gap_{dataset}.txt", sg, fmt="%d")
