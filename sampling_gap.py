import os
from sys import argv, platform

import numpy as np
import xgi
from joblib import Parallel, delayed

from hypersample import *

timeout = 99999
data_folder = "data"

realizations = 100

dataset = argv[1]

if platform == "linux" or platform == "linux2":
    num_threads = len(os.sched_getaffinity(0))
elif platform == "darwin" or platform == "win32":
    num_threads = os.cpu_count()

if f"{data_folder}/sampling_gap_{dataset}.txt" not in os.listdir(data_folder):
    H = xgi.load_xgi_data(dataset)

    sg = Parallel(n_jobs=num_threads, timeout=timeout)(
        delayed(sampling_gap)(
            H.copy(),
        )
        for _ in range(realizations)
    )

    np.savetxt(f"{data_folder}/sampling_gap_{dataset}.txt", sg, delimiter=",")


import numpy as np
import xgi

from hypersample import *

datasets = [
    "congress-bills",
    "contact-high-school",
    "contact-primary-school",
    "diseasome",
    "email-enron",
]
realizations = 10
em = 10
delta = 0.05

sg = np.zeros((len(datasets), realizations))
for i, d in enumerate(datasets):
    H = xgi.load_xgi_data(d)
    burnin_steps = em * H.num_edges
    burn_in(H, burnin_steps=burnin_steps)
    for j in range(realizations):
        sg[i, j] = sampling_gap(H, delta=delta, burnin_steps=0)
        print(i, j, flush=True)

np.savetxt("data/sampling_gap.csv", sg, delimiter=",")
