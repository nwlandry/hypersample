import os
from sys import argv, platform

import numpy as np
import xgi
from joblib import Parallel, delayed

from hypersample import *

data_folder = "data"

realizations = 1000

dataset = argv[1]

if platform == "linux" or platform == "linux2":
    num_threads = len(os.sched_getaffinity(0))
elif platform == "darwin" or platform == "win32":
    num_threads = os.cpu_count()

if f"{data_folder}/burn-in_sequences_{dataset}.txt" not in os.listdir(data_folder):
    H = xgi.load_xgi_data(dataset)
    k = H.nodes.degree.asnumpy()
    s = H.edges.size.asnumpy()
    H = bipartite_havel_hakimi(k, s)

    bi = np.zeros(realizations)

    bi = Parallel(n_jobs=num_threads)(
        delayed(burn_in)(
            H.copy(),
        )
        for _ in range(realizations)
    )

    np.savetxt(f"{data_folder}/burn-in_sequences_{dataset}.csv", bi, delimiter=",")
