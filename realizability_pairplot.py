import json
import os
from sys import platform

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import binom, nbinom

from hypersample import *

## make these args
N = 1000
n_var1 = 61
n_var2 = 61
realizations = 10

if platform == "linux" or platform == "linux2":
    num_processes = len(os.sched_getaffinity(0))
elif platform == "darwin" or platform == "win32":
    num_processes = os.cpu_count()


def get_realizability(i, j, k, v1, d1, v2, d2, N):
    k1 = dist(N, v1, d1)
    M = round(N * mean_dist(v1, d1) / mean_dist(v2, d2))
    k2 = dist(M, v2, d2)

    k1sum = k1.sum()
    k2sum = k2.sum()
    f = abs(k1sum - k2sum) / max(k1sum, k2sum)

    k1, k2 = fix_degrees(k1, k2)
    e = gale_ryser_edit_distance(k1, k2)
    print((i, j, k), flush=True)
    return i, j, k, e, f


def dist(n, x, kind):
    match kind:
        case "power-law":
            return power_law(n, 2, N, x)
        case "negative-binomial":
            support = np.arange(2, N + 1)
            probs = nbinom.pmf(support, 5, x)
            probs /= probs.sum()
            return np.random.choice(support, size=n, p=probs)
        case "binomial":
            support = np.arange(2, N + 1)
            probs = binom.pmf(support, N, x)
            probs /= probs.sum()
            return np.random.choice(support, size=n, p=probs)


def mean_dist(x, kind):
    match kind:
        case "power-law":
            return mean_power_law(2, N, x)
        case "negative-binomial":
            support = np.arange(2, N + 1)
            probs = nbinom.pmf(support, 5, x)
            probs /= probs.sum()
            return probs.dot(support)
        case "binomial":
            support = np.arange(2, N + 1)
            probs = binom.pmf(support, N, x)
            probs /= probs.sum()
            return probs.dot(support)


# this is the free parameter
dist_params = {
    "negative-binomial": [0.1, 0.9],
    "power-law": [-6, 0],
    "binomial": [0.1, 0.9],
}

edit_distance = {}
fixes = {}

for d1, p1 in dist_params.items():
    for d2, p2 in dist_params.items():
        var1 = np.linspace(p1[0], p1[1], n_var1)
        var2 = np.linspace(p2[0], p2[1], n_var2)

        arglist = []

        for i, v1 in enumerate(var1):
            for j, v2 in enumerate(var2):
                for k in range(realizations):
                    arglist.append((i, j, k, v1, d1, v2, d2, N))

        results = Parallel(n_jobs=num_processes)(
            delayed(get_realizability)(*arg) for arg in arglist
        )

        e_array = np.zeros([n_var1, n_var2, realizations])
        f_array = np.zeros([n_var1, n_var2, realizations])
        for i, j, k, e, f in results:
            e_array[i, j, k] = e
            f_array[i, j, k] = f
        edit_distance[f"({d1},{d2})"] = e_array.tolist()
        fixes[f"({d1},{d2})"] = f_array.tolist()

data = {}
data["n"] = N
data["n-var1"] = n_var1
data["n-var2"] = n_var2
data["parameters"] = dist_params
data["edit-distance"] = edit_distance
data["fixes"] = fixes
datastring = json.dumps(data, indent=2)

with open("data/realizability.json", "w") as file:
    file.write(datastring)
