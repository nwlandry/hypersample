import json
import os
from sys import argv, platform

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import binom, nbinom, poisson, rv_discrete

from hypersample import *

## make these args

fix_type = argv[1]

N = 10000
n_var1 = 61
n_var2 = 61
realizations = 100

# this is the free parameter
dist_params = {
    "negative-binomial": [-2, -0.004364805402450088],
    "power-law": [-6, 0],
    "binomial": [0.1, 0.9],
    "poisson": [1, 61],
}

if platform == "linux" or platform == "linux2":
    num_processes = len(os.sched_getaffinity(0))
elif platform == "darwin" or platform == "win32":
    num_processes = os.cpu_count()


def get_realizability(i, j, k, d1, v1, d2, v2, N, fix_type):
    d = sample(N, v1, d1)
    M = round(N * mean_dist(v1, d1) / mean_dist(v2, d2))
    s = sample(M, v2, d2)

    dsum = d.sum()
    ssum = s.sum()
    f = abs(dsum - ssum) / max(dsum, ssum)
    d, s = match_degree_sums(d, s, fix_type=fix_type)
    dd = compare_vector_to_distribution(d, dist(v1, d1), np.arange(2, N - 1))
    sd = compare_vector_to_distribution(s, dist(v1, d1), np.arange(2, N - 1))

    r = gale_ryser(d, s)
    print((i, j, k), flush=True)
    return i, j, k, r, f, dd, sd


def sample(n, x, kind):
    match kind:
        case "power-law":
            return power_law(n, 2, N, x)
        case "negative-binomial":
            x = 10**x
            support = np.arange(2, N + 1)
            probs = nbinom.pmf(support, 5, x)
            probs /= probs.sum()
            return np.random.choice(support, size=n, p=probs)
        case "binomial":
            support = np.arange(2, N + 1)
            probs = binom.pmf(support, N, x)
            probs /= probs.sum()
            return np.random.choice(support, size=n, p=probs)
        case "poisson":
            support = np.arange(2, N + 1)
            probs = poisson.pmf(support, x)
            probs /= probs.sum()
            return np.random.choice(support, size=n, p=probs)


def mean_dist(x, kind):
    match kind:
        case "power-law":
            return mean_power_law(2, N, x)
        case "negative-binomial":
            x = 10**x
            support = np.arange(2, N + 1)
            probs = nbinom.pmf(support, 5, x)
            probs /= probs.sum()
            return probs.dot(support)
        case "binomial":
            support = np.arange(2, N + 1)
            probs = binom.pmf(support, N, x)
            probs /= probs.sum()
            return probs.dot(support)
        case "poisson":
            support = np.arange(2, N + 1)
            probs = poisson.pmf(support, x)
            probs /= probs.sum()
            return probs.dot(support)


def dist(x, kind):
    match kind:
        case "power-law":
            support = np.arange(2, N + 1)
            probs = support.astype(float) ** x
            probs /= probs.sum()
            return rv_discrete(values=(support, probs))
        case "negative-binomial":
            x = 10**x
            support = np.arange(2, N + 1)
            probs = nbinom.pmf(support, 5, x)
            probs /= probs.sum()
            return rv_discrete(values=(support, probs))
        case "binomial":
            support = np.arange(2, N + 1)
            probs = binom.pmf(support, N, x)
            probs /= probs.sum()
            return rv_discrete(values=(support, probs))
        case "poisson":
            support = np.arange(2, N + 1)
            probs = poisson.pmf(support, x)
            probs /= probs.sum()
            return rv_discrete(values=(support, probs))


realizable = {}
fixes = {}
degree_distances = {}
size_distances = {}


for d1, p1 in dist_params.items():
    for d2, p2 in dist_params.items():
        var1 = np.linspace(p1[0], p1[1], n_var1)
        var2 = np.linspace(p2[0], p2[1], n_var2)

        arglist = []

        for i, v1 in enumerate(var1):
            for j, v2 in enumerate(var2):
                for k in range(realizations):
                    arglist.append((i, j, k, d1, v1, d2, v2, N, fix_type))

        results = Parallel(n_jobs=num_processes)(
            delayed(get_realizability)(*arg) for arg in arglist
        )

        r_array = np.zeros([n_var1, n_var2, realizations])
        f_array = np.zeros([n_var1, n_var2, realizations])
        dd_array = np.zeros([n_var1, n_var2, realizations])
        sd_array = np.zeros([n_var1, n_var2, realizations])
        for i, j, k, r, f, dd, sd in results:
            r_array[i, j, k] = r
            f_array[i, j, k] = f
            dd_array[i, j, k] = dd
            sd_array[i, j, k] = sd
        realizable[f"({d1},{d2})"] = r_array.tolist()
        fixes[f"({d1},{d2})"] = f_array.tolist()
        degree_distances[f"({d1},{d2})"] = dd_array.tolist()
        size_distances[f"({d1},{d2})"] = sd_array.tolist()

data = {}
data["n"] = N
data["n-var1"] = n_var1
data["n-var2"] = n_var2
data["parameters"] = dist_params
data["realizable"] = realizable
data["fixes"] = fixes
data["degree-distances"] = degree_distances
data["size-distances"] = size_distances
datastring = json.dumps(data, indent=2)

with open(f"data/realizability_with_{fix_type}_fixes.json", "w") as file:
    file.write(datastring)
