import json

import numpy as np

from hypersample import *

N = 1000
n_alpha = 61
n_beta = 61
realizations = 100

alpha = np.linspace(-6, 0, n_alpha)
beta = np.linspace(-6, 0, n_beta)

realizable = np.zeros([n_alpha, n_beta, realizations])
fixes = np.zeros([n_alpha, n_beta, realizations])

for i, a in enumerate(alpha):
    for j, b in enumerate(beta):
        for k in range(realizations):
            dmean = mean_power_law(2, N - 1, a)
            dsum = dmean * N
            smean = mean_power_law(2, N - 1, b)
            M = round(dsum / smean)
            # print(M * smean, N * dmean)
            k1 = power_law(N, 2, N - 1, a)
            k2 = power_law(M, 2, N - 1, b)
            k1sum = k1.sum()
            k2sum = k2.sum()
            fixes[i, j, k] = abs(k1sum - k2sum) / max(k1sum, k2sum)

            k1, k2 = fix_degrees(k1, k2)
            realizable[i, j, k] = gale_ryser(k1, k2)
        print(i, j)

data = {}
data["n"] = N
data["alpha"] = alpha.tolist()
data["beta"] = beta.tolist()
data["realizable"] = realizable.tolist()
data["fixes"] = fixes.tolist()
datastring = json.dumps(data, indent=2)

with open("data/power_law_realizability.json", "w") as file:
    file.write(datastring)
