import json

import numpy as np
from scipy.stats import nbinom

from hypersample import *

N = 100
n_var1 = 61
n_var2 = 61
realizations = 10

mean = 10

var1 = np.linspace(25, 100, n_var1)
var2 = np.linspace(25, 100, n_var2)



realizable = np.zeros([n_var1, n_var2, realizations])
fixes = np.zeros([n_var1, n_var2, realizations])

for i, v1 in enumerate(var1):
    for j, v2 in enumerate(var2):
        for k in range(realizations):

            n1 = mean**2 / (v1 - mean)
            n2 = mean**2 / (v2 - mean)
            p1 = mean / v1
            p2 = mean / v2
            k1 = nbinom.rvs(n1, p1, size=N)
            k2 = nbinom.rvs(n2, p2, size=N)
            k1sum = k1.sum()
            k2sum = k2.sum()
            fixes[i, j, k] = abs(k1sum - k2sum) / max(k1sum, k2sum)

            k1, k2 = fix_degrees(k1, k2)
            realizable[i, j, k] = gale_ryser(k1, k2)
        print(i, j)

data = {}
data["n"] = N
data["alpha"] = var1.tolist()
data["beta"] = var2.tolist()
data["realizable"] = realizable.tolist()
data["fixes"] = fixes.tolist()
datastring = json.dumps(data, indent=2)

with open("data/negative_binomial_realizability.json", "w") as file:
    file.write(datastring)
