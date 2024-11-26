import numpy as np
import xgi

from hypersample import *

datasets = [
    "contact-high-school",
    "contact-primary-school",
    "diseasome",
    "email-enron",
    "invs13",
    "invs15",
    "plant-pollinator-mpl-015",
    "plant-pollinator-mpl-016",
    "plant-pollinator-mpl-049",
    "plant-pollinator-mpl-062",
    "sfhh-conference",
]
realizations = 100

bi = np.zeros((len(datasets), realizations))
for i, d in enumerate(datasets):
    H = xgi.load_xgi_data(d)
    for j in range(realizations):
        bi[i, j] = burn_in(H.copy())
        print(i, j)

np.savetxt("data/sampling_gap_hypergraph.csv", bi, delimiter=",")
