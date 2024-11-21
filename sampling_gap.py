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
realizations = 100

sg = np.zeros((len(datasets), realizations))
for i, d in enumerate(datasets):
    H = xgi.load_xgi_data(d)
    for j in range(realizations):
        sg[i, j] = sampling_gap(H)
        print(i, j)

np.savetxt("data/sampling_gap.csv", sg, delimiter=",")
