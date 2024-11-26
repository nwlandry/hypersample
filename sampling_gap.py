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
