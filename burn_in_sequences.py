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

bi = np.zeros((len(datasets), realizations))
for i, d in enumerate(datasets):
    H = xgi.load_xgi_data(d)
    k = H.nodes.degree.asnumpy()
    s = H.edges.size.asnumpy()
    H = smart_stub_matching(k, s)  # this is deterministic
    for j in range(realizations):
        bi[i, j] = burn_in(H)
        print(i, j, flush=True)

np.savetxt("data/sampling_gap_sequences.csv", bi, delimiter=",")
