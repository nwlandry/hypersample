import os
import time
from os.path import join
from sys import argv, platform

import xgi

from hypersample import *

if __name__ == "__main__":
    timeout = 99999
    hypergraphs_folder = "data/hypergraphs"
    regenerate = False

    dataset = argv[1]
    simple = argv[2].lower() == "true"

    if simple:
        data_folder = "data/sampling-gap-simple"
    else:
        data_folder = "data/sampling-gap"

    filepath = join(data_folder, f"sampling_gap_{dataset}.txt")
    incremental_filepath = join(data_folder, f"incremental_sampling_gap_{dataset}.txt")

    if platform == "linux" or platform == "linux2":
        num_threads = len(os.sched_getaffinity(0))
    elif platform == "darwin" or platform == "win32":
        num_threads = os.cpu_count()

    os.makedirs(data_folder, exist_ok=True)
    if f"sampling_gap_{dataset}.txt" not in os.listdir(data_folder) or regenerate:
        run = True
    else:
        run = False

    os.makedirs(hypergraphs_folder, exist_ok=True)
    if run:
        if f"incremental_sampling_gap_{dataset}.txt" in os.listdir(data_folder):
            with open(incremental_filepath, "r") as f:
                gap_estimate = int(f.readlines()[-1])
        else:
            gap_estimate = 0

        print(
            f"The starting estimate of the sampling gap is {gap_estimate}", flush=True
        )

        if not f"{dataset}.json" in os.listdir(hypergraphs_folder):
            H = xgi.load_xgi_data(dataset)
            xgi.write_hif(H, join(hypergraphs_folder, f"{dataset}.json"))

        H = xgi.read_hif(join(hypergraphs_folder, f"{dataset}.json"))

        if simple:
            H.merge_duplicate_edges()
        print("Loaded hypergraph!", flush=True)

        start = time.time()

        sg = sampling_gap(
            H,
            verbose=True,
            T=500,
            C=10,
            # num_threads=num_threads,
            gap_estimate=gap_estimate,
            incremental_filepath=incremental_filepath,
        )
        print(time.time() - start)
        print("Sampling gap calculated!", flush=True)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"{sg}\n")
        print("Saved to file!", flush=True)

        os.remove(incremental_filepath)
    else:
        print("Sampling gap already calculated!", flush=True)
