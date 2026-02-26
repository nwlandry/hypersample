import multiprocessing as mp
import os
import time
from os.path import join
from sys import argv, platform

import numpy as np
import xgi

from hypersample import *

timeout = 99999
hypergraphs_folder = "data/hypergraphs"
realizations = 100
regenerate = True

dataset = argv[1]
simple = argv[2].lower() == "true"

if simple:
    data_folder = "data/burn-in-sequences-simple"
    sampling_gap_folder = "data/sampling-gap-simple"
else:
    data_folder = "data/burn-in-sequences"
    sampling_gap_folder = "data/sampling-gap"

if platform in ["linux", "linux2"]:
    num_threads = len(os.sched_getaffinity(0))
else:
    num_threads = os.cpu_count()

filename = f"sampling_gap_{dataset}.txt"


# ---------------------------------------------------
# Worker function
# ---------------------------------------------------
def run_burn_in(_):
    H = xgi.read_hif(join(hypergraphs_folder, f"{dataset}.json"))

    if simple:
        H.merge_duplicate_edges()

    # Degree + size sequences
    d = H.nodes.degree.asnumpy()
    s = H.edges.size.asnumpy()

    H = bipartite_havel_hakimi(d, s)

    print("Loaded hypergraph!", flush=True)

    b = burn_in(H, gap=gap)
    _, a = sample(H, nsamples=1, burnin_steps=b, gap=gap, track_assortativity=True)
    a_heuristic = a[-1]

    num_edges = H.num_edges
    _, a = sample(H, burnin_steps=1000 * num_edges, track_assortativity=True)
    a_true = a[-1]

    print("Burn-in calculated!", flush=True)

    return f"{b},{a_heuristic},{a_true}\n"


# ---------------------------------------------------
# Dedicated writer process
# ---------------------------------------------------
def writer(queue, filepath):
    with open(filepath, "a", buffering=1, encoding="utf-8") as f:
        while True:
            try:
                item = queue.get(timeout=10)
            except Exception:
                continue

            if item is None:
                queue.task_done()
                break

            f.write(item)
            f.flush()
            queue.task_done()


# ---------------------------------------------------
# Main logic
# ---------------------------------------------------
def main():
    global gap

    if filename not in os.listdir(sampling_gap_folder):
        print("No sampling gap to use in the burn-in calculation!")
        return

    gap = np.loadtxt(join(sampling_gap_folder, filename))

    os.makedirs(data_folder, exist_ok=True)
    filepath = f"{data_folder}/burn-in_sequences_{dataset}.txt"

    # Determine remaining realizations
    if regenerate:
        with open(filepath, "a") as f:
            f.truncate(0)
        remaining_realizations = realizations

    elif not os.path.exists(filepath):
        remaining_realizations = realizations

    else:
        with open(filepath) as f:
            completed = len(f.readlines())
        remaining_realizations = max(0, realizations - completed)

    if remaining_realizations == 0:
        print("All realizations already completed.")
        return

    # Ensure hypergraph exists
    os.makedirs(hypergraphs_folder, exist_ok=True)
    if f"{dataset}.json" not in os.listdir(hypergraphs_folder):
        H = xgi.load_xgi_data(dataset)
        xgi.write_hif(H, join(hypergraphs_folder, f"{dataset}.json"))

    print(f"Running {remaining_realizations} realizations...", flush=True)

    # ---------------------------------------------------
    # Queue + Writer
    # ---------------------------------------------------
    queue = mp.JoinableQueue(maxsize=(num_threads - 1) * 2)

    writer_process = mp.Process(
        target=writer,
        args=(queue, filepath),
    )
    writer_process.start()

    # ---------------------------------------------------
    # Worker Pool
    # ---------------------------------------------------
    with mp.Pool(processes=num_threads - 1) as pool:
        for result in pool.imap_unordered(
            run_burn_in,
            range(remaining_realizations),
            chunksize=1,
        ):
            while True:
                try:
                    queue.put(result, timeout=5)
                    break
                except mp.queues.Full:
                    time.sleep(0.5)

    # ---------------------------------------------------
    # Shutdown writer
    # ---------------------------------------------------
    queue.put(None)
    queue.join()
    writer_process.join()

    print("✅ All burn-in sequence results written successfully.")


if __name__ == "__main__":
    main()
