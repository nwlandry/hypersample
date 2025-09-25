import random
from multiprocessing import Pool
from warnings import warn

import numpy as np
import xgi
from arch.unitroot import DFGLS

from . import utilities
from .assortativity import Assortativity

__all__ = [
    "sample",
    "sampling_gap",
    "burn_in",
    "sampling_gap_parallel",
]


def sample(
    H: xgi.Hypergraph,
    nsamples: int = 1,
    burnin_steps: int | None = None,
    gap: int | None = None,
    heuristic: bool = True,
    track_assortativity: bool = False,
) -> tuple[list[xgi.Hypergraph], list[float] | None]:
    """Common implementation for sampling with or without assortativity tracking.

    Parameters
    ----------
    H : xgi.Hypergraph
        Input hypergraph to sample from. This hypergraph WILL be modified.
    nsamples : int, default=1
        Number of hypergraph samples to generate.
    burnin_steps : int | None, default=None
        Number of edge shuffles to perform during burn-in phase.
        If None, will be determined automatically.
    gap : int | None, default=None
        Number of edge shuffles to perform between each sample.
        If None, will be determined automatically for nsamples > 1.
    heuristic : bool, optional
        If True, uses a simple heuristic for the burn-in and sampling gap.
    track_assortativity : bool, default=False
        Whether to track and return assortativity values.

    Returns
    -------
    tuple[list[xgi.Hypergraph], list[float] | None]
        A tuple containing the hypergraph samples and optionally assortativity values.

    Raises
    ------
    ValueError
        If sampling gap provided is negative or nsamples is less than 1.
    """
    edge_ids = list(H.edges)
    if nsamples < 1:
        raise ValueError("Number of samples must be positive.")

    if gap is None:
        if nsamples > 1:
            gap = sampling_gap(H, heuristic=heuristic)
    elif gap < 0:
        raise ValueError("Sampling gap must be non-negative.")

    if track_assortativity:
        a = Assortativity(H)
        a_list = burn_in(
            H,
            a=a,
            burnin_steps=burnin_steps,
            heuristic=heuristic,
            track_assortativity=True,
        )[1]
    else:
        burn_in(H, burnin_steps=burnin_steps, heuristic=heuristic)

    if nsamples == 1:
        return H
    else:
        H_list = [H]
        for _n in range(nsamples - 1):
            for _g in range(gap):
                e_id1, e_id2 = random.sample(edge_ids, 2)
                if track_assortativity:
                    _shuffle(H, e_id1, e_id2, a)
                    a_list.append(a.get())
                else:
                    H.random_edge_shuffle(e_id1, e_id2)

            H_list.append(H.copy())

    if track_assortativity:
        return H_list, a_list
    else:
        return H_list


# ----- Sampling gap estimation -----


def sampling_gap(
    H: xgi.Hypergraph,
    a: Assortativity | None = None,
    T: int = 500,
    C: int = 10,
    u: int = 1,
    lag: int = 1,
    alpha: float = 0.05,
    delta: int = 0.1,
    heuristic: bool = False,
    burnin_steps: int = None,
    gap_estimate: int = 0,
    verbose: bool = False,
    incremental_filepath: str = None,
) -> int:
    """Estimate the sampling gap for a given hypergraph.

    Determines the minimum number of edge shuffles needed between samples to ensure
    statistical independence. Uses multiple independent Markov chains and tests for
    auto-correlation to find an appropriate gap.

    Parameters
    ----------
    H : xgi.Hypergraph
        The hypergraph for which to estimate the sampling gap. This hypergraph WILL be modified.
    a : Assortativity | None, default=None
        Precomputed assortativity object. If None, one will be created.
    T : int, default=500
        Length of each independent chain.
    C : int, default=10
        Number of chains to run.
    u : int, default=1
        Maximum number of chains that can fail the auto-correlation test.
    lag : int, default=1
        Lag for the auto-correlation test.
    alpha : float, default=0.05
        Significance level for the auto-correlation test.
    delta : int, default=0.1
        Increment for the sampling gap, in multiples of the number of edges.
    heuristic : bool, default=False
        If True, uses a simple heuristic (2 * num_edges) instead of statistical testing.
    burnin_steps : int | None, default=None
        Number of edge shuffles to perform during burn-in. If None, uses default.
    gap_estimate : int, default 0
        The guess to start with for the sampling gap
    verbose : bool, default 0
        Whether to print the progress of the algo
    incremental_filepath : str, default None
        The filepath to store the sampling gaps tried.


    Returns
    -------
    int
        Estimated sampling gap (number of edge shuffles required between samples).
    """
    num_edges = H.num_edges
    edge_ids = list(H.edges)

    if heuristic:
        return 2 * num_edges

    # Prepare assortativity object
    assortativity = a if a is not None else Assortativity(H)

    # Initial gap estimate
    failed_chains = C
    gap_increment = int(delta * num_edges)

    # Perform burn-in
    if burnin_steps is None:
        burnin_steps = 100 * num_edges

    burn_in(H, burnin_steps=burnin_steps)

    if verbose:
        print("Burn-in complete!", flush=True)

    # Create independent chains for testing
    chains = [H.copy() for _ in range(C)]
    chain_assortativities = [assortativity.copy() for _ in range(C)]

    while failed_chains > u:
        gap_estimate += gap_increment
        failed_chains = 0
        for a, chain in zip(chain_assortativities, chains):
            if _process_chain(chain, edge_ids, a, gap_estimate, T, lag, alpha):
                failed_chains += 1
                if failed_chains > u:
                    break
        if verbose:
            print(f"Finished gap = {round(gap_estimate/num_edges, 2)}|E|", flush=True)

        if incremental_filepath:
            with open(incremental_filepath, "a") as f:
                f.write(f"{gap_estimate}\n")
    return gap_estimate


def sampling_gap_parallel(
    H: xgi.Hypergraph,
    a: Assortativity | None = None,
    T: int = 500,
    C: int = 10,
    u: int = 1,
    lag: int = 1,
    alpha: float = 0.05,
    delta: int = 0.1,
    heuristic: bool = False,
    burnin_steps: int = None,
    gap_estimate: int = 0,
    verbose: bool = False,
    num_threads: int = None,
    incremental_filepath: str = None,
) -> int:
    """Estimate the sampling gap for a given hypergraph.

    Determines the minimum number of edge shuffles needed between samples to ensure
    statistical independence. Uses multiple independent Markov chains and tests for
    auto-correlation to find an appropriate gap.

    Parameters
    ----------
    H : xgi.Hypergraph
        The hypergraph for which to estimate the sampling gap. This hypergraph WILL be modified.
    a : Assortativity | None, default=None
        Precomputed assortativity object. If None, one will be created.
    T : int, default=500
        Length of each independent chain.
    C : int, default=10
        Number of chains to run.
    u : int, default=1
        Maximum number of chains that can fail the auto-correlation test.
    lag : int, default=1
        Lag for the auto-correlation test.
    alpha : float, default=0.05
        Significance level for the auto-correlation test.
    delta : int, default=0.1
        Increment for the sampling gap, in multiples of the number of edges.
    heuristic : bool, default=False
        If True, uses a simple heuristic (2 * num_edges) instead of statistical testing.
    burnin_steps : int | None, default=None
        Number of edge shuffles to perform during burn-in. If None, uses default.
    gap_estimate : int, default 0
        The guess to start with for the sampling gap
    verbose : bool, default 0
        Whether to print the progress of the algo
    num_threads : int, default None
        The number of threads with which to parallelize
    incremental_filepath : str, default None
        The filepath to store the sampling gaps tried.


    Returns
    -------
    int
        Estimated sampling gap (number of edge shuffles required between samples).
    """
    num_edges = H.num_edges
    edge_ids = list(H.edges)

    if heuristic:
        return 2 * num_edges

    # Prepare assortativity object
    assortativity = a if a is not None else Assortativity(H)

    # Initial gap estimate
    failed_chains = C
    gap_increment = int(delta * num_edges)

    # Perform burn-in
    if burnin_steps is None:
        burnin_steps = 100 * num_edges

    burn_in(H, burnin_steps=burnin_steps)

    if verbose:
        print("Burn-in complete!", flush=True)

    # Create independent chains for testing
    chains = [H.copy() for _ in range(C)]
    chain_assortativities = [assortativity.copy() for _ in range(C)]
    chain_assortativities = [assortativity.copy() for _ in range(C)]

    _worker_data = None

    with Pool(
        processes=num_threads,
        initializer=_init_worker,
        initargs=(chains, edge_ids, chain_assortativities, T, lag, alpha),
    ) as pool:
        while failed_chains > u:
            gap_estimate += gap_increment
            failed_chains = 0
            results = pool.map(
                _process_chain_index, [(i, gap_estimate) for i in range(C)]
            )
            failed_chains = sum(results)

            if verbose:
                print(
                    f"Finished gap = {round(gap_estimate/num_edges, 2)}|E|", flush=True
                )

            if incremental_filepath:
                with open(incremental_filepath, "a") as f:
                    f.write(f"{gap_estimate}\n")
    return gap_estimate


# ----- Burn-in functions -----


def burn_in(
    H,
    a=None,
    burnin_steps=None,
    gap=None,
    max_iter=1000,
    heuristic=False,
    track_assortativity=False,
    p=0.05,
):
    """Burn-in a hypergraph.

    Repeatedly shuffles its edges, collecting degree assortativity terms.
    These terms are then tested for stationarity using the DFGLS test.
    If the terms are stationary, the hypergraph is considered burned in.

    See also: https://arch.readthedocs.io/en/latest/unitroot/generated/arch.unitroot.DFGLS.html

    Parameters
    ----------
    E: EdgeShuffler
        EdgeShuffler instance to burn-in.
    guess_gap : int, optional
        Guess for the sampling gap. Default is 0 (unknown).
        Order of precedence: guess_gap > E.gap > 1000.
    max_iter : int, optional
        Maximum number of stationary tests to perform.
    p : float, optional
        Significance of the burn-in DFGLS test, default 0.05.

    Raises
    ------
    UserWarning
        If the burn-in process fails to converge after `max_iter` iterations.
        If the sampling gap is unknown and a guess is not provided.
    """
    edge_ids = list(H.edges)
    if heuristic:
        burnin_steps = 10 * H.num_edges

    if a is not None and track_assortativity:
        a = Assortativity(H)
        a_list = [a.get()]

    if burnin_steps is not None and burnin_steps >= 0:
        e_id1, e_id2 = random.sample(edge_ids, 2)
        for _ in range(burnin_steps):
            if track_assortativity:
                _shuffle(H, e_id1, e_id2, a)
                a_list.append(a.get())
            else:
                H.random_edge_shuffle(e_id1, e_id2)

        if track_assortativity:
            return burnin_steps, a_list
        else:
            return burnin_steps

    if a is None:
        a = Assortativity(H)

    print("Sampling gap is unknown. Using heuristic.")
    if gap is None:
        gap = sampling_gap(H, heuristic=True)

    if track_assortativity:
        a_list = [a.get()]

    burnin_steps = 0
    for _ in range(max_iter):
        test_rho = np.zeros(gap)
        e_id1, e_id2 = random.sample(edge_ids, 2)
        for i in range(gap):
            _shuffle(H, e_id1, e_id2, a)
            test_rho[i] = a.get()
            burnin_steps += 1

        if track_assortativity:
            a_list.extend(test_rho.tolist())

        result = DFGLS(test_rho, trend="c", lags=0)
        if result.pvalue < p:  # Reject non-stationarity
            if track_assortativity:
                return burnin_steps, a_list
            else:
                return burnin_steps

    # warn user that max_iter was reached
    warn("Burn-in did not converge. Consider increasing guess_gap or max_iter.")


# ----- Helper functions -----


def _shuffle(H: xgi.Hypergraph, e_id1, e_id2, a: Assortativity) -> None:
    """Perform a single edge shuffle and update assortativity.

    Parameters
    ----------
    H : xgi.Hypergraph
        Hypergraph to shuffle. This hypergraph WILL be modified.
    a : Assortativity
        Assortativity object to update after shuffling.
    """
    e1 = list(H._edge[e_id1])
    e2 = list(H._edge[e_id2])
    H.random_edge_shuffle(e_id1, e_id2)
    e1_new = list(H._edge[e_id1])
    e2_new = list(H._edge[e_id2])
    a.update(e1_new, e2_new, e1, e2)


def _process_chain(
    H: xgi.Hypergraph,
    edge_ids: list,
    a: Assortativity,
    gap_estimate: int,
    T: int,
    lag: int,
    alpha: float,
) -> bool:
    """Process a single Markov chain for sampling gap estimation.

    Parameters
    ----------
    H : xgi.Hypergraph
        Hypergraph to use for this chain. This hypergraph WILL be modified.
    a : Assortativity
        Assortativity object for this chain.
    gap_estimate : int
        Current guess for the sampling gap.
    T : int
        Length of the Markov chain.
    lag : int
        Lag for the auto-correlation test.
    alpha : float
        Significance level for the auto-correlation test.

    Returns
    -------
    bool
        True if auto-correlation is detected, False otherwise.
    """
    sequence = []
    # Generate sequence of assortativity values
    # construct sequence S so that
    # for 1 <= i <= T, S[i] = measure(x_(eta * (i - 1) + 1))
    for _t in range(T):
        for _g in range(gap_estimate):
            e_id1, e_id2 = random.sample(edge_ids, 2)
            _shuffle(H, e_id1, e_id2, a)
        # This creates a sequence of length T, populated with
        # the assortativity values obtained after the sampling gap
        sequence.append(a.get())

    # Test for autocorrelation
    return utilities.auto_correlation_test(sequence, lag, alpha)


def _init_worker(chains, edge_ids, chain_assortativities, T, lag, alpha):
    global _worker_data
    _worker_data = (chains, edge_ids, chain_assortativities, T, lag, alpha)


def _process_chain_index(args):
    idx, gap_estimate = args
    chains, edge_ids, chain_assortativities, T, lag, alpha = _worker_data
    chain = chains[idx]
    a = chain_assortativities[idx]
    return _process_chain(chain, edge_ids, a, gap_estimate, T, lag, alpha)
