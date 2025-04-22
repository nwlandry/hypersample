import random
from concurrent.futures import ProcessPoolExecutor
from warnings import warn

import numpy as np
from arch.unitroot import DFGLS

from . import utilities
from .utilities import Assortativity

__all__ = [
    "sample",
    "sampling_gap",
    "burn_in",
]


def sample(H, nsamples=1, burnin_steps=None, gap=None, heuristic=True, return_assortativity=False):
    """Main function to sample random hypergraphs.

    The function takes the following steps:
    1. Attempt to estimate the sampling gap using heuristics.
    2. Estimate the sampling gap using `gap_algo`. This is usually `get_sampling_gap`.
    3. Burn-in the hypergraph if this has not been done already.
    4. Sample the hypergraph `n` times.
    5. Return the list of sampled hypergraphs.

    Parameters
    ----------
    H: xgi.Hypergraph
        Hypergraph to sample from.
    n : int, optional
        Number of samples to generate.
    gap : int
        Number of edge shuffles to perform between each sample.
    gap_algo: callable, optional
        Function to use to estimate the sampling gap.
        Use a lambda over `get_sampling_gap` to pass arguments.
        Example: `lambda E: get_sampling_gap(E, burn_in=1000, T=500, C=10, u=1, lag=1, alpha=0.05)`

    Returns
    -------
    list
        List of sampled hypergraphs.

    Raises
    ------
    ValueError
        If the sampling gap provided is negative.

    RuntimeError
        If `gap_algo` fails to estimate the sampling gap (i.e. returns 0 or less).
    """

    if nsamples < 1:
        raise ValueError("Number of samples must be positive.")

    if gap is None and nsamples > 1:
            gap = sampling_gap(H, heuristic=heuristic)
    elif gap < 0:
        raise ValueError("Sampling gap must be non-negative.")
    
    if return_assortativity:
        a = Assortativity(H)
        a_list = burn_in(H, a=a, burnin_steps=burnin_steps, heuristic=heuristic, return_assortativity=True)[1]
    else:
        burn_in(H, a=a, burnin_steps=burnin_steps, heuristic=heuristic)
    
    if nsamples == 1:
        return H
    else:
        H_list = [H]
        for _n in range(nsamples - 1):
            for _g in range(gap):
                if return_assortativity:
                    _shuffle(H, a)
                    a_list.append(a.get())
                else:
                    e_id1, e_id2 = random.sample(list(H.edges), 2)
                    H.random_edge_shuffle(e_id1, e_id2)

            H_list.append(H.copy())

    if return_assortativity:
        return H_list, a_list
    else:
        return H_list


def sampling_gap(
    H,
    a=None,
    T=500,
    C=10,
    u=1,
    lag=1,
    alpha=0.05,
    delta=1,
    parallel=True,
    heuristic=False,
    burnin_steps=None,
) -> int:
    """Estimate the sampling gap for a given network.

    Guesses the sampling gap in increments of the number of edges.
    Executes multiple independent chains and tests for auto-correlation.
    If less than `u` chains are found to have auto-correlation,
    we consider the sampling gap to be sufficiently large.

    Parameters
    ----------
    H : xgi.Hypergraph
    T : int, optional
        Length of each independent chain. By default, 500.
    C : int, optional
        Number of chains to run. By default, 10
    u : int, optional
        Maximum number of chains that can fail the auto-correlation test.
    lag : int, optional
        Lag for the auto-correlation test.
    alpha : float, optional
        Significance level for the auto-correlation test.
    delta : int, optional
        Increment for the sampling gap, in multiples of the number of edges.
        Default is 1.
    parallel : bool, optional
        Whether to run chains in parallel using ProcessPoolExecutor.

    Returns
    -------
    int
        Estimated sampling gap.
    """
    num_edges = H.num_edges

    if heuristic:
        return 2 * num_edges

    if a is None:
        a = Assortativity(H)

    # TODO: refine this guess
    eta = num_edges
    d_eta = C
    delta_eta = int(delta * num_edges)

    # burn-in period
    if burnin_steps is None:
        burnin_steps = 10 * num_edges
    burn_in(H, burnin_steps=burnin_steps)

    chains = [H.copy() for _ in range(C)]
    alist = [a.copy() for _ in range(C)]

    while d_eta > u:
        eta += delta_eta
        d_eta = 0
        if parallel:
            with ProcessPoolExecutor(C) as executor:
                results = executor.map(
                    _process_chain,
                    chains,
                    alist,
                    [eta] * C,
                    [T] * C,
                    [lag] * C,
                    [alpha] * C,
                )
                d_eta = sum(results)
        else:
            for a, chain in zip(alist, chains):
                if _process_chain(chain, a, eta, T, lag, alpha):
                    d_eta += 1

    return eta


def burn_in(
    H,
    a=None,
    burnin_steps=None,
    max_iter=1000,
    heuristic=False,
    return_assortativity=False,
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
    if heuristic:
        burnin_steps = 10 * H.num_edges

    if a is not None and return_assortativity:
        a = Assortativity(H)
        a_list = [a.get()]

    if burnin_steps is not None and burnin_steps >= 0:
        for _ in range(burnin_steps):
            if return_assortativity:
                _shuffle(H, a)
                a_list.append(a.get())
            else:
                e_id1, e_id2 = random.sample(list(H.edges), 2)
                H.random_edge_shuffle(e_id1, e_id2)

        if return_assortativity:
            return burnin_steps, a_list
        else:
            return burnin_steps

    if a is None:
        a = Assortativity(H)

    print("Sampling gap is unknown. Using heuristic.")
    gap = 1000

    if return_assortativity:
        a_list = [a.get()]

    burnin_steps = 0
    for _ in range(max_iter):
        test_rho = np.zeros(gap)
        for i in range(gap):
            _shuffle(H, a)
            test_rho[i] = a.get()
            burnin_steps += 1

        if return_assortativity:
            a_list.extend(test_rho.tolist())

        result = DFGLS(test_rho, trend="c", lags=0)
        if result.pvalue < 0.05:  # Reject non-stationarity
            if return_assortativity:
                return burnin_steps, a_list
            else:
                return burnin_steps

    # warn user that max_iter was reached
    warn("Burn-in did not converge. Consider increasing guess_gap or max_iter.")


def _shuffle(H, a):
    e_id1, e_id2 = random.sample(list(H.edges), 2)
    e1 = list(H._edge[e_id1])
    e2 = list(H._edge[e_id2])
    H.random_edge_shuffle(e_id1, e_id2)
    e1new = list(H._edge[e_id1])
    e2new = list(H._edge[e_id2])
    a.update(e1new, e2new, e1, e2)


def _process_chain(H, a, eta, T, lag, alpha):
    """Process a single chain for `get_sampling_gap`.

    Parameters
    ----------
    chain : EdgeShuffler
        EdgeShuffler instance.
    eta : int
        Current guess for the sampling gap.
    T : int
        Length of each independent chain.
    lag : int
        Lag for the auto-correlation test.
    alpha : float
        Significance level for the auto-correlation test.

    Returns
    -------
    bool
        Whether the chain has auto-correlation.
    """
    seq = []
    # construct sequence S so that
    # for 1 <= i <= T, S[i] = measure(x_(eta * (i - 1) + 1))
    for _t in range(T):
        for _e in range(eta):
            _shuffle(H, a)
        seq.append(a.get())
    # compute auto-correlation
    print("Completed!", flush=True)
    return utilities.auto_correlation_test(seq, lag, alpha)
