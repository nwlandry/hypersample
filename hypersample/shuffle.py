import logging
import random
from concurrent.futures import ProcessPoolExecutor
from typing import List, Tuple, Optional, Union
import warnings

import numpy as np
from arch.unitroot import DFGLS
import xgi

from . import utilities
from .utilities import Assortativity

__all__ = [
    "sample",
    "sampling_gap",
    "burn_in",
]

logger = logging.getLogger(__name__)


def sample(
    H: xgi.Hypergraph,
    nsamples: int = 1,
    burnin_steps: Optional[int] = None,
    gap: Optional[int] = None,
    return_assortativity: bool = False,
) -> Union[
    xgi.Hypergraph, List[xgi.Hypergraph], Tuple[List[xgi.Hypergraph], List[float]]
]:
    """Main function to sample random hypergraphs.

    The function takes the following steps:
    1. Burn-in the hypergraph if needed using the specified or automatic burnin_steps
    2. Determine the sampling gap if not provided
    3. Sample the hypergraph `nsamples` times
    4. Return sampled hypergraphs and optionally assortativity values

    Parameters
    ----------
    H: xgi.Hypergraph
        Hypergraph to sample from.
    nsamples : int, optional
        Number of samples to generate. Default is 1.
    burnin_steps : int, optional
        Number of edge shuffles to perform during burn-in phase.
        If None, will be determined automatically.
    gap : int, optional
        Number of edge shuffles to perform between each sample.
        If None, will be determined automatically.
    return_assortativity : bool, optional
        Whether to return assortativity values along with hypergraphs.
        Default is False.

    Returns
    -------
    Union[xgi.Hypergraph, List[xgi.Hypergraph], Tuple[List[xgi.Hypergraph], List[float]]]
        If nsamples=1 and return_assortativity=False: a single hypergraph
        If nsamples>1 and return_assortativity=False: a list of hypergraphs
        If return_assortativity=True: a tuple of (list of hypergraphs, list of assortativity values)

    Raises
    ------
    ValueError
        If the sampling gap provided is negative or nsamples is less than 1.
    """

    if nsamples < 1:
        raise ValueError("Number of samples must be positive.")

    a_list: List[float] = []
    a = Assortativity(H) if return_assortativity else None

    if gap is None:
        if nsamples > 1:
            gap = sampling_gap(H)
    elif gap < 0:
        raise ValueError("Sampling gap must be non-negative.")
    else:
        burnin_steps, ab = burn_in(
            H, burnin_steps=burnin_steps, return_assortativity=return_assortativity
        )
        if return_assortativity and ab is not None:
            a_list = ab

    if nsamples == 1:
        return H
    else:
        H_list = [H]
        for _n in range(nsamples - 1):
            for _g in range(0 if gap is None else gap):
                if return_assortativity and a is not None:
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
    H: xgi.Hypergraph,
    a: Optional[Assortativity] = None,
    T: int = 500,
    C: int = 10,
    u: int = 1,
    lag: int = 1,
    alpha: float = 0.05,
    delta: int = 1,
    parallel: bool = True,
    heuristic: bool = False,
    burnin_steps: Optional[int] = None,
) -> int:
    """Estimate the sampling gap for a given hypergraph.

    Determines the minimum number of edge shuffles needed between samples to ensure
    statistical independence. Uses multiple independent Markov chains and tests for
    auto-correlation to find an appropriate gap.

    Parameters
    ----------
    H : xgi.Hypergraph
        The hypergraph for which to estimate the sampling gap
    a : Assortativity, optional
        Precomputed assortativity object. If None, one will be created.
    T : int, optional
        Length of each independent chain. By default, 500.
    C : int, optional
        Number of chains to run. By default, 10.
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
    heuristic : bool, optional
        If True, uses a simple heuristic (2 * num_edges) instead of statistical testing.
    burnin_steps : int, optional
        Number of edge shuffles to perform during burn-in. If None, uses default.

    Returns
    -------
    int
        Estimated sampling gap (number of edge shuffles required between samples).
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
    H: xgi.Hypergraph,
    a: Optional[Assortativity] = None,
    burnin_steps: Optional[int] = None,
    max_iter: int = 1000,
    heuristic: bool = False,
    return_assortativity: bool = False,
) -> Union[int, Tuple[int, List[float]]]:
    """Burn-in a hypergraph by repeatedly shuffling its edges.

    Performs edge shuffles until the hypergraph reaches a stationary distribution.
    This is determined either by a fixed number of steps or by testing for stationarity
    using degree assortativity values.

    Parameters
    ----------
    H: xgi.Hypergraph
        Hypergraph to burn-in.
    a: Assortativity, optional
        Precomputed assortativity object. If None, one will be created.
    burnin_steps : int, optional
        Predefined number of steps to burn-in. If provided, stationarity testing is skipped.
    max_iter : int, optional
        Maximum number of stationarity tests to perform.
    heuristic : bool, optional
        If True, uses a simple heuristic (10 * num_edges) for burnin_steps.
    return_assortativity : bool, optional
        Whether to return the assortativity values collected during burn-in.

    Returns
    -------
    Union[int, Tuple[int, List[float]]]
        If return_assortativity=False: The number of burn-in steps performed
        If return_assortativity=True: A tuple of (burn-in steps, list of assortativity values)

    Raises
    ------
    UserWarning
        If the burn-in process fails to converge after `max_iter` iterations.
    """
    a_list: List[float] = []
    local_a = a

    if heuristic:
        burnin_steps = 10 * H.num_edges

    if return_assortativity:
        if local_a is None:
            local_a = Assortativity(H)
        a_list = [local_a.get()]

    if burnin_steps is not None and burnin_steps >= 0:
        for _ in range(burnin_steps):
            if return_assortativity and local_a is not None:
                _shuffle(H, local_a)
                a_list.append(local_a.get())
            else:
                e_id1, e_id2 = random.sample(list(H.edges), 2)
                H.random_edge_shuffle(e_id1, e_id2)

        if return_assortativity:
            return burnin_steps, a_list
        else:
            return burnin_steps

    if local_a is None:
        local_a = Assortativity(H)

    logger.info("Sampling gap is unknown. Using heuristic.")
    gap = min(1000, round(H.num_edges))

    if return_assortativity:
        a_list = [local_a.get()]

    burnin_steps = 0
    for _ in range(max_iter):
        test_rho = np.zeros(gap)
        for i in range(gap):
            _shuffle(H, local_a)
            test_rho[i] = local_a.get()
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
    warnings.warn(
        "Burn-in did not converge. Consider increasing guess_gap or max_iter."
    )

    if return_assortativity:
        return burnin_steps, a_list
    else:
        return burnin_steps


def _shuffle(H: xgi.Hypergraph, a: Assortativity) -> None:
    """Perform a single edge shuffle and update assortativity.

    Parameters
    ----------
    H : xgi.Hypergraph
        Hypergraph to shuffle
    a : Assortativity
        Assortativity object to update after shuffling

    Returns
    -------
    None
    """
    e_id1, e_id2 = random.sample(list(H.edges), 2)
    e1 = list(H._edge[e_id1])
    e2 = list(H._edge[e_id2])
    H.random_edge_shuffle(e_id1, e_id2)
    e1new = list(H._edge[e_id1])
    e2new = list(H._edge[e_id2])
    a.update(e1new, e2new, e1, e2)


def _process_chain(
    H: xgi.Hypergraph, a: Assortativity, eta: int, T: int, lag: int, alpha: float
) -> bool:
    """Process a single Markov chain for sampling gap estimation.

    Parameters
    ----------
    H : xgi.Hypergraph
        Hypergraph to use for this chain
    a : Assortativity
        Assortativity object for this chain
    eta : int
        Current guess for the sampling gap
    T : int
        Length of the Markov chain
    lag : int
        Lag for the auto-correlation test
    alpha : float
        Significance level for the auto-correlation test

    Returns
    -------
    bool
        True if auto-correlation is detected, False otherwise
    """
    seq = []
    # construct sequence S so that
    # for 1 <= i <= T, S[i] = measure(x_(eta * (i - 1) + 1))
    for _t in range(T):
        for _e in range(eta):
            _shuffle(H, a)
        seq.append(a.get())
    # compute auto-correlation
    logger.info("Completed!")
    return utilities.auto_correlation_test(seq, lag, alpha)
