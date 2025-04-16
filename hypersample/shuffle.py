import logging
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings

import numpy as np
from arch.unitroot import DFGLS
import xgi

from . import utilities
from .utilities import Assortativity

__all__ = [
    "sample",
    "sample_with_assortativity",
    "sampling_gap",
    "burn_in",
    "burn_in_with_assortativity",
]

logger = logging.getLogger(__name__)

# ----- Core sampling functions -----


def sample(
    H: xgi.Hypergraph,
    nsamples: int = 1,
    burnin_steps: int | None = None,
    gap: int | None = None,
) -> list[xgi.Hypergraph]:
    """Generate random hypergraph samples through edge shuffling.

    This function shuffles the edges of the input hypergraph to produce
    statistically independent samples. The input hypergraph H is
    intentionally modified during this process.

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

    Returns
    -------
    list[xgi.Hypergraph]
        A list containing the generated hypergraph samples.
        The first element is always the modified input hypergraph.
        Returns a list of length 1 when nsamples=1.

    Raises
    ------
    ValueError
        If sampling gap provided is negative or nsamples is less than 1.
    """
    samples, _ = _sample_common(
        H, nsamples, burnin_steps, gap, track_assortativity=False
    )
    return samples


def sample_with_assortativity(
    H: xgi.Hypergraph,
    nsamples: int = 1,
    burnin_steps: int | None = None,
    gap: int | None = None,
) -> tuple[list[xgi.Hypergraph], list[float]]:
    """Generate random hypergraph samples and track assortativity values.

    Similar to sample(), but also tracks and returns assortativity values
    during the sampling process.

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

    Returns
    -------
    tuple[list[xgi.Hypergraph], list[float]]
        A tuple containing:
        - A list of hypergraph samples (of length 1 when nsamples=1)
        - A list of assortativity values

    Raises
    ------
    ValueError
        If sampling gap provided is negative or nsamples is less than 1.
    """
    samples, assortativity_values = _sample_common(
        H, nsamples, burnin_steps, gap, track_assortativity=True
    )
    return samples, assortativity_values if assortativity_values is not None else []


def _sample_common(
    H: xgi.Hypergraph,
    nsamples: int = 1,
    burnin_steps: int | None = None,
    gap: int | None = None,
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
    if nsamples < 1:
        raise ValueError("Number of samples must be positive.")

    assortativity_values = [] if track_assortativity else None
    assortativity = Assortativity(H) if track_assortativity else None

    # Handle burn-in phase
    if burnin_steps is None or burnin_steps > 0:
        if track_assortativity:
            burnin_steps, burnin_values = burn_in_with_assortativity(
                H, a=assortativity, burnin_steps=burnin_steps
            )
            if assortativity_values is not None:
                assortativity_values.extend(burnin_values)
        else:
            burnin_steps = burn_in(H, burnin_steps=burnin_steps)

    # Determine sampling gap if not provided
    if gap is None:
        if nsamples > 1:
            gap = sampling_gap(H, a=assortativity)
        else:
            gap = 0
    elif gap < 0:
        raise ValueError("Sampling gap must be non-negative.")

    # Generate samples
    H_list = [H]  # First sample is the modified input hypergraph

    # Generate additional samples
    for _ in range(nsamples - 1):
        for _ in range(gap):
            if track_assortativity:
                _shuffle(H, assortativity)
                if assortativity_values is not None:
                    assortativity_values.append(assortativity.get())
            else:
                e_id1, e_id2 = random.sample(list(H.edges), 2)
                H.random_edge_shuffle(e_id1, e_id2)

        H_list.append(H.copy())

    return H_list, assortativity_values


# ----- Burn-in functions -----


def burn_in(
    H: xgi.Hypergraph,
    burnin_steps: int | None = None,
    max_iter: int = 1000,
    heuristic: bool = False,
) -> int:
    """Burn-in a hypergraph by repeatedly shuffling its edges.

    Performs edge shuffles until the hypergraph reaches a stationary distribution.
    This is determined either by a fixed number of steps or by testing for stationarity.

    Parameters
    ----------
    H: xgi.Hypergraph
        Hypergraph to burn-in. This hypergraph WILL be modified.
    burnin_steps : int | None, default=None
        Predefined number of steps to burn-in. If provided, stationarity testing is skipped.
    max_iter : int, default=1000
        Maximum number of stationarity tests to perform.
    heuristic : bool, default=False
        If True, uses a simple heuristic (10 * num_edges) for burnin_steps.

    Returns
    -------
    int
        The number of burn-in steps performed

    Raises
    ------
    UserWarning
        If the burn-in process fails to converge after `max_iter` iterations.
    """
    steps, _ = _burn_in_common(
        H,
        burnin_steps=burnin_steps,
        max_iter=max_iter,
        heuristic=heuristic,
        track_assortativity=False,
    )
    return steps


def burn_in_with_assortativity(
    H: xgi.Hypergraph,
    a: Assortativity | None = None,
    burnin_steps: int | None = None,
    max_iter: int = 1000,
    heuristic: bool = False,
) -> tuple[int, list[float]]:
    """Burn-in a hypergraph and track assortativity values.

    Similar to burn_in(), but also tracks and returns assortativity values.

    Parameters
    ----------
    H: xgi.Hypergraph
        Hypergraph to burn-in. This hypergraph WILL be modified.
    a: Assortativity | None, default=None
        Precomputed assortativity object. If None, one will be created.
    burnin_steps : int | None, default=None
        Predefined number of steps to burn-in. If provided, stationarity testing is skipped.
    max_iter : int, default=1000
        Maximum number of stationarity tests to perform.
    heuristic : bool, default=False
        If True, uses a simple heuristic (10 * num_edges) for burnin_steps.

    Returns
    -------
    tuple[int, list[float]]
        A tuple containing:
        - The number of burn-in steps performed
        - A list of assortativity values collected during burn-in

    Raises
    ------
    UserWarning
        If the burn-in process fails to converge after `max_iter` iterations.
    """
    steps, assortativity_values = _burn_in_common(
        H,
        a=a,
        burnin_steps=burnin_steps,
        max_iter=max_iter,
        heuristic=heuristic,
        track_assortativity=True,
    )
    return steps, assortativity_values if assortativity_values is not None else []


def _burn_in_common(
    H: xgi.Hypergraph,
    a: Assortativity | None = None,
    burnin_steps: int | None = None,
    max_iter: int = 1000,
    heuristic: bool = False,
    track_assortativity: bool = False,
) -> tuple[int, list[float] | None]:
    """Common implementation for burn-in with or without assortativity tracking.

    Parameters
    ----------
    H: xgi.Hypergraph
        Hypergraph to burn-in. This hypergraph WILL be modified.
    a: Assortativity | None, default=None
        Precomputed assortativity object. If None, one will be created.
    burnin_steps : int | None, default=None
        Predefined number of steps to burn-in. If provided, stationarity testing is skipped.
    max_iter : int, default=1000
        Maximum number of stationarity tests to perform.
    heuristic : bool, default=False
        If True, uses a simple heuristic (10 * num_edges) for burnin_steps.
    track_assortativity : bool, default=False
        Whether to track and return assortativity values.

    Returns
    -------
    tuple[int, list[float] | None]
        A tuple containing:
        - The number of burn-in steps performed
        - A list of assortativity values (if track_assortativity=True) or None
    """
    assortativity_values = [] if track_assortativity else None
    assortativity = a if a is not None else Assortativity(H)

    if track_assortativity and assortativity_values is not None:
        assortativity_values.append(assortativity.get())

    # Use heuristic if specified
    if heuristic:
        burnin_steps = 10 * H.num_edges

    # If burnin_steps is provided, perform fixed-step burn-in
    if burnin_steps is not None and burnin_steps >= 0:
        for _ in range(burnin_steps):
            _shuffle(H, assortativity)
            if track_assortativity and assortativity_values is not None:
                assortativity_values.append(assortativity.get())
        return burnin_steps, assortativity_values

    # Otherwise perform automatic burn-in detection
    logger.info("Sampling gap is unknown. Using heuristic for initial guess.")
    gap = min(1000, round(H.num_edges))

    total_steps = 0
    for _ in range(max_iter):
        test_rho = np.zeros(gap)
        for i in range(gap):
            _shuffle(H, assortativity)
            test_rho[i] = assortativity.get()
            total_steps += 1

            if track_assortativity and assortativity_values is not None:
                assortativity_values.append(test_rho[i])

        # Test for stationarity
        result = DFGLS(test_rho, trend="c", lags=0)
        if result.pvalue < 0.05:  # Reject non-stationarity
            return total_steps, assortativity_values

    # Warn if burn-in didn't converge
    warnings.warn("Burn-in did not converge. Consider increasing max_iter.")
    return total_steps, assortativity_values


# ----- Sampling gap estimation -----


def sampling_gap(
    H: xgi.Hypergraph,
    a: Assortativity | None = None,
    T: int = 500,
    C: int = 10,
    u: int = 1,
    lag: int = 1,
    alpha: float = 0.05,
    delta: int = 1,
    parallel: bool = True,
    heuristic: bool = False,
    burnin_steps: int | None = None,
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
    delta : int, default=1
        Increment for the sampling gap, in multiples of the number of edges.
    parallel : bool, default=True
        Whether to run chains in parallel using ProcessPoolExecutor.
    heuristic : bool, default=False
        If True, uses a simple heuristic (2 * num_edges) instead of statistical testing.
    burnin_steps : int | None, default=None
        Number of edge shuffles to perform during burn-in. If None, uses default.

    Returns
    -------
    int
        Estimated sampling gap (number of edge shuffles required between samples).
    """
    num_edges = H.num_edges

    # Fast path: use heuristic
    if heuristic:
        return 2 * num_edges

    # Prepare assortativity object
    assortativity = a if a is not None else Assortativity(H)

    # Initial gap estimate
    gap_estimate = num_edges
    failed_chains = C
    gap_increment = int(delta * num_edges)

    # Perform burn-in
    if burnin_steps is None:
        burnin_steps = 10 * num_edges
    burn_in(H, burnin_steps=burnin_steps)

    # Create independent chains for testing
    chains = [H.copy() for _ in range(C)]
    chain_assortativities = [assortativity.copy() for _ in range(C)]

    # Increase gap until enough chains pass the autocorrelation test
    while failed_chains > u:
        gap_estimate += gap_increment
        failed_chains = 0

        if parallel:
            with ProcessPoolExecutor() as executor:
                futures = [
                    executor.submit(
                        _process_chain, chain, a_obj, gap_estimate, T, lag, alpha
                    )
                    for chain, a_obj in zip(chains, chain_assortativities)
                ]

                for future in as_completed(futures):
                    if future.result():
                        # _process_chain() == True
                        # auto-correlation detected
                        failed_chains += 1
        else:
            for chain, a_obj in zip(chains, chain_assortativities):
                if _process_chain(chain, a_obj, gap_estimate, T, lag, alpha):
                    failed_chains += 1

    return gap_estimate


# ----- Helper functions -----


def _shuffle(H: xgi.Hypergraph, a: Assortativity) -> None:
    """Perform a single edge shuffle and update assortativity.

    Parameters
    ----------
    H : xgi.Hypergraph
        Hypergraph to shuffle. This hypergraph WILL be modified.
    a : Assortativity
        Assortativity object to update after shuffling.
    """
    e_id1, e_id2 = random.sample(list(H.edges), 2)
    e1 = list(H._edge[e_id1])
    e2 = list(H._edge[e_id2])
    H.random_edge_shuffle(e_id1, e_id2)
    e1_new = list(H._edge[e_id1])
    e2_new = list(H._edge[e_id2])
    a.update(e1_new, e2_new, e1, e2)


def _process_chain(
    H: xgi.Hypergraph, a: Assortativity, eta: int, T: int, lag: int, alpha: float
) -> bool:
    """Process a single Markov chain for sampling gap estimation.

    Parameters
    ----------
    H : xgi.Hypergraph
        Hypergraph to use for this chain. This hypergraph WILL be modified.
    a : Assortativity
        Assortativity object for this chain.
    eta : int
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
        for _e in range(eta):
            _shuffle(H, a)
        sequence.append(a.get())

    # Test for autocorrelation
    return utilities.auto_correlation_test(sequence, lag, alpha)
