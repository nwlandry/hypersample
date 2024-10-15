import dataclasses
import logging
import math
import pickle
import random
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, permutations

import numpy as np
import xgi
from arch.unitroot import DFGLS

from . import utilities

__all__ = [
    "Assortativity",
    "EdgeShuffler",
    "get_sampling_gap",
    "sample",
    "sample_direct",
    "sampling_gap_heuristic",
    "burn_in",
]


@dataclasses.dataclass
class Assortativity:
    """Degree assortativity terms for a hypergraph.

    Attributes
    ----------
    deg : dict
        Dictionary of degrees of each node.
    mean_deg : float
        Mean degree.
    num : float
        Numerator of the degree assortativity.
    denom : float
        Denominator of the degree assortativity.
    size : int
        Number of edge combinations.
    """

    deg: dict[int, int]
    mean_deg: float
    num: float
    denom: float
    size: int


class EdgeShuffler:
    """Shuffle edges of a hypergraph.

    Keeps track of edge keys and degree assortativity terms.

    Attributes
    ----------
    online : bool
        Whether the hypergraph contains degree assortativity terms.
        This is True during burn-in and sampling gap calculations.
    burned_in : bool
        Whether the hypergraph has been burned in.
    a : Assortativity
        Degree assortativity terms.
    """

    def __init__(self, H: xgi.Hypergraph, shuffle_once=True, gap=0):
        """Initialize the EdgeShuffler.

        Parameters
        ----------
        H : Hypergraph
            Hypergraph to shuffle edges of.
        shuffle_once : bool, optional
            If True, shuffle edges once and iterate through them.
            If False, randomly sample two edges to shuffle every time.
            Setting this to False is more computationally expensive.
        gap : int, optional
            Number of edge shuffles to perform between each sample.
            Default is 0 (unknown).

        Raises
        ------
        ValueError
            If the hypergraph has less than two edges.

        UserWarning
            If `shuffle_once` is set to False.
        """
        if len(H._edge) < 2:
            raise ValueError("Hypergraph must have at least two edges.")

        # warn about performance
        if not shuffle_once:
            warnings.warn("Shuffling edges randomly is more computationally expensive.")

        if gap < 0:
            warnings.warn("Sampling gap must be non-negative. Setting to 0.")
            gap = 0

        self.H = H.copy()
        self.shuffle_once = shuffle_once
        self.gap = gap
        # States
        self.online = False
        self.burned_in = False
        self._edge_keys = list(H.edges)
        self._n = 0
        self.a = Assortativity({}, 0, 0, 0, 0)
        self._reset()

    def make_online(self):
        """Set the hypergraph to online mode.

        After changing the hypergraph, call this to
        compute the terms needed for degree assortativity.
        """
        self._get_assortativity_terms()
        self.online = True

        logger.debug("Hypergraph is online.")

    def _get_assortativity_terms(self):
        """Get degree assortativity terms for the hypergraph."""
        logger.debug("Computing degree assortativity terms.")

        deg = self.H.degree()
        members = self.H.edges.members(dtype=dict)

        k = [
            deg[n]
            for e in self.H.edges
            for ids in combinations(members[e], 2)
            if ids[0] != ids[1]
            for n in ids
        ]

        mean_deg = np.mean(k)

        k1k2 = [
            (deg[n1] - mean_deg) * (deg[n2] - mean_deg)
            for e in self.H.edges
            for n1, n2 in combinations(members[e], 2)
            if n1 != n2
        ]

        self.a.deg = deg
        self.a.mean_deg = mean_deg
        self.a.num = np.mean(k1k2)
        self.a.denom = np.var(k)
        self.a.size = len(k1k2)

    def _set_delta_numerator(self, e1new: list, e2new: list, e1: list, e2: list):
        """Sets the delta numerator for the hypergraph.

        Call this to update `self.a.num`, the new numerator for degree assortativity.

        Parameters
        ----------
        e1, e2 : list
            List of nodes that have been shuffled.
        e1new, e2new : list
            List of nodes that have been shuffled to.
        """
        if not self.online:
            self.make_online()

        k1k2_e1 = np.sum(
            [
                (self.a.deg[n1] - self.a.mean_deg) * (self.a.deg[n2] - self.a.mean_deg)
                for n1, n2 in combinations(e1, 2)
            ]
        )
        k1k2_e2 = np.sum(
            [
                (self.a.deg[n1] - self.a.mean_deg) * (self.a.deg[n2] - self.a.mean_deg)
                for n1, n2 in combinations(e2, 2)
            ]
        )
        k1k2_e1new = np.sum(
            [
                (self.a.deg[n1] - self.a.mean_deg) * (self.a.deg[n2] - self.a.mean_deg)
                for n1, n2 in combinations(e1new, 2)
            ]
        )
        k1k2_e2new = np.sum(
            [
                (self.a.deg[n1] - self.a.mean_deg) * (self.a.deg[n2] - self.a.mean_deg)
                for n1, n2 in combinations(e2new, 2)
            ]
        )

        self.a.num += ((k1k2_e1new + k1k2_e2new) - (k1k2_e1 + k1k2_e2)) / self.a.size

    def degree_assortativity(self) -> float:
        """Computes the degree assortativity of the hypergraph.

        Returns
        -------
        float
            Degree assortativity.

        Raises
        ------
        RuntimeError
            If the hypergraph has been manually changed by the user.
        """
        if self.online:
            if self.a.deg != self.H.degree():
                raise RuntimeError(
                    """
                    Hypergraph has changed.
                    Call make_online() to update degree assortativity terms,
                    or set self.online to False.
                    """
                )
            return self.a.num / self.a.denom
        return self.degree_assortativity_offline()

    def degree_assortativity_offline(self) -> float:
        """Computes the degree assortativity of the hypergraph offline.

        This is computationally expensive.

        Returns
        -------
        float
            Degree assortativity.
        """
        logger.debug("Computing degree assortativity offline.")

        deg = self.H.degree()
        members = self.H.edges.members(dtype=dict)
        k1k2 = [
            [deg[n1], deg[n2]]
            for e in self.H.edges
            for n1, n2 in permutations(members[e], 2)
            if n1 != n2  # permutations is so that k1 and k2 have the same variance
        ]
        rho = np.corrcoef(np.array(k1k2).T)[0, 1]

        logger.debug("Degree assortativity: %f.", rho)

        return 0 if np.isnan(rho) else rho

    def shuffle(self, online=True):
        """Shuffle the hypergraph once.

        Also updates the degree assortativity terms if possible.

        Parameters
        ----------
        online : bool, optional
            Whether to compute degree assortativity terms.
        """
        # get edge IDs to shuffle
        if self.shuffle_once:
            # reshuffle if we have gone through all edges
            if self._n >= len(self._edge_keys) - 1:
                self._reset()

            e_id1, e_id2 = self._edge_keys[self._n], self._edge_keys[self._n + 1]
            self._n += 2
        else:
            e_id1, e_id2 = random.sample(self._edge_keys, 2)

        # actual shuffling
        if (not online) or (not self.online):
            self.online = False
            self.H.random_edge_shuffle(e_id1, e_id2)
        else:
            e1 = list(self.H._edge[e_id1])
            e2 = list(self.H._edge[e_id2])
            self.H.random_edge_shuffle(e_id1, e_id2)
            e1new = list(self.H._edge[e_id1])
            e2new = list(self.H._edge[e_id2])
            self._set_delta_numerator(e1new, e2new, e1, e2)

    def _reset(self):
        """Reset the edge keys and counter."""
        self._n = 0
        random.shuffle(self._edge_keys)

    def copy(self) -> "EdgeShuffler":
        """Return a deep copy of the EdgeShuffler.

        Note
        ----
        self._edge_keys and self._n are not copied.
        This might impact reproducibility in terms of which edges are shuffled.
        """
        copied = EdgeShuffler(self.H, shuffle_once=self.shuffle_once, gap=self.gap)
        copied.online = self.online
        copied.burned_in = self.burned_in
        copied.a = Assortativity(
            self.a.deg.copy(), self.a.mean_deg, self.a.num, self.a.denom, self.a.size
        )
        return copied

    def save(self, path: str):
        """Save the EdgeShuffler instance to a file.

        Using pickle because xgi.Hypergraph is not JSON serializable.

        Parameters
        ----------
        path : str
            Path to save the EdgeShuffler instance to.
        """
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "EdgeShuffler":
        """Load an EdgeShuffler instance from a file.

        Parameters
        ----------
        path : str
            Path to load the EdgeShuffler instance from.

        Returns
        -------
        EdgeShuffler
            EdgeShuffler instance.
        """
        with open(path, "rb") as f:
            return pickle.load(f)


def _process_chain(
    chain: EdgeShuffler, eta: int, T: int, lag: int, alpha: float
) -> bool:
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
            chain.shuffle()
        seq.append(chain.degree_assortativity())
    # compute auto-correlation
    return utilities.auto_correlation_test(seq, lag, alpha)


def get_sampling_gap(
    E: EdgeShuffler,
    T=500,
    C=10,
    u=1,
    lag=1,
    alpha=0.05,
    delta=1,
    parallel=True,
) -> int:
    """Estimate the sampling gap for a given network.

    Guesses the sampling gap in increments of the number of edges.
    Executes multiple independent chains and tests for auto-correlation.
    If less than `u` chains are found to have auto-correlation,
    we consider the sampling gap to be sufficiently large.

    Parameters
    ----------
    E: EdgeShuffler
        EdgeShuffler instance to get the sampling gap for.
    T : int, optional
        Length of each independent chain.
    C : int, optional
        Number of chains to run.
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
    num_edges = len(E.H.edges)
    # TODO: refine this guess
    eta = num_edges
    d_eta = C
    delta_eta = int(delta * num_edges)

    if not parallel:
        logger.info("Running chains serially. Consider setting parallel=True.")

    # burn-in period
    burn_in_guess = round(math.log(num_edges))
    logger.info("Burning in hypergraph with guess of %d * %d", burn_in_guess, num_edges)
    burn_in(E, guess_gap=burn_in_guess * num_edges)

    while d_eta > u:
        eta += delta_eta
        logger.info("Estimating sampling gap with eta=%d.", eta)
        chains = [E.copy() for _ in range(C)]
        d_eta = 0
        if parallel:
            with ProcessPoolExecutor(C) as executor:
                results = executor.map(
                    _process_chain,
                    chains,
                    [eta] * C,
                    [T] * C,
                    [lag] * C,
                    [alpha] * C,
                )
                d_eta = sum(results)
        else:
            for chain in chains:
                if _process_chain(chain, eta, T, lag, alpha):
                    d_eta += 1

        logger.info("Failed %d chains out of %d.", d_eta, C)

    return eta


def sample(
    E: EdgeShuffler,
    n=1,
    gap_algo=lambda E: get_sampling_gap(E),
) -> list[xgi.Hypergraph]:
    """Main function to sample random hypergraphs.

    The function takes the following steps:
    1. Attempt to estimate the sampling gap using heuristics.
    2. Estimate the sampling gap using `gap_algo`. This is usually `get_sampling_gap`.
    3. Burn-in the hypergraph if this has not been done already.
    4. Sample the hypergraph `n` times.
    5. Return the list of sampled hypergraphs.

    Parameters
    ----------
    E: EdgeShuffler
        EdgeShuffler instance containing hypergraph to sample from.
    gap : int
        Number of edge shuffles to perform between each sample.
    n : int, optional
        Number of samples to generate.
    shuffle_once : bool, optional
        If True, shuffle edges once and iterate through them.
        If False, randomly sample two edges to shuffle every time.
    gap_algo : callable, optional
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

    if n < 1:
        raise ValueError("Number of samples must be positive.")

    H_list = []

    logger.info(
        "Using EdgeShuffler with shuffle_once=%s and gap=%d.", E.shuffle_once, E.gap
    )

    if E.gap > 0:
        logger.info("Using provided gap of %d.", E.gap)
    else:
        # try heuristics
        logger.info("Trying heuristics to estimate sampling gap.")
        E.gap = sampling_gap_heuristic(E)
        logger.info("Heuristic gap: %d.", E.gap)

    # run sampling gap algorithm
    if E.gap == 0:
        logger.info("Estimating sampling gap using %s.", gap_algo.__name__)
        E.gap = gap_algo(E)

    if E.gap <= 0:
        raise RuntimeError("Failed to estimate sampling gap.")

    # burn-in if necessary
    if not E.burned_in:
        logger.info("Burning in hypergraph.")
        burn_in(E)

    E.online = False
    logger.info("Hypergraph is now offline, sampling with gap of %d.", E.gap)
    H_list.append(E.H.copy())

    H_list.extend(sample_direct(E, n - 1))

    return H_list


def sample_direct(E: EdgeShuffler, n=1) -> list[xgi.Hypergraph]:
    """Sample a hypergraph directly, from an EdgeShuffler instance.

    Hypergraph must be burned in and have a known sampling gap.

    Useful for sampling from a burned-in hypergraph, loaded from a file.

    Parameters
    ----------
    E: EdgeShuffler
        EdgeShuffler instance to sample from.

    Returns
    -------
    list
        List of sampled hypergraphs.

    Raises
    ------
    RuntimeError
        If the hypergraph is not burned in or has an unknown sampling gap.
    """
    if not E.burned_in:
        raise RuntimeError("Hypergraph must be burned in before sampling.")
    if E.gap <= 0:
        raise RuntimeError("Unknown sampling gap.")
    if E.online:
        E.online = False
        warnings.warn("Hypergraph is online, going offline for sampling.")

    H_list = []
    for _n in range(n):
        for _g in range(E.gap):
            E.shuffle()
        H_list.append(E.H.copy())
    return H_list


def sampling_gap_heuristic(E: EdgeShuffler) -> int:
    """Use heuristics to determine the sampling gap.

    Parameters
    ----------
    E: EdgeShuffler
        EdgeShuffler instance to calculate heuristics on.

    Returns
    -------
    int
        Estimated sampling gap.
        If heuristic fails, returns 0.
    """
    # TODO: implement heuristics
    print(E.online)
    logger.info("Heuristics failed, returning 0.")
    return 0


def burn_in(E: EdgeShuffler, guess_gap=0, max_iter=1000):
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

    Raises
    ------
    UserWarning
        If the burn-in process fails to converge after `max_iter` iterations.
        If the sampling gap is unknown and a guess is not provided.
    """
    if not E.online:
        logger.debug("Hypergraph is offline, making online.")
        E.make_online()

    if guess_gap > 0:
        gap = guess_gap
    elif E.gap > 0:
        gap = E.gap
    else:
        warnings.warn("Sampling gap is unknown. Guessing 1000.")
        gap = 1000

    logger.info(
        "Burning in hypergraph with sampling_gap %d and max_iter %d.",
        gap,
        max_iter,
    )

    for _ in range(max_iter):
        test_rho = np.zeros(gap)
        for i in range(gap):
            E.shuffle()
            test_rho[i] = E.degree_assortativity()

        result = DFGLS(test_rho, trend="c", lags=0)
        pvalue = result.pvalue
        del result
        if pvalue < 0.05:  # Reject non-stationarity
            E.burned_in = True
            return

    # warn user that max_iter was reached
    warnings.warn(
        "Burn-in did not converge. Consider increasing guess_gap or max_iter."
    )
