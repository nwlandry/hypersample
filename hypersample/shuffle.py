import math
import random
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, permutations

import numpy as np
import xgi
from arch.unitroot import DFGLS

from . import utilities

__all__ = [
    "sample",
    "sampling_gap",
    "burn_in",
]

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
    def __init__(self, H=None):
        if H:
            self.degree = k = H.degree()
            edges = H.edges.members(dtype=dict)

            edge_degrees = [
                k[n]
                for e in H.edges
                for ids in combinations(edges[e], 2)
                if ids[0] != ids[1]
                for n in ids
            ]
            self.mean_degree = k1 = np.mean(edge_degrees)

            k1k2 = [
                (k[n1] - k1) * (k[n2] - k1)
                for e in H.edges
                for n1, n2 in combinations(edges[e], 2)
                if n1 != n2
            ]
            self.numerator = np.mean(k1k2).item()
            self.denominator = np.var(edge_degrees).item()
            self.num_pairs = len(k1k2)
        else:
            self.degree = 0
            self.mean_degree = 0
            self.numerator = 0
            self.denominator = 0
            self.num_pairs = 0
    
    def get(self):
        return self.numerator/self.denominator
    
    def update_numerator(self, a, e1new, e2new, e1, e2):
        """Sets the delta numerator for the hypergraph.

        Call this to update `self.a.num`, the new numerator for degree assortativity.

        Parameters
        ----------
        e1, e2 : list
            List of nodes that have been shuffled.
        e1new, e2new : list
            List of nodes that have been shuffled to.
        """

        k1k2_e1 = np.sum(
            [
                (self.degree[n1] - self.mean_degree) * (self.degree[n2] - self.mean_degree)
                for n1, n2 in combinations(e1, 2)
            ]
        )
        k1k2_e2 = np.sum(
            [
                (self.degree[n1] - self.mean_degree) * (self.degree[n2] - self.mean_degree)
                for n1, n2 in combinations(e2, 2)
            ]
        )
        k1k2_e1new = np.sum(
            [
                (self.degree[n1] - self.mean_degree) * (self.degree[n2] - self.mean_degree)
                for n1, n2 in combinations(e1new, 2)
            ]
        )
        k1k2_e2new = np.sum(
            [
                (self.degree[n1] - self.mean_degree) * (self.degree[n2] - self.mean_degree)
                for n1, n2 in combinations(e2new, 2)
            ]
        )
        self.numerator += ((k1k2_e1new + k1k2_e2new) - (k1k2_e1 + k1k2_e2)) / self.num_pairs


# def sample(H, nsamples=1, burn_in_steps=None, gap=None):
#     """Main function to sample random hypergraphs.

#     The function takes the following steps:
#     1. Attempt to estimate the sampling gap using heuristics.
#     2. Estimate the sampling gap using `gap_algo`. This is usually `get_sampling_gap`.
#     3. Burn-in the hypergraph if this has not been done already.
#     4. Sample the hypergraph `n` times.
#     5. Return the list of sampled hypergraphs.

#     Parameters
#     ----------
#     E: EdgeShuffler
#         EdgeShuffler instance containing hypergraph to sample from.
#     gap : int
#         Number of edge shuffles to perform between each sample.
#     n : int, optional
#         Number of samples to generate.
#     shuffle_once : bool, optional
#         If True, shuffle edges once and iterate through them.
#         If False, randomly sample two edges to shuffle every time.
#     gap_algo : callable, optional
#         Function to use to estimate the sampling gap.
#         Use a lambda over `get_sampling_gap` to pass arguments.
#         Example: `lambda E: get_sampling_gap(E, burn_in=1000, T=500, C=10, u=1, lag=1, alpha=0.05)`

#     Returns
#     -------
#     list
#         List of sampled hypergraphs.

#     Raises
#     ------
#     ValueError
#         If the sampling gap provided is negative.

#     RuntimeError
#         If `gap_algo` fails to estimate the sampling gap (i.e. returns 0 or less).
#     """

#     if nsamples < 1:
#         raise ValueError("Number of samples must be positive.")
    
#     if burn_in_steps < 0:
#         raise ValueError("Number of burn-in steps must be non-negative.")
    
#     if gap < 0:
#         raise ValueError("Sampling gap must be non-negative.")

#     a = Assortativity()

#     if gap is None and nsamples > 1:
#         gap, gap_calculated = sampling_gap(H)
    
#     if not gap_calculated:
#         burn_in(H, burn_in_steps=burn_in_steps)

#     if nsamples == 1:
#         return H
    
#     H_list = []
#     for _n in range(nsamples):
#         for _g in range(gap):
#             _shuffle(H, a)

#         H_list.append(H.copy())
    
#     return H_list


# def _shuffle(H, a):
#     e_id1, e_id2 = random.sample(H.edges, 2)
#     e1 = list(H._edge[e_id1])
#     e2 = list(H._edge[e_id2])
#     H.random_edge_shuffle(e_id1, e_id2)
#     e1new = list(H._edge[e_id1])
#     e2new = list(H._edge[e_id2])


# def _process_chain(
#     chain: EdgeShuffler, eta: int, T: int, lag: int, alpha: float
# ) -> bool:
#     """Process a single chain for `get_sampling_gap`.

#     Parameters
#     ----------
#     chain : EdgeShuffler
#         EdgeShuffler instance.
#     eta : int
#         Current guess for the sampling gap.
#     T : int
#         Length of each independent chain.
#     lag : int
#         Lag for the auto-correlation test.
#     alpha : float
#         Significance level for the auto-correlation test.

#     Returns
#     -------
#     bool
#         Whether the chain has auto-correlation.
#     """
#     seq = []
#     # construct sequence S so that
#     # for 1 <= i <= T, S[i] = measure(x_(eta * (i - 1) + 1))
#     for _t in range(T):
#         for _e in range(eta):
#             chain.shuffle()
#         seq.append(chain.degree_assortativity())
#     # compute auto-correlation
#     return utilities.auto_correlation_test(seq, lag, alpha)


# def sampling_gap(
#     H,
#     T=500,
#     C=10,
#     u=1,
#     lag=1,
#     alpha=0.05,
#     delta=1,
#     parallel=True,
#     heuristic=True,
# ) -> int:
#     """Estimate the sampling gap for a given network.

#     Guesses the sampling gap in increments of the number of edges.
#     Executes multiple independent chains and tests for auto-correlation.
#     If less than `u` chains are found to have auto-correlation,
#     we consider the sampling gap to be sufficiently large.

#     Parameters
#     ----------
#     H : xgi.Hypergraph
#     T : int, optional
#         Length of each independent chain. By default, 500.
#     C : int, optional
#         Number of chains to run. By default, 10
#     u : int, optional
#         Maximum number of chains that can fail the auto-correlation test.
#     lag : int, optional
#         Lag for the auto-correlation test.
#     alpha : float, optional
#         Significance level for the auto-correlation test.
#     delta : int, optional
#         Increment for the sampling gap, in multiples of the number of edges.
#         Default is 1.
#     parallel : bool, optional
#         Whether to run chains in parallel using ProcessPoolExecutor.

#     Returns
#     -------
#     int
#         Estimated sampling gap.
#     """
#     num_edges = H.num_edges

#     if heuristic:
#         return 2 * num_edges
    
#     # TODO: refine this guess
#     eta = num_edges
#     d_eta = C
#     delta_eta = int(delta * num_edges)

#     # burn-in period
#     burn_in_guess = round(math.log(num_edges))
#     burn_in(H, burn_in_steps=burn_in_guess * num_edges)

#     while d_eta > u:
#         eta += delta_eta
#         chains = [E.copy() for _ in range(C)]
#         d_eta = 0
#         if parallel:
#             with ProcessPoolExecutor(C) as executor:
#                 results = executor.map(
#                     _process_chain,
#                     chains,
#                     [eta] * C,
#                     [T] * C,
#                     [lag] * C,
#                     [alpha] * C,
#                 )
#                 d_eta = sum(results)
#         else:
#             for chain in chains:
#                 if _process_chain(chain, eta, T, lag, alpha):
#                     d_eta += 1

#     return eta


# def burn_in(H, burn_in_steps=None, max_iter=1000):
#     """Burn-in a hypergraph.

#     Repeatedly shuffles its edges, collecting degree assortativity terms.
#     These terms are then tested for stationarity using the DFGLS test.
#     If the terms are stationary, the hypergraph is considered burned in.

#     See also: https://arch.readthedocs.io/en/latest/unitroot/generated/arch.unitroot.DFGLS.html

#     Parameters
#     ----------
#     E: EdgeShuffler
#         EdgeShuffler instance to burn-in.
#     guess_gap : int, optional
#         Guess for the sampling gap. Default is 0 (unknown).
#         Order of precedence: guess_gap > E.gap > 1000.
#     max_iter : int, optional
#         Maximum number of stationary tests to perform.

#     Raises
#     ------
#     UserWarning
#         If the burn-in process fails to converge after `max_iter` iterations.
#         If the sampling gap is unknown and a guess is not provided.
#     """

#     if burn_in_steps >= 0:
#         gap = burn_in_steps
#     else:
#         warnings.warn("Sampling gap is unknown. Guessing 1000.")
#         gap = 1000

#     for _ in range(max_iter):
#         test_rho = np.zeros(gap)
#         for i in range(gap):
#             H.random_edge(shuffle)
#             test_rho[i] = E.degree_assortativity()

#         result = DFGLS(test_rho, trend="c", lags=0)
#         pvalue = result.pvalue
#         del result
#         if pvalue < 0.05:  # Reject non-stationarity
#             E.burned_in = True
#             return

#     # warn user that max_iter was reached
#     warnings.warn(
#         "Burn-in did not converge. Consider increasing guess_gap or max_iter."
#     )
