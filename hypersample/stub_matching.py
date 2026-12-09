import random
from collections import Counter, defaultdict
from itertools import chain

import numpy as np
import xgi

from .realizability import gale_ryser
from .utilities import to_array

chaini = chain.from_iterable

__all__ = ["bipartite_havel_hakimi", "stub_matching"]


def bipartite_havel_hakimi(
    d: dict | list | np.ndarray, s: dict | list | np.ndarray
) -> xgi.Hypergraph:
    """The bipartite Havel-Hakimi algorithm

    Parameters
    ----------
    d : numpy array, dict, or list
        The degree sequence
    s : numpy array, dict, or list
        The edge-size sequence

    Returns
    -------
    xgi.Hypergraph
        The constructed hypergraph

    Raises
    ------
    Exception
        If the degree sums do not match.
    Exception
        If the sequence pair is not graphical
    """
    idx1, d = to_array(d, sorted=True, return_indices=True)
    idx2, s = to_array(s, sorted=True, return_indices=True)

    if not np.allclose(d.sum(), s.sum()):
        raise Exception("The sum of degrees and the sum of sizes must be equal!")
    if not gale_ryser(d, s):
        raise Exception(
            "Input degree and size sequences must satisfy the Gale-Ryser criterion!"
        )
    H = xgi.Hypergraph()

    nzi = np.nonzero(d)
    d = d[nzi]
    idx1 = idx1[nzi]

    for e_id, s in zip(idx2, s):
        d[:s] -= 1
        edge = set(idx1[:s].tolist())
        H.add_edge(edge, id=e_id.item())
        nzi = np.nonzero(
            d
        )  # maybe this can be faster since we only changed the first s entries
        d = d[nzi]
        idx1 = idx1[nzi]

        # sort in descending order
        sorted_idx = np.argsort(d)[::-1]
        idx1 = idx1[sorted_idx]
        d = d[sorted_idx]
    return H


def stub_matching(
    d: dict | list | np.ndarray, s: dict | list | np.ndarray
) -> dict[Counter]:
    """The stub-matching algorithm (Bollobás)

    Parameters
    ----------
    d : numpy array, list, or dict
        The degree sequence
    s : numpy array, list, or dict
        The edge size sequence

    Returns
    -------
    dict of Counters
        The dictionary mapping edge IDs to loopy (multi-)hyperedges
    """
    idx1, d = to_array(d, return_indices=True)
    idx2, s = to_array(s, return_indices=True)

    node_stubs = list(chaini([i] * d for i, d in zip(idx1, d)))
    edge_stubs = list(chaini([i] * d for i, d in zip(idx2, s)))

    # shuffle the lists
    random.shuffle(edge_stubs)

    edgedict = defaultdict(Counter)
    for n, e in zip(node_stubs, edge_stubs):
        edgedict[e][n] += 1

    return edgedict
