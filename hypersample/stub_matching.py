import random
from collections import Counter, defaultdict
from itertools import chain

import numpy as np
import xgi

chaini = chain.from_iterable

__all__ = ["smart_stub_matching", "stub_matching", "fixed_stub_matching"]


def smart_stub_matching(k1, k2):
    if isinstance(k1, (list, np.ndarray)):
        k1 = np.array(k1)
        idx1 = np.argsort(k1)[::-1]
    elif isinstance(k1, dict):
        k1 = np.array(list(k1.values()))
        idx1 = np.argsort(k1)[::-1]
    else:
        raise Exception("k1 must be a list, dict, or numpy array!")

    if isinstance(k2, (list, np.ndarray)):
        k2 = np.array(k2)
        idx2 = np.argsort(k2)[::-1]
    elif isinstance(k2, dict):
        k2 = np.array(list(k2.values()))
        idx2 = np.argsort(k2)[::-1]
    else:
        raise Exception("k2 must be a list, dict, or numpy array!")

    H = xgi.Hypergraph()

    k1 = k1[idx1]
    k2 = k2[idx2]

    nzi = np.nonzero(k1)
    k1 = k1[nzi]
    idx1 = idx1[nzi]

    for e_id, s in zip(idx2, k2):
        k1[:s] -= 1
        edge = set(idx1[:s].tolist())
        H.add_edge(edge, id=e_id.item())
        nzi = np.nonzero(
            k1
        )  # maybe this can be faster since we only changed the first s entries
        k1 = k1[nzi]
        idx1 = idx1[nzi]
    return H


def stub_matching(k1, k2):
    if isinstance(k1, (list, np.array)):
        node_stubs = list(chaini([i] * d for i, d in enumerate(k1)))
    elif isinstance(k1, dict):
        node_stubs = list(chaini([i] * d for i, d in k1.items()))
    else:
        raise Exception("k1 must be a list, dict, or numpy array!")

    if isinstance(k2, (list, np.array)):
        edge_stubs = list(chaini([i] * d for i, d in enumerate(k2)))
    elif isinstance(k2, dict):
        edge_stubs = list(chaini([i] * d for i, d in k2.items()))
    else:
        raise Exception("k2 must be a list, dict, or numpy array!")

    # shuffle the lists
    random.shuffle(edge_stubs)

    edgedict = defaultdict(Counter)
    for n, e in zip(node_stubs, edge_stubs):
        edgedict[e][n] += 1

    return edgedict


def is_loopy(e):
    idx, num = e.most_common(1)[0]
    return num > 1, idx


def loopy_nodes(e):
    return {idx for idx, count in e.items() if count > 1}


def get_loopy_edges(edgedict):
    return [edge for edge in edgedict if is_loopy(edgedict[edge])[0]]


def fix_loopy_node(n, e1, e2):
    """
    i, is the loopy one
    and contains at least one copy of node i
    e1 is the bad edge to be fixed
    e2 is assumed to not contain any copies of node i
    """
    # select random node
    n2 = random.choice(list(e2 - e1))
    e2[n2] -= 1
    e1[n2] += 1

    # decrement loop
    e1[n] -= 1
    e2[n] += 1
    return +e1, +e2


def fix_single_edge(e_id1, edgedict):
    e1 = edgedict[e_id1]
    # e1 is a Counter
    loopy, n = is_loopy(e1)
    while loopy:
        e2, e_id2 = select_second_edge(n, e1, edgedict)

        e1, e2 = fix_loopy_node(n, e1, e2)
        edgedict[e_id1] = e1
        edgedict[e_id2] = e2
        loopy, n = is_loopy(e1)


def select_second_edge(n, e1, edgedict):
    e_id2 = random.randrange(len(edgedict))
    e2 = edgedict[e_id2]

    while (n in e2) or (e1 >= e2):
        e_id2 = random.randrange(len(edgedict))
        e2 = edgedict[e_id2]

    return e2, e_id2


def fixed_stub_matching(k1, k2):
    edgedict = stub_matching(k1, k2)
    bad_edge_ids = get_loopy_edges(edgedict)
    for e_id1 in bad_edge_ids:
        fix_single_edge(e_id1, edgedict)
    return xgi.Hypergraph({i: set(e) for i, e in edgedict.items()}), edgedict
