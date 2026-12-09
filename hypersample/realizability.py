import numpy as np
import xgi

from .utilities import to_array


def gale_ryser(
    d: xgi.Hypergraph | np.ndarray | list | dict,
    s: np.ndarray | list | dict | None = None,
) -> bool:
    """Implement the Gale-Ryser theorem to test if degree sequences are graphical.

    Parameters
    ----------
    d : xgi.Hypergraph | np.ndarray | list | dict
        Node degree sequence or a Hypergraph object
    s : np.ndarray | list | dict | None, default=None
        Edge size sequence (not needed if d is a Hypergraph)

    Returns
    -------
    bool
        True if the degree sequences can form a valid hypergraph, False otherwise

    Notes
    -----
    The Gale-Ryser theorem provides a necessary and sufficient condition for
    two sequences to be the degree sequence and edge size sequence of a bipartite graph.
    """
    if isinstance(d, xgi.Hypergraph):
        s = d.nodes.degree.asnumpy()
        d = d.edges.size.asnumpy()

    a = to_array(d, sorted=True)
    b = to_array(s)

    # Check Gale-Ryser conditions
    m = len(a)
    for k in range(m):
        left_sum = a[: k + 1].sum()
        right_sum = (b * (b < k + 1)).sum() + (k + 1) * (b >= k + 1).sum()
        if left_sum > right_sum:
            return False
    return True


def conjugate_partition(p):
    """Helper function for Gale-Ryser

    Parameters
    ----------
    p : numpy array or list
        A degree vector

    Returns
    -------
    numpy array
        A vector where each entry i counts the number of degrees satisfying k_i >= i
    """
    q = []
    max_part = np.max(p)

    for i in range(1, int(max_part + 1)):
        q.append(sum(1 for part in p if part >= i))

    return np.array(q)

    """
    """


def l1_distance(d: np.ndarray, s: np.ndarray) -> np.float64:
    """A helper function for Algorithm 1

    Computes the number of stubs relocated
    between two edge-size sequences d and s.
    Not guaranteed to agree with the number
    of edits required in the space of conjugate
    partitions, but correlated.

    Parameters
    ----------
    d : numpy array
        The degree sequence
    s : numpy array
        The edge size sequence

    Returns
    -------
    Numpy float
        The L1 distance between the two sequences
    """

    if len(d) < len(s):
        padded = np.zeros_like(s)
        padded[: len(d)] = d
        d = padded

    elif len(s) < len(d):
        padded = np.zeros_like(d)
        padded[: len(s)] = s
        s = padded

    return np.abs(d - s).sum() / 2


def find_violation(d, s_, pick="min"):
    """
    find the index (in the conjugate partition s_)  corresponding to the first violation of the GR criterion between a degree sequence d and a conjugate partition s_.
    """
    d_sum = np.cumsum(d)
    s_sum = np.cumsum(s_)

    if len(d) <= len(s_):
        s_sum = s_sum[: len(d_sum)]
    else:
        d_sum = d_sum[: len(s_sum)]

    violations = np.argwhere(d_sum > s_sum[: len(d_sum)])
    if np.size(violations) == 0:
        return False, -1

    if pick == "min":
        violation_loc = violations.min()
    elif pick == "max":
        violation_loc = violations.max()

    return True, violation_loc


def count_violations(d, s_):
    d_sum = np.cumsum(d)
    s_sum = np.cumsum(s_)

    if len(d) <= len(s_):
        s_sum = s_sum[: len(d_sum)]
    else:
        d_sum = d_sum[: len(s_sum)]

    violations_ix = np.argwhere(d_sum > s_sum[: len(d_sum)])
    violation_size = ((d_sum - s_sum[: len(d_sum)])[violations_ix]).sum()
    violation_count = len(violations_ix)
    return violation_size, violation_count


def unrealizability_score(d, k):
    """
    compute the unrealizability of the pair d and k as measured by the total number of violations of the GR criterion. Described in eq:unrealizability in main text.
    """
    d_sum = np.cumsum(d)
    s_ = conjugate_partition(k)
    s_sum = np.cumsum(s_)

    if len(d) <= len(s_):
        s_sum = s_sum[: len(d_sum)]
    else:
        d_sum = d_sum[: len(s_sum)]

    violations_ix = np.argwhere(d_sum > s_sum[: len(d_sum)])
    violation_size = ((d_sum - s_sum[: len(d_sum)])[violations_ix]).sum()
    return violation_size


def edit(s_, violation_loc):
    """
    edit the conjugate partition s_ to eliminate a violation of the GR criterion at index violation_loc.
    s_ is assumed sorted in decreasing order.

    The edit is performed by decrementing the final index of s_ (removing if decrementing reduces to 0) and incrementing the index at violation_loc.

    The resulting s_ is guaranteed to be closer in
    """
    s_[violation_loc] += 1
    s_[-1] -= 1
    if s_[-1] == 0:
        s_ = s_[:-1]
    s_ = -np.sort(-s_)

    return s_


def fix_gr(d, s, print_progress=False, **kwargs):
    """
    Given a degree sequence d and edge-size sequence s, compute a "fixed" version of s that satisfies the GR criterion jointly with d.

    CONJECTURE: the num_edits returned by this function is optimal, in the sense that there is no operation that makes fewer modifications to the conjugate partition and also returns a modified k that satisfies the GR criterion jointly with d.
    """

    s_ = conjugate_partition(s)

    num_edits = 0
    is_violation, violation_loc = find_violation(d, s_, **kwargs)

    if is_violation:
        s_edited_conjugate = s_.copy()
        while is_violation:
            if print_progress:
                violation_size, violation_count = count_violations(
                    d, s_edited_conjugate
                )
                print(
                    f"Current unrealizability = {violation_size} with {violation_count} distinct index violations"
                )
            is_violation, violation_loc = find_violation(
                d, s_edited_conjugate, **kwargs
            )
            num_edits += 1
            s_edited_conjugate = edit(s_edited_conjugate, violation_loc)

        m = len(s_)

        return conjugate_partition(s_edited_conjugate), num_edits

    else:
        return conjugate_partition(s_), 0
