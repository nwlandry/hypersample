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
        Edge size sequence (not needed if k1 is a Hypergraph)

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
    """
    cribbed from a google AI summary
    worth checking a little extra
    """
    q = []
    max_part = np.max(p)

    for i in range(1, int(max_part + 1)):
        q.append(sum(1 for part in p if part >= i))

    return np.array(q)


def l1_distance(k1, k2):
    """
    utility for computing the number of stubs relocated between two edge-size sequences k1 and k2. Not guaranteed to agree with the number of edits required in the space of conjugate partitions, but correlated.
    """
    if len(k1) < len(k2):
        padded = np.zeros_like(k2)
        padded[: len(k1)] = k1
        k1 = padded

    elif len(k2) < len(k1):
        padded = np.zeros_like(k1)
        padded[: len(k2)] = k2
        k2 = padded

    return np.abs(k1 - k2).sum() / 2


def find_violation(d, k_, pick="min"):
    """
    find the index (in the conjugate partition k_)  corresponding to the first violation of the GR criterion between a degree sequence d and a conjugate partition k_.
    """
    d_sum = np.cumsum(d)
    k_sum = np.cumsum(k_)

    if len(d) <= len(k_):
        k_sum = k_sum[: len(d_sum)]
    else:
        d_sum = d_sum[: len(k_sum)]

    violations = np.argwhere(d_sum > k_sum[: len(d_sum)])
    if np.size(violations) == 0:
        return False, -1

    if pick == "min":
        violation_loc = violations.min()
    elif pick == "max":
        violation_loc = violations.max()

    return True, violation_loc


def count_violations(d, k_):
    d_sum = np.cumsum(d)
    k_sum = np.cumsum(k_)

    if len(d) <= len(k_):
        k_sum = k_sum[: len(d_sum)]
    else:
        d_sum = d_sum[: len(k_sum)]

    violations_ix = np.argwhere(d_sum > k_sum[: len(d_sum)])
    violation_size = ((d_sum - k_sum[: len(d_sum)])[violations_ix]).sum()
    violation_count = len(violations_ix)
    return violation_size, violation_count


def unrealizability_score(d, k):
    """
    compute the unrealizability of the pair d and k as measured by the total number of violations of the GR criterion. Described in eq:unrealizability in main text.
    """
    d_sum = np.cumsum(d)
    k_ = conjugate_partition(k)
    k_sum = np.cumsum(k_)

    if len(d) <= len(k_):
        k_sum = k_sum[: len(d_sum)]
    else:
        d_sum = d_sum[: len(k_sum)]

    violations_ix = np.argwhere(d_sum > k_sum[: len(d_sum)])
    violation_size = ((d_sum - k_sum[: len(d_sum)])[violations_ix]).sum()
    return violation_size


def edit(k_, violation_loc):
    """
    edit the conjugate partition k_ to eliminate a violation of the GR criterion at index violation_loc.
    k_ is assumed sorted in decreasing order.

    The edit is performed by decrementing the final index of k_ (removing if decrementing reduces to 0) and incrementing the index at violation_loc.

    The resulting k_ is guaranteed to be closer in
    """
    k_[violation_loc] += 1
    k_[-1] -= 1
    if k_[-1] == 0:
        k_ = k_[:-1]
    k_ = -np.sort(-k_)

    return k_


def fix_gr(d, k, print_progress=False, **kwargs):
    """
    Given a degree sequence d and edge-size sequence k, compute a "fixed" version of k that satisfies the GR criterion jointly with d.

    CONJECTURE: the num_edits returned by this function is optimal, in the sense that there is no operation that makes fewer modifications to the conjugate partition and also returns a modified k that satisfies the GR criterion jointly with d.
    """

    k_ = conjugate_partition(k)

    num_edits = 0
    is_violation, violation_loc = find_violation(d, k_, **kwargs)

    if is_violation:
        k_edited_conjugate = k_.copy()
        while is_violation:
            if print_progress:
                violation_size, violation_count = count_violations(
                    d, k_edited_conjugate
                )
                print(
                    f"Current unrealizability = {violation_size} with {violation_count} distinct index violations"
                )
            is_violation, violation_loc = find_violation(
                d, k_edited_conjugate, **kwargs
            )
            num_edits += 1
            k_edited_conjugate = edit(k_edited_conjugate, violation_loc)

        m = len(k_)

        return conjugate_partition(k_edited_conjugate), num_edits

    else:
        return conjugate_partition(k_), 0
