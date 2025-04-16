import numpy as np

from .utilities import gale_ryser


def gale_ryser_edit_distance(d, k):
    if gale_ryser(d, k):
        return 0
    else:
        k_fixed, _ = fix_gr(d, k)
        return int(l1_distance(k, k_fixed))


def partition(k1):
    p = np.zeros(k1.max() + 1, dtype=int)
    for i, val in enumerate(k1):
        p[val] += 1

    return p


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

    if len(k1) < len(k2):
        padded = np.zeros_like(k2)
        padded[: len(k1)] = k1
        k1 = padded

    elif len(k2) < len(k1):
        padded = np.zeros_like(k1)
        padded[: len(k2)] = k2
        k2 = padded

    return np.abs(k1 - k2).sum() / 2


def check_violation(d, k_):
    d_sum = np.cumsum(d)
    k_sum = np.cumsum(k_)

    if len(d) <= len(k_):
        k_sum = k_sum[: len(d_sum)]
    else:
        d_sum = d_sum[: len(k_sum)]

    return np.any(d_sum > k_sum[: len(d_sum)])


def find_violation(d, k_):

    d_sum = np.cumsum(d)
    k_sum = np.cumsum(k_)

    if len(d) <= len(k_):
        k_sum = k_sum[: len(d_sum)]
    else:
        d_sum = d_sum[: len(k_sum)]

    violations = np.argwhere(d_sum > k_sum[: len(d_sum)])
    if np.size(violations) == 0:
        return False, -1
    return True, violations.min()


def edit(k_, violation_loc):
    k_[violation_loc] += 1
    k_[-1] -= 1
    if k_[-1] == 0:
        k_ = k_[:-1]
    k_ = -np.sort(-k_)

    return k_


def fix_gr(d, k):

    k_ = conjugate_partition(k)

    num_edits = 0
    is_violation, violation_loc = find_violation(d, k_)

    if is_violation:
        k_edited_conjugate = k_.copy()
        while is_violation:
            is_violation, violation_loc = find_violation(d, k_edited_conjugate)
            num_edits += 1
            k_edited_conjugate = edit(k_edited_conjugate, violation_loc)

        m = len(k_)

        return conjugate_partition(k_edited_conjugate), num_edits

    else:
        return conjugate_partition(k_), 0
