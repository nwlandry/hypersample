from collections import Counter, defaultdict
from itertools import chain, permutations

import numpy as np
import xgi
from scipy.stats import norm

chaini = chain.from_iterable


def auto_correlate(sequence: list[float], lag: int) -> float:
    """Compute auto-correlation of a sequence at a given lag.

    Parameters
    ----------
    sequence : list
        Sequence of values
    lag : int
        Lag at which to compute auto-correlation

    Returns
    -------
    auto_corr : float
        Auto-correlation at lag

    Reference
    ---------
    https://en.wikipedia.org/wiki/Autocorrelation#Estimation

    Example
    -------
    >>> sequence = [1, 2, 3, 4, 5]
    >>> auto_correlate(sequence, lag=1)
    0.4
    """
    # 1 <= lag <= len(sequence) - 1
    if lag < 1 or lag > len(sequence) - 1:
        raise ValueError("Lag must be between 1 and len(sequence) - 1")

    # compute mean
    s = np.array(sequence)
    mean = np.mean(s)
    var = np.var(s)

    # compute auto-correlation
    auto_corr = np.sum((s[:-lag] - mean) * (s[lag:] - mean))

    # compute auto-correlation at lag 0
    auto_corr_0 = var * len(sequence)

    return auto_corr / auto_corr_0


def auto_correlation_test(sequence: list[float], lag=1, threshold=0.05) -> bool:
    """Test if auto-correlation at a given lag is significant.

    Parameters
    ----------
    sequence : list
        Sequence of values
    lag : int
        Lag at which to compute auto-correlation
    threshold : float
        Threshold for significance

    Returns
    -------
    bool
        True if auto-correlation is significant, False otherwise

    Reference
    ---------
    TODO: add reference

    Example
    -------
    >>> sequence = [1, 2, 3, 4, 5]
    >>> auto_correlation_test(sequence, lag=1)
    True
    """
    t = len(sequence)
    auto_corr = auto_correlate(sequence, lag)
    center = -(t - lag) / (t * (t - 1))
    var = (
        (t**4)
        - (lag + 3) * (t**3)
        + 3 * lag * (t**2)
        + 2 * lag * (lag + 1) * t
        - 4 * (lag**2)
    ) / ((t + 1) * (t**2) * ((t - 1) ** 2))

    std_corr = (auto_corr - center) / np.sqrt(var)

    z_critical = norm.ppf(1 - threshold)
    return std_corr > z_critical


def assortativity(edges):
    k = degrees(edges)

    first_value = next(iter(edges.values()))
    if isinstance(first_value, Counter):
        k1k2 = [
            [k[n1], k[n2]]
            for e in edges
            for n1, n2 in permutations(
                list(chaini([i] * d for i, d in edges[e].items())), 2
            )
            if n1 != n2 and len(edges[e]) > 1
            # permutations is so that k1 and k2 have the same variance
        ]
    else:
        k1k2 = [
            [k[n1], k[n2]]
            for e in edges
            for n1, n2 in permutations(edges[e], 2)
            if n1 != n2 and len(edges[e]) > 1
            # permutations is so that k1 and k2 have the same variance
        ]
    rho = np.corrcoef(np.array(k1k2).T)[0, 1]
    if np.isnan(rho):
        return 0
    return rho


def degrees(edges):
    k = defaultdict(lambda: 0)
    for e in edges.values():
        if isinstance(e, Counter):
            for i, d in e.items():
                k[i] += d
        else:
            for i in e:
                k[i] += 1
    return k


def gale_ryser(k1, k2):
    a = np.sort(k1)[::-1]
    b = np.sort(k2)

    m = len(a)
    for k in range(m):
        if a[: k + 1].sum() > (b * (b < k + 1)).sum() + (k + 1) * (b >= k + 1).sum():
            return False
    return True
