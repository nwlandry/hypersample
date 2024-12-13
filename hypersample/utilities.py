from collections import Counter, defaultdict
from itertools import chain, combinations, permutations

import numpy as np
import xgi
from scipy.stats import norm

chaini = chain.from_iterable

__all__ = [
    "Assortativity",
    "auto_correlate",
    "auto_correlation_test",
    "gale_ryser",
    "to_array",
    "fix_degrees",
    "assortativity",
    "power_law",
    "mean_power_law",
    "to_imshow_orientation",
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
            self._degree = k = H.degree()
            edges = H.edges.members(dtype=dict)

            edge_degrees = [
                k[n]
                for e in H.edges
                for ids in combinations(edges[e], 2)
                if ids[0] != ids[1]
                for n in ids
            ]
            self._mean_degree = k1 = np.mean(edge_degrees)

            k1k2 = [
                (k[n1] - k1) * (k[n2] - k1)
                for e in H.edges
                for n1, n2 in combinations(edges[e], 2)
                if n1 != n2
            ]
            self._numerator = np.mean(k1k2).item()
            self._denominator = np.var(edge_degrees).item()
            self._num_pairs = len(k1k2)
        else:
            self._degree = {}
            self._mean_degree = 0
            self._numerator = 0
            self._denominator = 0
            self._num_pairs = 0

    def get(self):
        return self._numerator / self._denominator

    def update(self, e1new, e2new, e1, e2):
        """Sets the delta numerator for the hypergraph.

        Call this to update `self.a.num`, the new numerator for degree assortativity.

        Parameters
        ----------
        e1, e2 : list
            List of nodes that have been shuffled.
        e1new, e2new : list
            List of nodes that have been shuffled to.
        """
        k1 = self._mean_degree
        k = self._degree
        k1k2_e1 = np.sum(
            [(k[n1] - k1) * (k[n2] - k1) for n1, n2 in combinations(e1, 2)]
        ).item()
        k1k2_e2 = np.sum(
            [(k[n1] - k1) * (k[n2] - k1) for n1, n2 in combinations(e2, 2)]
        ).item()
        k1k2_e1new = np.sum(
            [(k[n1] - k1) * (k[n2] - k1) for n1, n2 in combinations(e1new, 2)]
        ).item()
        k1k2_e2new = np.sum(
            [(k[n1] - k1) * (k[n2] - k1) for n1, n2 in combinations(e2new, 2)]
        ).item()
        self._numerator += (
            (k1k2_e1new + k1k2_e2new) - (k1k2_e1 + k1k2_e2)
        ) / self._num_pairs

    def copy(self):
        cp = self.__class__()
        cp._degree = dict(self._degree)
        cp._mean_degree = self._mean_degree
        cp._numerator = self._numerator
        cp._denominator = self._denominator
        cp._num_pairs = self._num_pairs
        return cp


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

    return (auto_corr / auto_corr_0).item()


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
    if isinstance(edges, xgi.Hypergraph):
        edges = edges.edges.members(dtype=dict)
    k = degrees(edges)

    first_value = list(edges.values())[0]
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
    rho = np.corrcoef(np.array(k1k2).T)[0, 1].item()
    if np.isnan(rho):
        return 0
    return rho


def degrees(edges):
    k = defaultdict(lambda: 0)
    first_value = list(edges.values())[0]
    if isinstance(first_value, Counter):
        for e in edges.values():
            for i, d in e.items():
                k[i] += d
    else:
        for e in edges.values():
            for i in e:
                k[i] += 1
    return k


def gale_ryser(k1, k2=None):
    if isinstance(k1, xgi.Hypergraph):
        k2 = k1.edges.size.asnumpy()
        k1 = k1.nodes.degree.asnumpy()

    a = to_array(k1, sorted=True)
    b = to_array(k2)

    m = len(a)
    for k in range(m):
        if a[: k + 1].sum() > (b * (b < k + 1)).sum() + (k + 1) * (b >= k + 1).sum():
            return False
    return True


def to_array(x, sorted=False, return_indices=False):
    if isinstance(x, dict):
        a = np.array(list(x.values()))
        idx = np.array(list(x))
    elif isinstance(x, (list, np.ndarray)):
        a = np.array(x)
        idx = np.arange(a.shape[0], dtype=int)
    else:
        raise Exception("Invalid sequence type!")

    if sorted:
        sorted_idx = np.argsort(a)[::-1]
        idx = idx[sorted_idx]
        a = a[sorted_idx]

    if return_indices:
        return idx, a
    else:
        return a


def fix_degrees(k1, k2):
    # fix the sums not matching one another
    diff = k1.sum() - k2.sum()
    if diff > 0:
        while diff > 0:
            i = np.random.randint(0, len(k2))
            k2[i] += 1
            diff -= 1
    else:
        while diff < 0:
            i = np.random.randint(0, len(k1))
            k1[i] += 1
            diff += 1

    # a = k1
    # b = k2
    # import random
    # for k in range(n):
    #     sum1 = a[: k + 1].sum()
    #     sum2 = (b * (b < k + 1)).sum() + (k + 1) * (b >= k + 1).sum()

    #     while sum1 > sum2:
    #         ids1 = np.where(b < k + 1)
    #         ids2 = np.where(b >= k + 1)
    #         # if
    #         i = random.choice(ids1)
    #         j = random.choices(ids2)
    #         b[i] += 1
    #         b[j] -= 1
    #         sum2 = (b * (b < k + 1)).sum() + (k + 1) * (b >= k + 1).sum()
    #         print(sum1, sum2)
    #     print(k)
    return k1, k2


def power_law(n, minval, maxval, alpha, seed=None):
    """
    Generates a power law distribution of random integers.

    Parameters
    ----------
    n : int
        The number of random integers to generate.
    minval : int
        The minimum value of the random integers.
    maxval : int
        The maximum value of the random integers.
    alpha : float
        The exponent of the power law distribution.
    seed : int, optional
        The seed value for the random number generator.

    Returns
    -------
    numpy.ndarray
        An array of random integers following a power law distribution.

    """
    if seed is not None:
        np.random.seed(seed)
    u = np.random.random(n)

    if alpha == -1:
        return np.round(
            np.exp(np.log(minval) + u * (np.log(maxval) - np.log(minval)))
        ).astype(int)
    else:
        a = minval ** (1 + alpha)
        b = maxval ** (1 + alpha)
        return np.round((a + u * (b - a)) ** (1 / (1 + alpha))).astype(int)


def mean_power_law(minval, maxval, alpha):
    """
    Calculates the mean of a power law distribution given the minimum value, maximum value, and alpha.

    Parameters:
    ----------
    minval : float
        The minimum value of the distribution.
    maxval : float
        The maximum value of the distribution.
    alpha : float
        The exponent of the power law distribution.

    Returns:
    -------
    float
        The mean of the power law distribution.
    """
    if alpha == -1:
        num = maxval - minval
        den = np.log(maxval) - np.log(minval)
        return num / den
    elif alpha == -2:
        num = np.log(maxval) - np.log(minval)
        den = 1 / minval - 1 / maxval
        return num / den
    else:
        num = (minval ** (2 + alpha) - maxval ** (2 + alpha)) / (-alpha - 2)
        den = (minval ** (1 + alpha) - maxval ** (1 + alpha)) / (-alpha - 1)
        return num / den


def to_imshow_orientation(A):
    """
    Transposes and flips the input array to match the orientation expected by the `imshow` function in matplotlib.

    Parameters:
        A : ndarray
            The input array.
    Returns:
        ndarray
            The transposed and flipped array.
    """
    return np.flipud(A.T)
