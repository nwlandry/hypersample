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
    "to_array",
    "match_degree_sums",
    "assortativity",
    "power_law",
    "mean_power_law",
    "to_imshow_orientation",
    "compare_vector_to_distribution",
    "kl_divergence",
]


class Assortativity:
    """Class for calculating and tracking degree assortativity in a hypergraph.

    This class computes the degree assortativity coefficient for hypergraphs,
    defined as the Pearson correlation coefficient of the degrees at either ends
    of edges. It efficiently tracks the assortativity and provides methods to
    update it during edge shuffling operations.

    Attributes
    ----------
    _degree : dict[int, int]
        Dictionary mapping node IDs to their degrees.
    _mean_degree : float
        Mean degree across all node-edge connections.
    _numerator : float
        Numerator of the degree assortativity formula.
    _denominator : float
        Denominator of the degree assortativity formula.
    _num_pairs : int
        Number of node pairs considered in assortativity calculation.
    """

    def __init__(self, H: xgi.Hypergraph | None = None) -> None:
        """Initialize assortativity metrics for a hypergraph.

        Parameters
        ----------
        H : xgi.Hypergraph, optional
            Hypergraph for which to calculate assortativity metrics. If not provided,
            metrics will be initialized to default values.
        """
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
            self._mean_degree = d = np.mean(edge_degrees)

            k1k2 = [
                (k[n1] - d) * (k[n2] - d)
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

    def get(self) -> float:
        """Get the assortativity coefficient.

        Returns
        -------
        float
            The assortativity coefficient, computed as the ratio of the numerator
            to the denominator.
        """
        return self._numerator / self._denominator

    def update(
        self, e1new: list[int], e2new: list[int], e1: list[int], e2: list[int]
    ) -> None:
        """Update assortativity metrics after edge shuffle.

        Parameters
        ----------
        e1new : list[int]
            First new edge after shuffling.
        e2new : list[int]
            Second new edge after shuffling.
        e1 : list[int]
            First edge before shuffling.
        e2 : list[int]
            Second edge before shuffling.
        """
        d = self._mean_degree
        k = self._degree

        k1k2_e1 = np.sum(
            [(k[n1] - d) * (k[n2] - d) for n1, n2 in combinations(e1, 2)]
        ).item()
        k1k2_e2 = np.sum(
            [(k[n1] - d) * (k[n2] - d) for n1, n2 in combinations(e2, 2)]
        ).item()
        k1k2_e1new = np.sum(
            [(k[n1] - d) * (k[n2] - d) for n1, n2 in combinations(e1new, 2)]
        ).item()
        k1k2_e2new = np.sum(
            [(k[n1] - d) * (k[n2] - d) for n1, n2 in combinations(e2new, 2)]
        ).item()

        self._numerator += (
            (k1k2_e1new + k1k2_e2new) - (k1k2_e1 + k1k2_e2)
        ) / self._num_pairs

    def copy(self) -> "Assortativity":
        """Create a copy of this Assortativity object.

        Returns
        -------
        Assortativity
            A new Assortativity object with the same attributes as this one.
        """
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
    sequence : list[float]
        Sequence of numerical values
    lag : int
        Lag at which to compute auto-correlation

    Returns
    -------
    float
        Auto-correlation value at specified lag

    Raises
    ------
    ValueError
        If lag is not between 1 and len(sequence)-1

    Reference
    ---------
    https://en.wikipedia.org/wiki/Autocorrelation#Estimation

    Example
    -------
    >>> sequence = [1, 2, 3, 4, 5]
    >>> auto_correlate(sequence, lag=1)
    0.4
    """
    if lag < 1 or lag > len(sequence) - 1:
        raise ValueError("Lag must be between 1 and len(sequence) - 1")

    s = np.array(sequence)
    mean = np.mean(s)
    var = np.var(s)

    auto_corr = np.sum((s[:-lag] - mean) * (s[lag:] - mean))
    auto_corr_0 = var * len(sequence)

    return (auto_corr / auto_corr_0).item()


def auto_correlation_test(
    sequence: list[float], lag: int = 1, threshold: float = 0.05
) -> bool:
    """Test if auto-correlation at a given lag is statistically significant.

    Parameters
    ----------
    sequence : list[float]
        Sequence of numerical values
    lag : int, default=1
        Lag at which to compute auto-correlation
    threshold : float, default=0.05
        Statistical significance threshold (alpha level)

    Returns
    -------
    bool
        True if auto-correlation is significant, False otherwise

    Example
    -------
    >>> sequence = [1, 2, 3, 4, 5]
    >>> auto_correlation_test(sequence, lag=1)
    True
    """
    t = len(sequence)
    auto_corr = auto_correlate(sequence, lag)

    # Calculate expected center and variance under null hypothesis
    center = -(t - lag) / (t * (t - 1))
    var = (
        (t**4)
        - (lag + 3) * (t**3)
        + 3 * lag * (t**2)
        + 2 * lag * (lag + 1) * t
        - 4 * (lag**2)
    ) / ((t + 1) * (t**2) * ((t - 1) ** 2))

    # Calculate standardized correlation value
    std_corr = (auto_corr - center) / np.sqrt(var)

    # Compare with critical value from normal distribution
    z_critical = norm.ppf(1 - threshold)
    return std_corr > z_critical


def assortativity(edges: xgi.Hypergraph | dict) -> float:
    """Calculate degree assortativity coefficient for a hypergraph.

    Parameters
    ----------
    edges : xgi.Hypergraph | dict
        Either a Hypergraph object or a dictionary of edges

    Returns
    -------
    float
        The degree assortativity coefficient (Pearson correlation)

    Notes
    -----
    Assortativity measures the tendency of nodes to connect to other nodes with
    similar degrees. Values range from -1 (disassortative) to 1 (assortative).
    """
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
            # permutations is so that d and s have the same variance
        ]
    else:
        k1k2 = [
            [k[n1], k[n2]]
            for e in edges
            for n1, n2 in permutations(edges[e], 2)
            if n1 != n2 and len(edges[e]) > 1
            # permutations is so that d and s have the same variance
        ]

    # Return 0 if no valid pairs were found
    if not k1k2:
        return 0

    # Calculate Pearson correlation coefficient
    rho = np.corrcoef(np.array(k1k2).T)[0, 1].item()

    # Handle NaN results (can happen with constant degrees)
    if np.isnan(rho):
        return 0
    return rho


def degrees(edges: dict) -> dict[int, int]:
    """Calculate node degrees from a dictionary of edges.

    Parameters
    ----------
    edges : dict
        Dictionary of edges where keys are edge IDs and values are lists of nodes
        or Counters of nodes (for weighted hypergraphs)

    Returns
    -------
    dict[int, int]
        Dictionary mapping node IDs to their degrees
    """
    d = defaultdict(lambda: 0)
    first_value = list(edges.values())[0]

    if isinstance(first_value, Counter):
        # Handle weighted hypergraphs
        for e in edges.values():
            for i, deg in e.items():
                d[i] += deg
    else:
        # Handle unweighted hypergraphs
        for e in edges.values():
            for i in e:
                d[i] += 1
    return d


def to_array(
    x: dict | list | np.ndarray, sorted: bool = False, return_indices: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Convert various data structures to numpy arrays.

    Parameters
    ----------
    x : dict | list | np.ndarray
        Input data structure to convert
    sorted : bool, default=False
        Whether to sort the array in descending order
    return_indices : bool, default=False
        Whether to return original indices along with values

    Returns
    -------
    np.ndarray | tuple[np.ndarray, np.ndarray]
        Array of values and optionally indices

    Raises
    ------
    Exception
        If input data structure is not supported
    """
    if isinstance(x, dict):
        a = np.array(list(x.values()))
        idx = np.array(list(x))
    elif isinstance(x, (list, np.ndarray)):
        a = np.array(x)
        idx = np.arange(a.shape[0], dtype=int)
    else:
        raise Exception("Invalid sequence type!")

    if sorted:
        sorted_idx = np.argsort(a)[::-1]  # Descending order
        idx = idx[sorted_idx]
        a = a[sorted_idx]

    if return_indices:
        return idx, a
    else:
        return a


def match_degree_sums(
    d: np.ndarray, s: np.ndarray, fix_type: str = "uniform"
) -> tuple[np.ndarray, np.ndarray]:
    """Adjust degree sequences to satisfy sum constraints for hypergraph construction.

    Parameters
    ----------
    d : np.ndarray
        Node degree sequence
    s : np.ndarray
        Edge size sequence

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Adjusted node degree and edge size sequences

    Notes
    -----
    This function ensures that the sum of node degrees equals the sum of edge sizes,
    which is a necessary condition for forming a valid hypergraph.
    """

    N = len(d)
    M = len(s)
    # Fix the sums not matching one another
    deltaS = d.sum() - s.sum()

    if deltaS < 0:
        if fix_type == "uniform":
            idx = np.random.choice(np.arange(N), -deltaS)
        elif fix_type == "proportional":
            idx = np.random.choice(np.arange(N), -deltaS, p=d / d.sum())
        for i in idx:
            d[i] += 1
    elif deltaS > 0:
        if fix_type == "uniform":
            idx = np.random.choice(np.arange(M), deltaS)
        elif fix_type == "proportional":
            idx = np.random.choice(np.arange(M), deltaS, p=s / s.sum())
        for i in idx:
            s[i] += 1

    return d, s


def power_law(
    n: int, minval: int, maxval: int, alpha: float, seed: int | None = None
) -> np.ndarray:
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
        # Special case for alpha = -1 to avoid division by zero
        return np.round(
            np.exp(
                np.log(minval - 0.5) + u * (np.log(maxval + 0.5) - np.log(minval - 0.5))
            )
        ).astype(int)
    else:
        # General case
        a = (minval - 0.5) ** (1 + alpha)
        b = (maxval + 0.5) ** (1 + alpha)
        return np.round((a + u * (b - a)) ** (1 / (1 + alpha))).astype(int)


def mean_power_law(minval: float, maxval: float, alpha: float) -> float:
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
        # Special case for alpha = -1
        num = maxval - minval
        den = np.log(maxval) - np.log(minval)
        return num / den
    elif alpha == -2:
        # Special case for alpha = -2
        num = np.log(maxval) - np.log(minval)
        den = 1 / minval - 1 / maxval
        return num / den
    else:
        # General case
        num = (minval ** (2 + alpha) - maxval ** (2 + alpha)) / (-alpha - 2)
        den = (minval ** (1 + alpha) - maxval ** (1 + alpha)) / (-alpha - 1)
        return num / den


def to_imshow_orientation(A: np.ndarray) -> np.ndarray:
    """
    Transposes and flips the input array to match the orientation expected by the `imshow` function in matplotlib.

    Parameters
    ----------
    A : np.ndarray
        The input array.

    Returns
    -------
    np.ndarray
        The transposed and flipped array.
    """
    return np.flipud(A.T)


def compare_vector_to_distribution(val, dist, x, epsilon=1e-16):
    p = dict(zip(x, dist.pmf(x)))

    vals, counts = np.unique(val, return_counts=True)
    p_data = dict(zip(vals, counts / counts.sum()))

    return kl_divergence(p_data, p, epsilon=epsilon)


def kl_divergence(p, q, epsilon=1e-16):
    kl_div = 0
    for v in q:
        if v in p and q[v] != 0 and p[v] != 0:
            kl_div += p[v] * np.log(p[v] / (q[v] + epsilon))
    return kl_div
