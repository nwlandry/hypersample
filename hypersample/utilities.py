from collections import Counter, defaultdict
from itertools import chain, combinations, permutations
from typing import Dict, List, Union, Tuple, Optional, Any, Callable, Set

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
    """Class for calculating and tracking degree assortativity in a hypergraph.
    
    This class computes the degree assortativity coefficient for hypergraphs,
    defined as the Pearson correlation coefficient of the degrees at either ends
    of edges. It efficiently tracks the assortativity and provides methods to
    update it during edge shuffling operations.

    Attributes
    ----------
    _degree : Dict[int, int]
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

    def __init__(self, H: Optional[xgi.Hypergraph] = None) -> None:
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

    def get(self) -> float:
        """Get the assortativity coefficient.
        
        Returns
        -------
        float
            The assortativity coefficient, computed as the ratio of the numerator 
            to the denominator.
        """
        return self._numerator / self._denominator

    def update(self, e1new: List[int], e2new: List[int], e1: List[int], e2: List[int]) -> None:
        """Update assortativity metrics after edge shuffle.
        
        Parameters
        ----------
        e1new : List[int]
            First new edge after shuffling.
        e2new : List[int]
            Second new edge after shuffling.
        e1 : List[int]
            First edge before shuffling.
        e2 : List[int]
            Second edge before shuffling.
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

    def copy(self) -> 'Assortativity':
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


def auto_correlate(sequence: List[float], lag: int) -> float:
    """Compute auto-correlation of a sequence at a given lag.

    Parameters
    ----------
    sequence : List[float]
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


def auto_correlation_test(sequence: List[float], lag: int = 1, threshold: float = 0.05) -> bool:
    """Test if auto-correlation at a given lag is statistically significant.

    Parameters
    ----------
    sequence : List[float]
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


def assortativity(edges: Union[xgi.Hypergraph, Dict]) -> float:
    """Calculate degree assortativity coefficient for a hypergraph.
    
    Parameters
    ----------
    edges : Union[xgi.Hypergraph, Dict]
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
    
    # Return 0 if no valid pairs were found
    if not k1k2:
        return 0
    
    # Calculate Pearson correlation coefficient
    rho = np.corrcoef(np.array(k1k2).T)[0, 1].item()
    
    # Handle NaN results (can happen with constant degrees)
    if np.isnan(rho):
        return 0
    return rho


def degrees(edges: Dict) -> Dict[int, int]:
    """Calculate node degrees from a dictionary of edges.
    
    Parameters
    ----------
    edges : Dict
        Dictionary of edges where keys are edge IDs and values are lists of nodes
        or Counters of nodes (for weighted hypergraphs)
        
    Returns
    -------
    Dict[int, int]
        Dictionary mapping node IDs to their degrees
    """
    k = defaultdict(lambda: 0)
    first_value = list(edges.values())[0]
    
    if isinstance(first_value, Counter):
        # Handle weighted hypergraphs
        for e in edges.values():
            for i, d in e.items():
                k[i] += d
    else:
        # Handle unweighted hypergraphs
        for e in edges.values():
            for i in e:
                k[i] += 1
    return k


def gale_ryser(k1: Union[xgi.Hypergraph, np.ndarray, List, Dict], 
               k2: Optional[Union[np.ndarray, List, Dict]] = None) -> bool:
    """Implement the Gale-Ryser theorem to test if degree sequences are graphical.
    
    Parameters
    ----------
    k1 : Union[xgi.Hypergraph, np.ndarray, List, Dict]
        Node degree sequence or a Hypergraph object
    k2 : Optional[Union[np.ndarray, List, Dict]], default=None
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
    if isinstance(k1, xgi.Hypergraph):
        k2 = k1.edges.size.asnumpy()
        k1 = k1.nodes.degree.asnumpy()

    a = to_array(k1, sorted=True)
    b = to_array(k2)

    # Check Gale-Ryser conditions
    m = len(a)
    for k in range(m):
        left_sum = a[: k + 1].sum()
        right_sum = (b * (b < k + 1)).sum() + (k + 1) * (b >= k + 1).sum()
        if left_sum > right_sum:
            return False
    return True


def to_array(x: Union[Dict, List, np.ndarray], 
             sorted: bool = False, 
             return_indices: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Convert various data structures to numpy arrays.
    
    Parameters
    ----------
    x : Union[Dict, List, np.ndarray]
        Input data structure to convert
    sorted : bool, default=False
        Whether to sort the array in descending order
    return_indices : bool, default=False
        Whether to return original indices along with values
        
    Returns
    -------
    Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]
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


def fix_degrees(k1: np.ndarray, k2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Adjust degree sequences to satisfy sum constraints for hypergraph construction.
    
    Parameters
    ----------
    k1 : np.ndarray
        Node degree sequence
    k2 : np.ndarray
        Edge size sequence
        
    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Adjusted node degree and edge size sequences
        
    Notes
    -----
    This function ensures that the sum of node degrees equals the sum of edge sizes,
    which is a necessary condition for forming a valid hypergraph.
    """
    # Fix the sums not matching one another
    diff = k1.sum() - k2.sum()
    
    if diff > 0:
        # Node degrees sum is larger - increase edge sizes
        while diff > 0:
            i = np.random.randint(0, len(k2))
            k2[i] += 1
            diff -= 1
    else:
        # Edge sizes sum is larger - increase node degrees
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


def power_law(n: int, minval: int, maxval: int, alpha: float, seed: Optional[int] = None) -> np.ndarray:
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
            np.exp(np.log(minval) + u * (np.log(maxval) - np.log(minval)))
        ).astype(int)
    else:
        # General case
        a = minval ** (1 + alpha)
        b = maxval ** (1 + alpha)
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
