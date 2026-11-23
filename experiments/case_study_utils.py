import warnings
from itertools import product

import numpy as np
from scipy.sparse.linalg import eigs
from scipy.special import loggamma
from xgi import Hypergraph
from xgi.linalg import adjacency_matrix

from hypersample import *


def discrete_power_law_distribution(alpha, x_min=5, x_max=1000):
    """
    Generate a discrete power-law distribution.

    Parameters:
    x_min (int): Minimum value of the distribution.
    x_max (int): Maximum value of the distribution.
    alpha (float): Power-law exponent.

    Returns:
    list: A list of values following the power-law distribution.

    # generated with copilot
    """
    x = np.arange(x_max + 1)
    probs = x ** (-alpha)
    probs[x < x_min] = probs[x_min]  # Set probabilities to zero for values below x_min
    probs[0] = 0
    probs /= probs.sum()  # Normalize to make it a probability distribution
    return probs


def poisson_distribution(lam, x_max=None, censor=True):
    """
    Generate a Poisson distribution.

    Parameters:
    lam (float): The rate parameter of the Poisson distribution.
    x_max (int): Maximum value of the distribution.

    Returns:
    list: A list of values following the Poisson distribution.
    """
    if not x_max:
        x_max = int(4 * lam)

    x = np.arange(0, x_max + 1)
    log_probs = -lam + x * np.log(lam) - loggamma(x + 1)
    probs = np.exp(log_probs)
    if censor:
        probs[0] = 0
    probs /= probs.sum()  # Normalize to make it a probability distribution
    return probs


def uniform_distribution(center=10, width=2):
    """
    Generate a uniform distribution.

    Parameters:
    center (float): Center of the uniform distribution.
    width (float): Width of the uniform distribution.

    Returns:
    list: A list of values following the uniform distribution.
    """
    x = np.arange(center - width, center + width + 1)
    probs = np.ones(len(x)) / len(x)  # Uniform distribution
    return probs


def mean(p):
    """
    Compute the mean of a probability distribution.

    Parameters:
    p (list): Probability distribution.

    Returns:
    float: Mean of the distribution.
    """
    return np.sum(np.arange(len(p)) * p)


def log_binned_histogram(d, interval=5, num_bins=20):
    hist, bins = np.histogram(d, bins=min(int(len(d) / interval), num_bins))
    bins = np.logspace(np.log10(bins[0]), np.log10(bins[-1]), len(bins))
    hist, bins = np.histogram(d, bins=bins)
    binwidths = bins[1:] - bins[:-1]
    hist = hist / binwidths
    p = hist / hist.sum()
    return bins[:-1], p


def KS_statistic(seq, p):
    """
    Compute the KS statistic for a sequence given a probability distribution.

    Parameters:
    seq (list): Sequence of observed values.
    p (list): Probability distribution.

    Returns:
    float: KS statistic.
    """

    observed, _ = np.histogram(seq, bins=np.arange(len(p) + 1))
    observed = observed / observed.sum()
    expected = p

    cdf_observed = np.cumsum(observed)
    cdf_expected = np.cumsum(expected)

    D = np.max(np.abs(cdf_observed - cdf_expected))

    return D


def TV_distance(seq, p):

    observed, _ = np.histogram(seq, bins=np.arange(len(p) + 1))
    observed = observed / observed.sum()
    expected = p

    cdf_observed = np.cumsum(observed)
    cdf_expected = np.cumsum(expected)

    D = np.abs(cdf_observed - cdf_expected).sum()
    return D


def rejection_sample_sequences(n_nodes, node_p, edge_p, max_attempts=int(1e3)):
    """
    assumes that first arg to edge_dist is the mean edge size, as in the Poisson
    """

    d = np.random.choice(np.arange(len(node_p)), n_nodes, p=node_p)  # sample

    m_edges = int(d.sum() / mean(edge_p))
    k = np.zeros(m_edges, dtype=int)

    # rejection sample from edge-size distribution until sums match or max attempts reached
    attempts = 0

    while k.sum() != d.sum() and attempts < max_attempts:
        k = np.random.choice(len(edge_p), m_edges, p=edge_p)
        attempts += 1

    if attempts < max_attempts:
        status = "ok"
    else:
        status = "rejection_sample_failed"

    return d, k, status


def expansion_eigenvalue(H):
    """Generates the expansion eigenvalue for a hypergraph, H.

    Generates the weighted clique projection and then calculates
    the largest eigenvalue of the adjacency matrix.

    Parameters
    ----------
    H : Hypergraph
        The hypergraph of interest

    Returns
    -------
    Numpy float
        The expansion eigenvalue.
    """
    M = adjacency_matrix(H, weighted=True)
    V, _ = eigs(M)
    return np.real(V).max()


def degree_size_correlation_matrix_from_distributions(p_degree, p_size):
    """This generates the degree correlation matrix, K, from degree/size distributions.

    Parameters
    ----------
    p_degree : Numpy array
        A PMF over the natural numbers for the degree distribution.
    p_size : Numpy array
        A PMF over the natural numbers for the size distribution

    Returns
    -------
    Numpy 2D array
        The degree correlation matrix.
    """
    s_max = len(p_size) - 1

    K = np.zeros((s_max, s_max))

    d1 = (p_degree * np.arange(len(p_degree))).sum()
    d2 = (p_degree * np.arange(len(p_degree)) ** 2).sum()
    s1 = (p_size * np.arange(len(p_size))).sum()

    for i, j in product(range(1, s_max), range(1, s_max)):
        # i and j are edge sizes
        # these are the probabilities that a random stub is attached to an edge of size i or j, respectively
        # The expected number of edges of size i that a node is connected to is the number of stubs the node has
        # times the probability of connecting to an edge of size i: stubs of size i/total stubs
        # stubs of size i = p_i * i * M /  sum p_i * i * M = p_i * i / sum p_i * i
        d1_i = d1 *  i * p_size[i] / s1
        d2_i = d2 * (i * p_size[i] / s1) ** 2
        d_ij = d2 * (i * p_size[i] / s1) * (j * p_size[j] / s1)

        # here, the term (beta*d1 - d2)/(beta - 1) appears as a correction from using a multi hypergeometric distribution to approximate the joint distribution of where the stubs of a random node are attached.
        if d1_i == 0 or np.isnan(d1_i):
            didj = 0
        else:
            if i == j:
                didj = d2_i / d1_i
            else:
                didj = d_ij / d1_i

        K[i, j] = (i - 1) * didj

    return K


def degree_size_correlation_matrix_from_hypergraph(H):
    """This function creates the degree correlation matrix from a hypergraph, H.

    The hypergraph can be any hypergraph, not just the configuration model.

    Parameters
    ----------
    H : Hypergraph
        The hypergraph

    Returns
    -------
    Numpy 2D array
        The degree correlation matrix.
    """
    order_degrees = hypergraph_to_order_degrees(H)
    max_order = max(order_degrees.keys())
    K = np.zeros((max_order + 1, max_order + 1))
    for i, j in product(range(1, max_order + 1), repeat=2):
        if i in order_degrees and j in order_degrees:
            d_i = order_degrees[i]
            d_j = order_degrees[j]
            if len(d_i) > 0 and len(d_j) > 0:
                didj = np.mean(d_i * d_j) / np.mean(d_i)
                K[i, j] = (i - 1) * didj
    return K


def hypergraph_to_order_degrees(H):
    """This function splits up the degrees of a hypergraph by order.

    The mth order degree is the number of edges of size m to which
    a node belongs.

    Parameters
    ----------
    H : Hypergraph
        The hypergraph

    Returns
    -------
    Numpy 2D array
        The keys are the sizes, and the values are 1D numpy arrays storing
        the degree of every node (even zeros).
    """
    order_degrees = {}
    for s in xgi.unique_edge_sizes(H):
        SH = xgi.subhypergraph(H, edges=H.edges.filterby("size", s), keep_isolates=True)
        order_degrees[s] = SH.nodes.degree.asnumpy()
    return order_degrees


def mean_field_configuration_model_expansion_eigenvalue(p_degree, p_size=None):
    """This function calculates the expansion eigenvalues from the K matrix.

    The K matrix is defined in Landry and Restrepo, Chaos 2022.

    If a Hypergraph is input, the degree correlations are calculated from data
    and if a pair of degree/size PMFs are input, the degree correlations are
    calculated assuming the relationships in the paper.

    Note that you can calculate the mean-field expansion eigenvalue for any
    hypergraph, not just a configuration model hypergraph.

    Parameters
    ----------
    p_degree : Numpy array or Hypergraph
        If a numpy array, treats it like a PMF over the natural numbers
        If a Hypergraph,
    p_size : Numpy array, optional
        If a numpy array, treats it like a PMF over the natural numbers,
        by default None

    Returns
    -------
    Numpy float
        The expansion eigenvalue.
    """
    if isinstance(p_degree, Hypergraph):
        M = degree_size_correlation_matrix_from_hypergraph(p_degree)
    elif (
        isinstance(p_degree, np.ndarray)
        and p_size is not None
        and isinstance(p_size, np.ndarray)
    ):
        M = degree_size_correlation_matrix_from_distributions(p_degree, p_size)
    else:
        raise Exception("Invalid input args!")

    v, _ = eigs(M)
    return np.real(v).max()


# new sampling: one is deterministically sampled with the quantile function with a fixed number of samples


def sample_quantile(p, size):
    cdf = np.cumsum(p)
    vals = np.arange(size) / size
    return np.searchsorted(cdf, vals)


def rejection_sample(num_samples, num_stubs, p, max_attempts=int(1e3)):
    """
    Sample from a distribution p until we get a sample with the desired sum.
    """

    # sum needs to have size equal to number of nodes
    # can we get this from num_stubs and p? No....
    attempts = 0
    while attempts < max_attempts:
        sample = np.random.choice(len(p), num_samples, p=p)
        if sample.sum() == num_stubs:
            return sample, "ok"
        attempts += 1
    return None, "rejection_sample_failed"


# theoretical mean degree and mean excess degree for distributions
def mean_excess_degree(d):
    """
    Compute the excess degree of a degree distribution.

    Parameters:
    d (list): Degree distribution.

    Returns:
    list: Excess degree distribution.
    """
    mean_degree = np.mean(d)
    second_moment = np.mean(d**2)
    if mean_degree == 0:
        return 0
    return (second_moment - mean_degree) / mean_degree


def theoretical_excess_degree(p):
    mean_degree = np.sum(np.arange(len(p)) * p)
    second_moment = np.sum(np.arange(len(p)) ** 2 * p)
    if mean_degree == 0:
        return 0
    return (second_moment - mean_degree) / mean_degree


def configuration_model_expansion_eigenvalue_sampler(d, k=None, num_samples=1):
    m_edges_realized = len(k)

    # heuristics for burn-in and sampling gap
    burn_in = 100 * m_edges_realized
    sampling_gap = 30 * m_edges_realized
    print(f"burn-in: {burn_in}, sampling gap: {sampling_gap}")
    Hlist = [hypergraph_configuration_model(
        d, k, nsamples=1, burnin_steps=burn_in, gap=sampling_gap
    )]
    
    eigs = np.zeros(num_samples)
    for i, H_ in enumerate(Hlist):    
        eigs[i] = expansion_eigenvalue(H_)
    return eigs



def chung_lu_model_expansion_eigenvalue_sampler(d, k=None, num_samples=1):
    if isinstance(d, xgi.Hypergraph):
        k = d.edges.size.asdict()
        d = d.nodes.degree.asdict()
    elif (
        isinstance(d, (list, dict, np.ndarray))
        and k is not None
        and isinstance(k, (list, dict, np.ndarray))
    ):
        d = d.copy()
        k = k.copy()
    else:
        raise TypeError("Invalid input arguments!")

    if isinstance(d, np.ndarray):
        d = {i: d[i] for i in range(len(d))}
    if isinstance(k, np.ndarray):
        k = {j: k[j] for j in range(len(k))}
    
    
    eigs = np.zeros(num_samples)
    for i in range(num_samples):
        H_ = xgi.generators.chung_lu_hypergraph(d, k)
        eigs[i] = expansion_eigenvalue(H_)
    return eigs
