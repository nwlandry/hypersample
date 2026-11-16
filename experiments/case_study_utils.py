import numpy as np 
from scipy.special import loggamma
from xgi.linalg import adjacency_matrix
from scipy.sparse.linalg import eigs
import warnings 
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


# def log_likelihood(seq, p, normalize = True):
#     """
#     Compute the log likelihood of a sequence given a probability distribution under an iid assumption.
#     """
#     LL = np.sum(np.log(p[seq]))
#     if normalize:
#         LL = LL / len(seq)
#     return LL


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
    """
    Nick says it's ok!!
    """
    M = adjacency_matrix(H, weighted = True)
    V, _ = eigs(M)
    return np.real(V).max()

def degree_size_correlation_matrix(H): 
    """
    unweighted version for now
    probably bugged
    bottom of Page 32 in Landry + Restrepo
    """
    n = len(H.nodes)
    edge_sizes = H.edges.size.unique()
    inverse_size_mapper = dict(zip(edge_sizes, range(len(edge_sizes))))
    
    KK = np.zeros((len(edge_sizes), len(edge_sizes)))
    k  = np.zeros(len(edge_sizes))
    for v in H.nodes: 
        all_edge_ids = H.nodes.memberships(v)
        neighbor_sizes = [len(H.edges.members(e)) for e in all_edge_ids]
        s, counts = np.unique(neighbor_sizes, return_counts = True)
        for i in range(len(s)): 
            k[inverse_size_mapper[s[i]]] += counts[i]
            for j in range(len(s)): 
                KK[inverse_size_mapper[s[i]],inverse_size_mapper[s[j]]] += counts[i]*counts[j]
    
    KK /= n
    k /= n
    
    # return k
    return ((edge_sizes - 1)/k)[:,None]*KK

def mean_field_uncorrelated_expansion_eigenvalue(H):
    M = degree_size_correlation_matrix(H)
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
    second_moment = np.sum(np.arange(len(p))**2 * p)
    if mean_degree == 0:
        return 0
    return (second_moment - mean_degree) / mean_degree
    
    
def configuration_model_expansion_eigenvalue_sampler(d, k=None, num_samples=1):
    m_edges_realized = len(k)

    # heuristics for burn-in and sampling gap
    burn_in = 100*m_edges_realized
    sampling_gap = 30*m_edges_realized
    print(f"burn-in: {burn_in}, sampling gap: {sampling_gap}")
    Hlist = hypergraph_configuration_model(d, k, nsamples=num_samples, burnin_steps=burn_in, gap=sampling_gap)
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
    
    eigs = np.zeros(num_samples)
    for i in range(num_samples):
        H_ = xgi.chung_lu_hypergraph(d, k)
        eigs[i] = expansion_eigenvalue(H_)
    return eigs
