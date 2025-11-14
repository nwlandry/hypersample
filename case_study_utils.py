import numpy as np 
from scipy.special import loggamma



def discrete_power_law_distribution(alpha, x_min=1, x_max=1000):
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
    p (1d ndarray): Probability distribution.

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
    

   
