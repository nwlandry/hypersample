import matplotlib.pyplot as plt
import numpy as np
import random
from scipy.special import zeta
import os 
from scipy.optimize import root_scalar
import time
from hypersample.utilities import match_degree_sums

# log-likelihoods for experiments

def poisson_ll(k, mu):
    """
    Poisson log-likelihood function.
    intentionally not vectorized for now
    """
    return k * np.log(mu) - mu - np.sum(np.log(np.arange(1, k + 1)))

def power_law_ll(k, gamma):
    """
    missing a constant term
    """
    return -gamma*np.log(k) - np.log(zeta(gamma, 1))

def find_edge_count(n_stubs, ll, k_max = int(1e4), **pars): 

    mean_edge_size = sum(k*np.exp(ll(k, **pars)) for k in range(1, k_max))

    m_edges = round(n_stubs / mean_edge_size)

    return m_edges

def kl_divergence(p_ll, q_ll, k_max = 100): 
    
    return sum(np.exp(p_ll(k))*(p_ll(k) - q_ll(k)) for k in range(1, k_max +1) if np.isfinite(p_ll(k)))[0]
    
def kl_of_sample(sample, q_ll, k_max = 100): 
    
    K, empirical_freqs = np.unique(sample, return_counts = True)
    
    empirical_dist = empirical_freqs / np.sum(empirical_freqs)

    p_ll = lambda k: np.log(empirical_dist[K == k]) if k in K else -np.inf

    return kl_divergence(p_ll, q_ll, k_max=k_max)


# main MCMC routine

def mcmc(n_stubs, m_edges, ll, n_steps = 1, return_initial = False, **pars): 
    """
    Markov Chain Monte Carlo sampling.
    """

    if n_stubs < m_edges: 
        raise ValueError("Not enough edges to allocate stubs.")
    
    x = [0]*m_edges
    for j in range(n_stubs): 
        x[j % m_edges] += 1
    
    if return_initial:
        initial = x.copy()
    
    initial_ll = sum(ll(xi, **pars) for xi in x)
    for _ in range(n_steps):
        
        # proposal
        # pick a an index i 
        i = random.randint(0, m_edges - 1)
        
        if x[i] == 1: 
            continue
        
        
        # next, check how many stubs are at that index and take a uniformly random number of them to move somewhere else
        
        to_move = random.randint(1, x[i]-1)
        
        if to_move == 0: 
            continue         
        
        # get a new index distinct from i
        # probably could make this a bit more efficient using a replace=False sampling function
        j = i
        while j == i:
            j = random.randint(0, m_edges - 1)
        
        current_ll = ll(x[i], **pars) + ll(x[j], **pars)
        new_ll     = ll(x[i] - to_move, **pars) + ll(x[j] + to_move, **pars)
            
        # now we have a proposal to move `to_move` stubs from index i to index j
        
        if (np.log(np.random.rand()) < new_ll - current_ll) and np.isfinite(new_ll):

            x[i] -= to_move
            x[j] += to_move
            

    
    if return_initial:
        return x, initial
    else:
        return x    

#--------
# comparison methods 
#--------

# poisson




if __name__ == "__main__":
    
    n_stubs = 1000
    n_steps = 10000
    os.makedirs('figures/mcmc-experiments', exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize = (10, 5))
    
    
    # poisson   
    mu = 10
    m_edges = find_edge_count(n_stubs,  ll=poisson_ll, mu = mu)
    
    begin = time.time()
    
    sample, initial = mcmc(
        n_stubs=n_stubs,
        m_edges = m_edges, 
        ll=poisson_ll,
        n_steps = n_steps,
        return_initial=True,
        mu=mu
        )

    end = time.time()
    
    
    K, sample_empirical_dist = np.unique(sample, return_counts = True)
    sample_empirical_dist = sample_empirical_dist / np.sum(sample_empirical_dist)
    
    ax[0].scatter(K, sample_empirical_dist, label = "Sampled", color = "firebrick")
    
    k_range = np.arange(1, max(K+1))
    p_theory = [np.exp(poisson_ll(k, mu)) for k in k_range]

    ax[0].plot(k_range, p_theory, label = "Expected", color = "black")

    # ax[0].hist(initial, bins=max(sample) - min(sample), density=True, alpha = 0.5, label='Initial')
    ax[0].set_xlabel('Number of stubs')
    ax[0].set_ylabel('Density')
    ax[0].legend()
    


    ax[0].set_title(f'Poisson({mu:.2f})\n{n_stubs} stubs and {m_edges} edges\nInitial d_kl = {kl_of_sample(initial, lambda k: poisson_ll(k, mu)):.2f} \nFinal d_kl = {kl_of_sample(sample, lambda k: poisson_ll(k, mu)):.2f}\nCompleted {n_steps} steps in {end - begin:.2f} seconds')

    # power law

    gamma = 2.5
    m_edges = find_edge_count(n_stubs,  ll=power_law_ll, gamma=gamma)
    
    begin = time.time()
    
    sample, initial = mcmc(
        n_stubs=n_stubs,
        m_edges=m_edges,
        ll=power_law_ll,
        n_steps=n_steps,
        return_initial=True,
        gamma=gamma
    )
    
    end = time.time()


    K, sample_empirical_dist = np.unique(sample, return_counts = True)
    sample_empirical_dist = sample_empirical_dist / np.sum(sample_empirical_dist)
    
    ax[1].scatter(K, sample_empirical_dist, label = "Sampled", color = "firebrick")
    
    k_range = np.arange(1, max(K+1))
    p_theory = [np.exp(power_law_ll(k, gamma)) for k in k_range]

    ax[1].plot(k_range, p_theory, label = "Expected", color = "black")
    
    ax[1].semilogy()
    
    ax[1].set_xlabel('Number of stubs')
    ax[1].set_ylabel('Density')
    ax[1].legend()
    ax[1].set_title(f'PowerLaw({gamma:.2f})\n{n_stubs} stubs and {m_edges} edges\nInitial d_kl = {kl_of_sample(initial, lambda k: power_law_ll(k, gamma)):.2f} \nFinal d_kl = {kl_of_sample(sample, lambda k: power_law_ll(k, gamma)):.2f}\nCompleted {n_steps} steps in {end - begin:.2f} seconds')
    
    plt.tight_layout()
    
    plt.savefig('figures/mcmc-experiments/both.png')