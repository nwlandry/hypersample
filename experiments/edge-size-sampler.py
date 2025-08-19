import matplotlib.pyplot as plt
import numpy as np
import random
from scipy.special import zeta
import os 
from scipy.optimize import root_scalar
import time
from hypersample.utilities import match_degree_sums

# log-likelihoods for experiments

def sample_from_ll(ll, num_samples, k_max = 10000, **pars):
    samples = np.zeros(num_samples, dtype=int)
    p = np.array([np.exp(ll(k, **pars)) for k in range(1, k_max + 1)])
    p /= p.sum()  # Normalize to get probabilities
    for i in range(num_samples):
        samples[i] = np.random.choice(range(1, k_max + 1), p=p)
    return samples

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

def scatter_empirical_dist(d, ax, **scatter_kwargs):
    K, empirical_freqs = np.unique(d, return_counts=True)
    empirical_freqs = empirical_freqs / np.sum(empirical_freqs)
    ax.scatter(K, empirical_freqs, **scatter_kwargs)


# new experiment runtime
if __name__ == "__main__":

    # parameters
    n_nodes = 1000
    mu_d = 10        # poisson node parameter
    mu_k = 5         # poisson edge parameter
    gamma_d = 2.0    # power law node parameter
    gamma_k = 3.0    # power law edge parameter

    fig, ax = plt.subplots(2, 4, figsize = (10, 6))
    
    ax[0,0].set(title = "Poisson x Poisson")
    ax[0,1].set(title = "Poisson x Power Law")
    ax[0,2].set(title = "Power Law x Poisson")
    ax[0,3].set(title = "Power Law x Power Law")
    
    ax[0,0].set(ylabel = "Node Degree\nDistribution")
    ax[1,0].set(ylabel = "Edge Size\nDistribution")
        
    d1 = sample_from_ll(poisson_ll, num_samples = n_nodes, mu=mu_d)
    d2 = sample_from_ll(power_law_ll, num_samples = n_nodes, gamma=gamma_d)
    
    # for the comparison methods, we need to generate un-fixed samples with the correct number of stubs in expectation, which means we need the right number of edges. 
    
    m_edges_1 = find_edge_count(
        n_stubs = d1.sum(), 
        ll = poisson_ll,
        mu = mu_k
        )
    
    m_edges_2 = find_edge_count(
        n_stubs = d1.sum(), 
        ll = power_law_ll,
        gamma = gamma_k
        )
    
    m_edges_3 = find_edge_count(
        n_stubs = d2.sum(),
        ll = poisson_ll,
        mu = mu_k
    )
    
    m_edges_4 = find_edge_count(
        n_stubs = d2.sum(),
        ll = power_law_ll,
        gamma = gamma_k
    )
    
    k1 = sample_from_ll(poisson_ll, num_samples = m_edges_1, mu = mu_k)
    k2 = sample_from_ll(power_law_ll, num_samples = m_edges_2, gamma = gamma_k)

    k3 = sample_from_ll(poisson_ll, num_samples = m_edges_3, mu = mu_k)
    k4 = sample_from_ll(power_law_ll, num_samples = m_edges_4, gamma = gamma_k)
    
    def plot_theory(ax, theory_ll, **ll_kwargs): 
        k_range = np.arange(1, ax.get_xlim()[1])
        p_theory = [np.exp(theory_ll(k, **ll_kwargs)) for k in k_range]

        ax.plot(k_range, p_theory, label = "Expected", color = "black")
    
    def plot_experiment(d, k, col, node_ll, edge_ll, ll_kwarg_dict): 
        d_, k_ = match_degree_sums(d, k, fix_type = "uniform")
        scatter_empirical_dist(d, ax[0,col], color = "firebrick", label = "original", facecolor = "white", alpha = 0.5)
        scatter_empirical_dist(d_, ax[0,col], color = "black", label = "fixed", facecolor = "white", alpha = 0.5)
        node_pars = ll_kwarg_dict["node"]
        
        d_kl = kl_of_sample(d_, lambda k: node_ll(k, **node_pars))
        ax[0,col].set(title = f"{ax[0,col].get_title()} \n d_kl = {d_kl:.3f}")

        plot_theory(ax[0, col], node_ll, **node_pars)

        scatter_empirical_dist(k, ax[1,col], color = "firebrick", label = "original", facecolor = "white", alpha = 0.5)
        scatter_empirical_dist(k_, ax[1,col], color = "black", label = "fixed", facecolor = "white", alpha = 0.5)  
        edge_pars = ll_kwarg_dict["edge"]
        d_kl = kl_of_sample(k_, lambda k: edge_ll(k, **edge_pars))
        ax[1,col].set(title = f"{ax[1,col].get_title()} \n d_kl = {d_kl:.3f}")
        
        plot_theory(ax[1, col], edge_ll, **edge_pars)

    plot_experiment(
        d1, 
        k1, 
        0, 
        poisson_ll, 
        poisson_ll, 
        {"node": {"mu": mu_d}, 
         "edge": {"mu": mu_k}}
        )
    
    plot_experiment(
        d1, 
        k2, 
        1, 
        poisson_ll, 
        power_law_ll, 
        {"node": {"mu": mu_d}, 
         "edge": {"gamma": gamma_k}}
        )
    
    plot_experiment(
        d2, 
        k3, 
        2, 
        power_law_ll, 
        poisson_ll, 
        {"node": {"gamma": gamma_d}, 
         "edge": {"mu"   : mu_k}}
        )
    
    plot_experiment(
        d2, 
        k4, 
        3, 
        power_law_ll, 
        power_law_ll, 
        {"node": {"gamma": gamma_d}, 
         "edge": {"gamma"   : gamma_k}}
        )
    
    ax[0,0].legend()
    
    for ax in [ax[1,1], ax[0,2], ax[0,3], ax[1,3]]:
        ax.loglog()
    
    fig.suptitle(
        f"""
        Fixing experiments (no MCMC)
        Poisson means:  nodes {mu_d:.0f}, edges {mu_k:.0f}
        Power law exponents: nodes {gamma_d:.1f}, edges {gamma_k:.1f}
        """
                 )
    plt.tight_layout()
    
    plt.savefig("figures/mcmc-experiments/comparisons.png")
    
    
    
    
    
    
    



# if __name__ == "__main__":
    
#     n_stubs = 1000
#     n_steps = 10000
#     os.makedirs('figures/mcmc-experiments', exist_ok=True)
#     fig, ax = plt.subplots(1, 2, figsize = (10, 5))
    
    
#     # poisson   
#     mu = 10
#     m_edges = find_edge_count(n_stubs,  ll=poisson_ll, mu = mu)
    
#     begin = time.time()
    
#     sample, initial = mcmc(
#         n_stubs=n_stubs,
#         m_edges = m_edges, 
#         ll=poisson_ll,
#         n_steps = n_steps,
#         return_initial=True,
#         mu=mu
#         )

#     end = time.time()
    
    
#     K, sample_empirical_dist = np.unique(sample, return_counts = True)
#     sample_empirical_dist = sample_empirical_dist / np.sum(sample_empirical_dist)
    
#     ax[0].scatter(K, sample_empirical_dist, label = "Sampled", color = "firebrick")
    
#     k_range = np.arange(1, max(K+1))
#     p_theory = [np.exp(poisson_ll(k, mu)) for k in k_range]

#     ax[0].plot(k_range, p_theory, label = "Expected", color = "black")

#     # ax[0].hist(initial, bins=max(sample) - min(sample), density=True, alpha = 0.5, label='Initial')
#     ax[0].set_xlabel('Number of stubs')
#     ax[0].set_ylabel('Density')
#     ax[0].legend()
    


#     ax[0].set_title(f'Poisson({mu:.2f})\n{n_stubs} stubs and {m_edges} edges\nInitial d_kl = {kl_of_sample(initial, lambda k: poisson_ll(k, mu)):.2f} \nFinal d_kl = {kl_of_sample(sample, lambda k: poisson_ll(k, mu)):.2f}\nCompleted {n_steps} steps in {end - begin:.2f} seconds')

#     # power law

#     gamma = 2.5
#     m_edges = find_edge_count(n_stubs,  ll=power_law_ll, gamma=gamma)
    
#     begin = time.time()
    
#     sample, initial = mcmc(
#         n_stubs=n_stubs,
#         m_edges=m_edges,
#         ll=power_law_ll,
#         n_steps=n_steps,
#         return_initial=True,
#         gamma=gamma
#     )
    
#     end = time.time()


#     K, sample_empirical_dist = np.unique(sample, return_counts = True)
#     sample_empirical_dist = sample_empirical_dist / np.sum(sample_empirical_dist)
    
#     ax[1].scatter(K, sample_empirical_dist, label = "Sampled", color = "firebrick")
    
#     k_range = np.arange(1, max(K+1))
#     p_theory = [np.exp(power_law_ll(k, gamma)) for k in k_range]

#     ax[1].plot(k_range, p_theory, label = "Expected", color = "black")
    
#     ax[1].semilogy()
    
#     ax[1].set_xlabel('Number of stubs')
#     ax[1].set_ylabel('Density')
#     ax[1].legend()
#     ax[1].set_title(f'PowerLaw({gamma:.2f})\n{n_stubs} stubs and {m_edges} edges\nInitial d_kl = {kl_of_sample(initial, lambda k: power_law_ll(k, gamma)):.2f} \nFinal d_kl = {kl_of_sample(sample, lambda k: power_law_ll(k, gamma)):.2f}\nCompleted {n_steps} steps in {end - begin:.2f} seconds')
    
#     plt.tight_layout()
    
#     plt.savefig('figures/mcmc-experiments/both.png')