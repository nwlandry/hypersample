
import sys
import math
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import xgi
import pandas as pd
import importlib
import experiments.case_study_utils as utils

np.seterr(divide = 'ignore') 

# import .fig_settings as fs
from hypersample import *
import os

if __name__ == "__main__":

    args = sys.argv

    job = int(args[args.index("--job") + 1])

    n_nodes = 1000
    m_edges = 2000
    DF = pd.DataFrame()

    # Create directory if it doesn't exist
    output_path = "data/case-study/goodness-of-fit"
    os.makedirs(output_path, exist_ok=True)

    for rep in range(10):
        for quantile_sample in [True, False]:
            for gamma in np.linspace(1.0, 4.0, 101):
                for lambda_poisson in np.linspace(5, 20, 64):
                    
                    df_dict = {
                        "job": job,
                        "rep" : rep,
                        "node_dist" : "power_law",
                        "edge_dist" : "poisson",
                        "gamma": gamma,
                        "lambda": lambda_poisson,
                        "node_seq" : "quantile" if quantile_sample else "sampled",
                        "n_nodes" : n_nodes,
                    }
                    
                    
                    
                    node_p = utils.discrete_power_law_distribution(gamma, x_max=n_nodes)
                    edge_p = utils.poisson_distribution(lambda_poisson, x_max=n_nodes)

                    # get sequences via rejection sampling and either quantile sampling or direct sampling from the distribution. 
                    
                    if quantile_sample:
                        d = utils.sample_quantile(node_p, n_nodes)
                        
                    else: 
                        d = np.random.choice(np.arange(len(node_p)), n_nodes, p=node_p)
                    target_m_edges = int(d.sum() / utils.mean(edge_p))
                    k, status = utils.rejection_sample(
                        num_samples = target_m_edges,
                        num_stubs = d.sum(),
                        p = edge_p,
                        max_attempts=int(1e4)
                    )
                    n_nodes_realized = n_nodes
                    m_edges_realized = len(k)
                    
                    
                    df_dict.update({
                        "m_edges" : m_edges_realized,
                        "rejection_sample_status" : status
                    })
                    
                    # configuration model stuff: need to fix the degree sequence to be graphical, which changes the distribution a bit.

                    d_fixed, num_edits_on_conjugate_d = fix_gr(k, d, print_progress=False)
                    print("Number of edits on conjugate: ", num_edits_on_conjugate_d)
                    
                    k_fixed, num_edits_on_conjugate_k = fix_gr(d, k, print_progress=False)
                    print("Number of edits on conjugate: ", num_edits_on_conjugate_k)
                    
                    
                    # competitor algorithms: Chung-Lu variations            
                    m_edges = len(k)
                    
                    D = {i: d[i] for i in range(n_nodes)}
                    K = {j: k[j] for j in range(m_edges)}

                    Hcl = xgi.chung_lu_hypergraph(D, K)
                    d_cl = Hcl.nodes.degree.asnumpy()
                    k_cl = Hcl.edges.size.asnumpy()

                    d_cl_no_zeros = d_cl[d_cl > 0]
                    k_cl_no_zeros = k_cl[k_cl > 0]
                    
                    # bipartite stub matching with degeneracies removed
                    
                    edges = stub_matching(d, k)
                    for e, nodes in edges.items():
                        if len(nodes) != len(set(nodes)):
                            edges[e] = set(nodes)
                    H = xgi.Hypergraph()
                    for e, nodes in edges.items():
                        H.add_edge(nodes, id=e)
                    d_sm = H.nodes.degree.asnumpy()
                    k_sm = H.edges.size.asnumpy()
                    
                    pairs = {
                        "unadjusted" : (d, k),
                        "conjugate_fix_d" : (d_fixed, k),
                        "conjugate_fix_k" : (d, k_fixed),
                        "chung_lu" : (d_cl, k_cl), 
                        "chung_lu_no_zeros" : (d_cl_no_zeros, k_cl_no_zeros),
                        "stub_matching" : (d_sm, k_sm)
                    }
                    
                    for name, (d_seq, k_seq) in pairs.items():
                        KS_degree = utils.KS_statistic(d_seq, node_p)
                        KS_edge   = utils.KS_statistic(k_seq, edge_p)
                        
                        TV_degree = utils.TV_distance(d_seq, node_p)
                        TV_edge   = utils.TV_distance(k_seq, edge_p)

                        utils.configuration_model_expansion_eigenvalue_sampler(d, k)
                        utils.chung_lu_model_expansion_eigenvalue_sampler(d, k)
                        utils.mean_field_uncorrelated_expansion_eigenvalue()
                        # replace these with something more interesting
                        mean_excess_degree = utils.mean_excess_degree(d_seq)
                        theoretical_excess_degree = utils.theoretical_excess_degree(node_p)
                    
                        
                        df_dict.update({
                            f"name" : name,
                            f"KS_degree" : KS_degree,
                            f"KS_edge" : KS_edge,
                            f"TV_degree" : TV_degree,
                            f"TV_edge" : TV_edge,
                            f"mean_excess_degree" : mean_excess_degree,
                            f"theoretical_excess_degree" : theoretical_excess_degree,
                            "num_edits_on_conjugate" : num_edits_on_conjugate_d if "conjugate_fix_d" in name else num_edits_on_conjugate_k if "conjugate_fix_k" in name else np.nan,
                        })
                        
                    
                        df = pd.DataFrame(df_dict, index=[0])
                        DF = pd.concat([DF, df], ignore_index=True)
        
        mode = "a" if os.path.exists(f"{output_path}/{job}.csv") else "w"
        DF.to_csv(
            f"{output_path}/{job}.csv", 
            index=False, 
            mode=mode, 
            header=not os.path.exists(f"{output_path}/{job}.csv")
            )