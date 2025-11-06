
import sys
import math
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import xgi
import pandas as pd
import importlib

fs = importlib.import_module("fig_settings", ".")
utils = importlib.import_module("case_study_utils", ".")

# import .fig_settings as fs
from hypersample import *
import os
fs.set_fonts()

if __name__ == "__main__":


    


    args = sys.argv

    job = int(args[args.index("--job") + 1])

    n_nodes = 10000

    DF = pd.DataFrame()

    # Create directory if it doesn't exist
    output_path = "data/case-study/goodness-of-fit"
    os.makedirs(output_path, exist_ok=True)

    for gamma in np.linspace(2.0, 3.0, 21):
        for lambda_poisson in np.linspace(5, 25, 21):

            node_p = utils.discrete_power_law_distribution(gamma, x_max=n_nodes)
            edge_p = utils.poisson_distribution(lambda_poisson, x_max=n_nodes)

            d, k, status = utils.rejection_sample_sequences(n_nodes = n_nodes, node_p = node_p, edge_p = edge_p, max_attempts = 10000)

            d_fixed, num_edits_on_conjugate = fix_gr(k, d, print_progress=False)
            print("Number of edits on conjugate: ", num_edits_on_conjugate)

            KS_edge = utils.KS_statistic(k, edge_p)
            KS_degree_unedited = utils.KS_statistic(d, node_p)
            KS_degree_edited = utils.KS_statistic(d_fixed, node_p)
            
            m_edges = len(k)
            
            

            # competitor algorithms: Chung-Lu variations            
            D = {i: d[i] for i in range(n_nodes)}
            K = {j: k[j] for j in range(m_edges)}

            Hcl = xgi.generators.chung_lu_hypergraph(D, K)
            d_cl = Hcl.nodes.degree.asnumpy()
            k_cl = Hcl.edges.size.asnumpy()

            # could use k_cl directly but there is a custom fix 
            # that does a bit better
            # k_pcl = np.zeros_like(k_cl)
            # for i in range(len(d)):
            #     edges_chosen = np.random.choice(m, size=min(d[i], m), replace=False, p=k_cl / k_cl.sum())
            #     for j in edges_chosen:
            #         k_pcl[j] += 1
                    
            KS_edge_pcl2 = utils.KS_statistic(k_cl, edge_p)
            KS_edge_pcl2_no_zeros = utils.KS_statistic(k_cl[k_cl > 0], edge_p)
            KS_degree_pcl2 = utils.KS_statistic(d_cl, node_p)
            
            df = pd.DataFrame({
                "job": [job],
                "method" : ["conjugate_fix"],
                "status" : [status],
                "node_dist" : ["power_law"],
                "edge_dist" : ["poisson"],
                "gamma": [gamma],
                "lambda_poisson": [lambda_poisson],
                "n_nodes" : [n_nodes],
                "m_edges" : [m_edges],
                "KS_edge": [KS_edge],
                "KS_degree": [KS_degree_unedited],
                "KS_degree_edited": [KS_degree_edited],
                "num_edits_on_conjugate": [num_edits_on_conjugate],
                "KS_cl_edge" : [KS_edge_pcl2],
                "KS_cl_edge_no_zeros" : [KS_edge_pcl2_no_zeros],
                "KS_cl_degree" : [KS_degree_pcl2]
            })
            
            DF = pd.concat([DF, df], ignore_index=True)
            


    DF.to_csv(f"{output_path}/{job}.csv", index=False)