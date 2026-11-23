import sys

import numpy as np
import pandas as pd
import xgi

import experiments.case_study_utils as utils

np.seterr(divide="ignore")

import os

# import .fig_settings as fs
from hypersample import *

# n_nodes = 1000
# m_edges = 2000

# gamma_list = np.linspace(1.0, 4.0, 101)
# lambda_list = np.linspace(5, 20, 64)

n_nodes = 1000
# m_edges = 500


gamma_list = np.linspace(1.0, 4.0, 16)
# lambda_list = np.linspace(5, 20, 5)
lambda_list = [5.0, 20.0, 15.0]

rng = np.random.default_rng()

if __name__ == "__main__":

    args = sys.argv

    job = int(args[args.index("--job") + 1])
    k_reps = int(args[args.index("--reps") + 1])

    DF = pd.DataFrame()

    # Create directory if it doesn't exist
    output_path = "data/case-study/goodness-of-fit"
    os.makedirs(output_path, exist_ok=True)

    for rep in range(k_reps):
        for quantile_sample in rng.shuffle([True, False]):
            rng.shuffle(gamma_list)
            rng.shuffle(lambda_list)
            for gamma in gamma_list:
                for lambda_poisson in lambda_list:

                    df_dict = {
                        "job": job,
                        "rep": rep,
                        "node_dist": "power_law",
                        "edge_dist": "poisson",
                        "gamma": gamma,
                        "lambda": lambda_poisson,
                        "node_seq": "quantile" if quantile_sample else "sampled",
                        "n_nodes": n_nodes,
                    }

                    node_p = utils.discrete_power_law_distribution(gamma, x_max=n_nodes)
                    edge_p = utils.poisson_distribution(lambda_poisson, x_max=n_nodes)

                    # get sequences via rejection sampling and either quantile sampling or direct sampling from the distribution.

                    if quantile_sample:
                        d = utils.sample_quantile(node_p, n_nodes)

                    else:
                        d = np.random.choice(np.arange(len(node_p)), n_nodes, p=node_p)
                    target_m_edges = int(d.sum() / utils.mean(edge_p))
                    k, status = utilswe.rejection_sample(
                        num_samples=target_m_edges,
                        num_stubs=d.sum(),
                        p=edge_p,
                        max_attempts=int(1e4),
                    )
                    n_nodes_realized = n_nodes
                    m_edges_realized = len(k)

                    df_dict.update(
                        {"m_edges": m_edges_realized, "rejection_sample_status": status}
                    )

                    # configuration model stuff: need to fix the degree sequence to be graphical, which changes the distribution a bit.

                    d_fixed, num_edits_on_conjugate_d = fix_gr(
                        k, d, print_progress=False
                    )
                    print("Number of edits on conjugate: ", num_edits_on_conjugate_d)

                    k_fixed, num_edits_on_conjugate_k = fix_gr(
                        d, k, print_progress=False
                    )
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
                        "unadjusted": (d, k),
                        "conjugate_fix_d": (d_fixed, k),
                        "conjugate_fix_k": (d, k_fixed),
                        "chung_lu": (d_cl, k_cl),
                        "chung_lu_no_zeros": (d_cl_no_zeros, k_cl_no_zeros),
                        "stub_matching": (d_sm, k_sm),
                    }

                    for name, (d_seq, k_seq) in pairs.items():
                        KS_degree = utils.KS_statistic(d_seq, node_p)
                        KS_edge = utils.KS_statistic(k_seq, edge_p)

                        TV_degree = utils.TV_distance(d_seq, node_p)
                        TV_edge = utils.TV_distance(k_seq, edge_p)

                        if name in ["unadjusted", "conjugate_fix_d", "conjugate_fix_k"]:
                            try:
                                sampled_eigenvalue = np.mean(
                                    utils.configuration_model_expansion_eigenvalue_sampler(
                                        d_seq, k_seq, num_samples=1
                                    )
                                )
                            except Exception as e:
                                sampled_eigenvalue = np.nan

                        elif name in ["chung_lu", "chung_lu_no_zeros"]:
                            sampled_eigenvalue = np.mean(
                                utils.chung_lu_model_expansion_eigenvalue_sampler(
                                    d_seq, k_seq, num_samples=1
                                )
                            )

                        elif name in ["stub_matching"]:
                            eigs = np.zeros(1)
                            for i in range(1):
                                edges = stub_matching(d, k)
                                for e, nodes in edges.items():
                                    if len(nodes) != len(set(nodes)):
                                        edges[e] = set(nodes)
                                H = xgi.Hypergraph()
                                for e, nodes in edges.items():
                                    H.add_edge(nodes, id=e)

                                eigs[i] = utils.expansion_eigenvalue(H)
                            sampled_eigenvalue = np.mean(eigs)
                        else:
                            sampled_eigenvalue = np.nan

                        theoretical_eigenvalue = (
                            utils.mean_field_configuration_model_expansion_eigenvalue(
                                node_p, edge_p
                            )
                        )

                        # replace these with something more interesting
                        mean_excess_degree = utils.mean_excess_degree(d_seq)
                        theoretical_excess_degree = utils.theoretical_excess_degree(
                            node_p
                        )

                        df_dict.update(
                            {
                                f"name": name,
                                f"KS_degree": KS_degree,
                                f"KS_edge": KS_edge,
                                f"TV_degree": TV_degree,
                                f"TV_edge": TV_edge,
                                f"mean_excess_degree": mean_excess_degree,
                                f"theoretical_excess_degree": theoretical_excess_degree,
                                f"sampled_eigenvalue": sampled_eigenvalue,
                                f"theoretical_eigenvalue": theoretical_eigenvalue,
                                "num_edits_on_conjugate": (
                                    num_edits_on_conjugate_d
                                    if "conjugate_fix_d" in name
                                    else (
                                        num_edits_on_conjugate_k
                                        if "conjugate_fix_k" in name
                                        else np.nan
                                    )
                                ),
                            }
                        )

                        df = pd.DataFrame(df_dict, index=[0])
                        # DF = pd.concat([DF, df], ignore_index=True)

                        mode = (
                            "a" if os.path.exists(f"{output_path}/{job}.csv") else "w"
                        )
                        df.to_csv(
                            f"{output_path}/{job}.csv",
                            index=False,
                            mode=mode,
                            header=not os.path.exists(f"{output_path}/{job}.csv"),
                        )
