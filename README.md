<p align="left">

<a href="https://github.com/nwlandry/hypersample/blob/main/LICENSE" target="_blank">
<img alt="License: BSD-3" src="https://img.shields.io/github/license/nwlandry/hypersample">
</a>

<a href="https://doi.org/10.5281/zenodo.25092418">
<img src="https://zenodo.org/badge/873154427.svg" alt="DOI">
</a>

<a href="https://arxiv.org/abs/ARXIVID" target="_blank">
<img alt="arXiv: ARXIVID" src="https://img.shields.io/badge/arXiv-ARXIVID-red.svg">
</a>

</p>

# Sampling from the hypergraph configuration model

This repository contains all code necessary to reproduce the preprint, "Sampling from the hypergraph configuration model" by Nicholas W. Landry, Yifei Luo, and Philip S. Chodrow.

## Notes

This work builds off the hypersample repository developed by @doabell.

## Repository layout

| Path | Role |
|---|---|
| `data/` | All summary data used in plotting: case study, realizability, sampling gap, and burn-in estimates. |
| `experiments/` | Code for the case study. |
| `figures/` | All figures in the manuscript. |
| `hypersample/` | Core library functionality |
| &nbsp;&nbsp;├─ `assortativity.py` | Object to efficiently update assortativity values. |
| &nbsp;&nbsp;├─ `configuration_model.py` | A function to generate a specified number of configuration model samples, starting from a hypergraph or a degree, edge size sequence pair. |
| &nbsp;&nbsp;├─ `realizability.py` | Gale-Ryser functionality and fixing. |
| &nbsp;&nbsp;├─ `shuffle.py` | Exhaustive computation of burn-in and sampling gap |
| &nbsp;&nbsp;├─ `stub_matching.py` | Havel-Hakimi and Bollabás algorithms. |
| &nbsp;&nbsp;└─ `utilities.py` | All helper functions used in the analysis. |
| `slurm/` | Slurm scripts used in running the experiments. |
| `burn_in_hypergraphs.py` | Script for estimating burn-in values when starting with an empirical hypergraph. |
| `burn_in_sequences.py` | Script for estimating burn-in values when starting with a degree-sequence pair. |
| `case_study.ipynb` | Plotting the case study results |
| `datasets.txt` | List of datasets to analyze |
| `fig_settings.py` | Setting the default plotting style |
| `generate_table.ipynb` | Generate the table of network statistics in the manuscript |
| `illustration.ipynb` | Generate the components for Fig. 1 |
| `plot_burn-in_and_sampling_gap.ipynb` | Generate Figs. 3 and 4 |
| `plot_realizability.ipynb` | Generate Fig. 2 |
| `realizability_pairplot.py` | Generate realizability results plotted in Fig. 2 |
| `sampling_gap.py` | Script for estimating the sampling gap |

## Setting up the repository

If you would like to run the code in this repository, do the following:

* Clone from GitHub
* Navigate to the directory where the repository has been cloned to.
* Run `pip install .` for a static installation and `pip install -e .` for a dynamic installation.
