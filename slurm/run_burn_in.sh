#!/bin/bash
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --mem=256GB
#SBATCH --time=100:00:00
#SBATCH --mail-type=all
#SBATCH --mail-user=nicholas.landry@virginia.edu
#SBATCH --job-name=burn-in_hypergraph
#SBATCH --error=slurm.%A_%a.err
#SBATCH --output=slurm.%A_%a.out
#SBATCH --array=1-27

module purge
module load miniforge
conda activate configmodel

python --version

DATASET=$(sed -n "${SLURM_ARRAY_TASK_ID}"p datasets.txt)

echo $DATASET

python burn_in_hypergraph.py $DATASET