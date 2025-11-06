#!/usr/bin/env bash

#SBATCH --job-name=case-study               # Job name
#SBATCH --array=0-19
#SBATCH --output=logs/case-study/%a.out
#SBATCH --mail-user=pchodrow@middlebury.edu    
#SBATCH --mail-type=ALL                        
#SBATCH --mem-per-cpu=30gb
#SBATCH --partition=standard                   
#SBATCH --time=24:00:00                        

# print SLURM envirionment variables
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURMD_NODENAME}" 
echo "Starting: "`date +"%D %T"` 

# perform compute
# takes a few minutes to run
.env/bin/python -u -m experiments.case-study-goodness-of-fit --job ${SLURM_ARRAY_TASK_ID}

# End of job info 
echo "Ending: "`date +"%D %T"`