#!/bin/bash
#SBATCH --job-name=nl_scal_micro
#SBATCH --partition=normal
#SBATCH -c 1
#SBATCH --mem 16G
#SBATCH --time 04:00:00
#SBATCH --output=/scratch/dwasserm/nl_scaling/logs/micro_%j.out
cd /scratch/dwasserm/nl_scaling/code/tools/biomedsql_benchmark/scaling
/scratch/dwasserm/nl_scaling/master/.venv/bin/python -W ignore check.py micro /scratch/dwasserm/nl_scaling/data /scratch/dwasserm/nl_scaling/correctness_micro.json
