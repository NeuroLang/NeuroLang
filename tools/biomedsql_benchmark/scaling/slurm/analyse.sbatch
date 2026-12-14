#!/bin/bash
#SBATCH --job-name=nl_scal_an
#SBATCH --partition=normal
#SBATCH -c 1
#SBATCH --mem 64G
#SBATCH --time 12:00:00
#SBATCH --output=/scratch/dwasserm/nl_scaling/logs/analyse_%j.out
# Untimed analysis while the data exist: agreement, then top-3 error.
W=/scratch/dwasserm/nl_scaling
cd $W/code/tools/biomedsql_benchmark/scaling
P=$W/master/.venv/bin/python
$P -W ignore check.py agree $W/data $W/out $W/results/agree.json
$P -W ignore approx_error.py $W/data $W/out $W/results/approx_error.json
