#!/bin/bash
#SBATCH --job-name=nl_scal_micro
#SBATCH --partition=normal
#SBATCH -c 1
#SBATCH --mem 32G
#SBATCH --time 06:00:00
#SBATCH --output=/scratch/dwasserm/nl_scaling/logs/micro_%j.out
# Untimed: possible worlds against every option set of the menu.
W=/scratch/dwasserm/nl_scaling
cd $W/code/tools/biomedsql_benchmark/scaling
$W/master/.venv/bin/python -W ignore check.py micro $W/data ${1:-$W/results/correctness_micro.json}
