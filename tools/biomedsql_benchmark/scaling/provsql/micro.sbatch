#!/bin/bash
# Amendment 3 (c), (e) 1: possible worlds against ProvSQL's menu on the 12
# micro instances (eligibility), before any dev run. Untimed.
#SBATCH --job-name=provsql_micro
#SBATCH --partition=normal
#SBATCH -c 1
#SBATCH --mem 32G
#SBATCH --time 06:00:00
#SBATCH --output=/scratch/dwasserm/nl_provsql/logs/micro_%j.out
B=/scratch/dwasserm/nl_provsql
cd $B/code/tools/biomedsql_benchmark/scaling
mkdir -p $B/results
$B/venv/bin/python -W ignore check.py micro $B/data $B/results/correctness_micro.json provsql
