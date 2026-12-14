#!/bin/bash
#SBATCH --job-name=nl_scal_micro_a2
#SBATCH --partition=normal
#SBATCH -c 1
#SBATCH --mem 32G
#SBATCH --time 06:00:00
#SBATCH --output=/scratch/dwasserm/nl_scaling/a2/logs/micro_%j.out
# Amendment 2 (e) 1: possible worlds against NeuroLang's menu at f212ec64b, before the grid.
W=/scratch/dwasserm/nl_scaling
A=$W/a2
export XDG_CACHE_HOME=/tmp/nl_grammar_$SLURM_JOB_ID
trap 'rm -rf $XDG_CACHE_HOME' EXIT
cd $A/code/tools/biomedsql_benchmark/scaling
$W/master_f212/.venv/bin/python -W ignore check.py micro $A/data $A/results/correctness_micro_f212.json neurolang
