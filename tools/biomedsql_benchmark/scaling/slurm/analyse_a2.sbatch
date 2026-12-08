#!/bin/bash
#SBATCH --job-name=nl_scal_an_a2
#SBATCH --partition=normal
#SBATCH -c 1
#SBATCH --mem 64G
#SBATCH --time 06:00:00
#SBATCH --output=/scratch/dwasserm/nl_scaling/a2/logs/analyse_%j.out
# Amendment 2 (d), (e) 2: untimed, while the data exist.
# runs_old = the committed results/runs of amendment 1 (all systems): checks the
# regenerated data reproduce the old agreement; runs_all = new NeuroLang runs and
# the reused ProbLog and Scallop runs.
W=/scratch/dwasserm/nl_scaling
A=$W/a2
cd $A/code/tools/biomedsql_benchmark/scaling
P=$W/master_f212/.venv/bin/python
$P -W ignore check.py agree $A/data $A/runs_old $A/results/agree_old_runs_new_data.json
$P -W ignore check.py agree $A/data $A/runs_all $A/results/agree.json
