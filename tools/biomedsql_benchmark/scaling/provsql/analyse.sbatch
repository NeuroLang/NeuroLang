#!/bin/bash
# Amendment 3 (e), (g): correctness and summaries of ProvSQL's grid with every
# other system's runs (Amendments 1 and 2, results/runs of the repository,
# copied to a12runs/), while the data exist.
#SBATCH --job-name=provsql_analyse
#SBATCH --partition=normal
#SBATCH -c 2
#SBATCH --mem 32G
#SBATCH --time 04:00:00
#SBATCH --output=/scratch/dwasserm/nl_provsql/logs/analyse_%j.out
set -e
B=/scratch/dwasserm/nl_provsql
R=$B/results
P=$B/venv/bin/python
cd $B/code/tools/biomedsql_benchmark/scaling
$P -W ignore check.py agree $B/data $B/a12runs:$R/runs $R/agree.json
$P -W ignore summarize.py $B/data $B/a12runs:$R/runs $R/agree.json $B/tuning.json:$R/tuning.json $R
$P -W ignore report_tables.py $R > $R/tables.md
$P -W ignore provsql_report.py $R
$P -W ignore plot.py $R
