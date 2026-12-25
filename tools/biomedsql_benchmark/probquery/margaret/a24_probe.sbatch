#!/bin/bash
# Draft amendment 24: the ProvSQL template of the N3 tables and a check of the 80 known questions. No model call.
#SBATCH --job-name=a24_probe
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/dwasserm/nl_provsql/a24/logs/probe_%j.out
set -e
B=/scratch/dwasserm/nl_provsql; A=$B/a24
cd $A/code/probquery/n3
[ -d $A/agentdb_n3 ] || $B/venv/bin/python -W ignore provsql_n3.py build --tables $A/tables --template $A/agentdb_n3
$B/venv/bin/python -W ignore provsql_n3.py check --template $A/agentdb_n3 --gold $A/gold_n3.json --out $A/probe_${SLURM_JOB_ID}.json ${WAYS:+--ways "$WAYS"}
