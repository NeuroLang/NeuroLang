#!/bin/bash
# Amendment 10: load the twelve tables once into a ProvSQL cluster, the
# template every S3 client copies (provsql_agent.build_template).
#SBATCH --job-name=provsql_agentdb
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/dwasserm/nl_provsql/logs/agentdb_%j.out
set -e
B=/scratch/dwasserm/nl_provsql
T=${TREE:-$B/code}
export PYTHONPATH=$T/packages/neurolang_apps PQ_PROVSQL_TEMPLATE=$B/agentdb
cd $T/tools/biomedsql_benchmark/probquery
$B/venv/bin/python -W ignore provsql_agent.py
du -sh $B/agentdb
