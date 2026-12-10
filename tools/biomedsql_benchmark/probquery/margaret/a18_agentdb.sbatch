#!/bin/bash
# Amendment 18a: the ProvSQL template of the hard set, a new directory
# agentdb_a18 (never an existing one): a copy of the finished template agentdb
# (amendment 10, not modified) with the one deterministic, untracked table
# mesh_parent (provsql_agent.build_mesh_template, condition E). Submit as
#   sbatch --export=ALL a18_agentdb.sbatch
#SBATCH --job-name=a18_agentdb
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/dwasserm/nl_provsql/a18/logs/agentdb_%j.out
set -e
B=/scratch/dwasserm/nl_provsql
T=${TREE:-$B/a18/code}
K=$B/code/packages
export PYTHONPATH=$K/nl_expr:$K/nl_core:$K/neurolang:$K/neurolang_apps
export PQ_MESH=E PQ_PROVSQL_BASE=$B/agentdb PQ_PROVSQL_TEMPLATE=$B/agentdb_a18
cd $T/tools/biomedsql_benchmark/probquery
$B/venv/bin/python -W ignore provsql_agent.py
du -sh $PQ_PROVSQL_TEMPLATE
