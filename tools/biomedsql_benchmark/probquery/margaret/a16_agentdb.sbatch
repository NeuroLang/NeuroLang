#!/bin/bash
# Amendment 16: the two ProvSQL templates of the MeSH conditions. Each is a copy
# of the finished template agentdb (amendment 10, not modified) with one more
# deterministic, untracked table: mesh_parent (E) or mesh_ancestor (C)
# (provsql_agent.build_mesh_template). Submit as
#   sbatch --export=ALL,COND=E a16_agentdb.sbatch ; sbatch --export=ALL,COND=C ...
#SBATCH --job-name=a16_agentdb
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/dwasserm/nl_provsql/a16/logs/agentdb_%j.out
set -e
B=/scratch/dwasserm/nl_provsql
T=${TREE:-$B/a16/build}
K=$B/code/packages
export PYTHONPATH=$K/nl_expr:$K/nl_core:$K/neurolang:$K/neurolang_apps
export PQ_MESH=$COND PQ_PROVSQL_BASE=$B/agentdb PQ_PROVSQL_TEMPLATE=$B/agentdb_mesh_$COND
cd $T/tools/biomedsql_benchmark/probquery
$B/venv/bin/python -W ignore provsql_agent.py
du -sh $PQ_PROVSQL_TEMPLATE
