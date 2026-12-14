#!/bin/bash
# Amendment 18: the hand-written ProvSQL reference queries (check_provsql_hard.py)
# on the template of condition E. The probquery folder is copied to TREE.
#   sbatch --export=ALL a18_check.sbatch
#SBATCH --job-name=a18_check
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/dwasserm/nl_provsql/a18/logs/check_%j.out
set -e
B=/scratch/dwasserm/nl_provsql
T=${TREE:-$B/a18/check}
K=$B/code/packages
export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
export PYTHONPATH=$K/nl_expr:$K/nl_core:$K/neurolang:$K/neurolang_apps
export PQ_MESH=E PQ_PROVSQL_TEMPLATE=$B/agentdb_mesh_E
cd $T/tools/biomedsql_benchmark/probquery
$B/venv/bin/python -W ignore check_provsql_hard.py $ONLY
