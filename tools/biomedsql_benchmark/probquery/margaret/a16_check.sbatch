#!/bin/bash
# Amendment 16: the hand-written ProvSQL reference queries (check_provsql_mesh.py)
# on the template of condition COND. sbatch --export=ALL,COND=E a16_check.sbatch
#SBATCH --job-name=a16_check
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/dwasserm/nl_provsql/a16/logs/check_%j.out
set -e
B=/scratch/dwasserm/nl_provsql
T=${TREE:-$B/a16/build}
K=$B/code/packages
export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
export PYTHONPATH=$K/nl_expr:$K/nl_core:$K/neurolang:$K/neurolang_apps
export PQ_MESH=$COND PQ_PROVSQL_TEMPLATE=$B/agentdb_mesh_$COND
cd $T/tools/biomedsql_benchmark/probquery
$B/venv/bin/python -W ignore check_provsql_mesh.py
