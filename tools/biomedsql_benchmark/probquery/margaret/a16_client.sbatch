#!/bin/bash
# Amendment 16: the ProvSQL arm (S3) on the MeSH questions, qwen-3.8-27b on
# ILAAS, one cell per job (condition COND = E or C), with its own PostgreSQL +
# ProvSQL server on this node (a copy of the read-only template
# agentdb_mesh_$COND). The key ILAAS_API_KEY comes in the environment of the
# submitting shell (sbatch --export=ALL), never on a command line or in a file.
#   sbatch --export=ALL,COND=E,DEV=1 a16_client.sbatch                  (dev)
#   sbatch --export=ALL,COND=E,DEV=0 --dependency=afterok:<dev job> a16_client.sbatch
# One S3 client at a time (the C job depends on the E job), so that four
# clients in all use ILAAS. DEV=1 runs the dev questions and the dev gate.
# RERUN=1 writes to the -rerun folder (infrastructure failures, once).
#SBATCH --job-name=pq_a16_client
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/dwasserm/nl_provsql/a16/logs/a16_client_%j.out
set -e
B=/scratch/dwasserm/nl_provsql
A=$B/a16
export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
export PQ_MODEL=qwen-3.8-27b PQ_BASE_URL=https://devllm.ilaas.fr/v1 PQ_API_KEY_ENV=ILAAS_API_KEY
[ -n "$ILAAS_API_KEY" ] || { echo "no key in the environment"; exit 1; }
[ "$RERUN" = 1 ] && SUFFIX=-rerun
export PQ_RESULTS_TAG=qwen38-27b-ilaas-a16-s3-$COND$SUFFIX
export PQ_SET=mesh PQ_MESH=$COND
K=$A/code/packages
export PYTHONPATH=$K/nl_expr:$K/nl_core:$K/neurolang:$K/neurolang_apps PQ_PROVSQL_TEMPLATE=$B/agentdb_mesh_$COND
cd $A/code/tools/biomedsql_benchmark/probquery
echo "model $PQ_MODEL at $PQ_BASE_URL; tag $PQ_RESULTS_TAG set $PQ_SET mesh $PQ_MESH dev ${DEV:-0}; node $(hostname); code $(cat $A/code/SHA)"
$B/venv/bin/python -W ignore run.py S3 --no-lock --max-usd 1e9 $([ "$DEV" = 1 ] && echo --dev)
if [ "$DEV" = 1 ]; then
  $B/venv/bin/python -W ignore a16_devcheck.py results/$PQ_RESULTS_TAG/dev/S3.jsonl
fi
