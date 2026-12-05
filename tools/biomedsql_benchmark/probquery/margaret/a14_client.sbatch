#!/bin/bash
# Amendment 14: one client, one cell of the ProvSQL arm (S3), model
# qwen-3.8-27b on ILAAS, with its own PostgreSQL + ProvSQL server on this node
# (a copy of the read-only template agentdb). No GPU server. The key
# ILAAS_API_KEY comes in the environment of the submitting shell
# (sbatch --export=ALL), never on a command line or in this file.
# Submit as
#   sbatch --export=ALL,SET=fresh,DEV=1 a14_client.sbatch      (dev, fresh set)
#   sbatch --export=ALL,SET=fresh,DEV=0 --dependency=afterok:<dev job> a14_client.sbatch
# SET is fresh or original (PQ_SET); DEV=1 runs the 44 dev questions of the
# fresh set and then the dev gate. RERUN=1 writes to the -rerun folder
# (infrastructure failures, once).
#SBATCH --job-name=pq_a14_client
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=/scratch/dwasserm/nl_provsql/a14/logs/a14_client_%j.out
set -e
B=/scratch/dwasserm/nl_provsql
A=$B/a14
export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
export PQ_MODEL=qwen-3.8-27b PQ_BASE_URL=https://devllm.ilaas.fr/v1 PQ_API_KEY_ENV=ILAAS_API_KEY
[ -n "$ILAAS_API_KEY" ] || { echo "no key in the environment"; exit 1; }
[ "$RERUN" = 1 ] && SUFFIX=-rerun
export PQ_RESULTS_TAG=qwen38-27b-ilaas-s3-$SET$SUFFIX
[ "$SET" = fresh ] && export PQ_SET=fresh
K=$A/code/packages
export PYTHONPATH=$K/nl_expr:$K/nl_core:$K/neurolang:$K/neurolang_apps PQ_PROVSQL_TEMPLATE=$B/agentdb
cd $A/code/tools/biomedsql_benchmark/probquery
echo "model $PQ_MODEL at $PQ_BASE_URL; tag $PQ_RESULTS_TAG set ${PQ_SET:-original} dev ${DEV:-0}; node $(hostname); code $(cat $A/code/SHA)"
$B/venv/bin/python -W ignore run.py S3 --no-lock --max-usd 1e9 $([ "$DEV" = 1 ] && echo --dev)
# the dev gate (exit non-zero if the harness does not work): the scored
# clients depend on this job with afterok
if [ "$DEV" = 1 ]; then
  $B/venv/bin/python -W ignore s10_devcheck.py results/$PQ_RESULTS_TAG/dev/S3.jsonl
fi
