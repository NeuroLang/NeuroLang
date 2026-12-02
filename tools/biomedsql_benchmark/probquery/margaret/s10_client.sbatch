#!/bin/bash
# Amendment 10: one client, one cell of the ProvSQL arm (S3), with its own
# PostgreSQL + ProvSQL server on this node (a copy of the template agentdb).
# Submit as
#   sbatch --export=ALL,SET=fresh,DEV=0 s10_client.sbatch
# SET is fresh or original (PQ_SET); DEV=1 runs the dev questions of the set.
# RERUN=1 writes to the -rerun folder (infrastructure failures, once).
#SBATCH --job-name=pq_s10_client
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --output=/scratch/dwasserm/nl_provsql/logs/s10_client_%j.out
set -e
B=/scratch/dwasserm/nl_provsql
ENV=$B/server.env
for i in $(seq 1 10000); do [ -f $ENV ] && break; sleep 30; done
[ -f $ENV ] || { echo "no server chosen"; exit 1; }
source $ENV
export PQ_BASE_URL=$URL PQ_MODEL=qwen36-27b-vllm PQ_API_KEY_ENV=QWEN_KEY QWEN_KEY=EMPTY
[ "$RERUN" = 1 ] && SUFFIX=-rerun
export PQ_RESULTS_TAG=qwen36-27b-s10-s3-$SET$SUFFIX
[ "$SET" = fresh ] && export PQ_SET=fresh
export PYTHONPATH=$B/code/packages/neurolang_apps PQ_PROVSQL_TEMPLATE=$B/agentdb
cd $B/code/tools/biomedsql_benchmark/probquery
echo "server $SERVER at $URL; tag $PQ_RESULTS_TAG set ${PQ_SET:-original}; node $(hostname); code $(cat $B/code/SHA)"
$B/venv/bin/python -W ignore run.py S3 --no-lock --max-usd 1e9 $([ "$DEV" = 1 ] && echo --dev)
