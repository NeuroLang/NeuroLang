#!/bin/bash
# Amendment 19: S3 on the sweep (PQ_SET=sweep, PQ_MESH=E; questions_sweep.json and gold_sweep.json copied beside the code),
# qwen-3.8-27b on ILAAS, one job per arm, ARM in S1, S1E or S3 (Q0 and QG run
# on the Mac, where the NeuroLang build is: amend18_runs.py). S3 has its own
# PostgreSQL + ProvSQL server on the node (a copy of the read-only template
# agentdb_a18, built by a18_agentdb.sbatch). The key ILAAS_API_KEY comes in the
# environment of the submitting shell (sbatch --export=ALL), never on a command
# line or in a file.
#   sbatch --export=ALL,ARM=S3,DEV=1 a19_client.sbatch                 (dev)
#   MODEL=sonnet (and CAP=<usd>) runs the Sonnet cell instead of qwen-3.8-27b.
#   sbatch --export=ALL,ARM=S3,DEV=0 --dependency=afterok:<dev job> a19_client.sbatch
# DEV=1 runs the dev questions and the dev gate. RERUN=1 writes to the -rerun
# folder (infrastructure failures, once).
#SBATCH --job-name=pq_a19_client
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/dwasserm/nl_provsql/a18/logs/a19_client_%j.out
set -e
B=/scratch/dwasserm/nl_provsql
A=$B/a18
export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
MODELTAG=qwen38-27b-ilaas
export PQ_MODEL=qwen-3.8-27b PQ_BASE_URL=https://devllm.ilaas.fr/v1 PQ_API_KEY_ENV=ILAAS_API_KEY
if [ "$MODEL" = sonnet ]; then
  MODELTAG=sonnet55-anthropic
  export PQ_PROVIDER=anthropic PQ_MODEL=claude-sonnet-5-5 PQ_BASE_URL=https://api.anthropic.com/v1/ PQ_API_KEY_ENV=ANTHROPIC_API_INRIA_KEY
fi
[ -n "${!PQ_API_KEY_ENV}" ] || { echo "no key in the environment"; exit 1; }
case "$ARM" in
  S1) TAG=s1 ;;
  S1E) TAG=s1e; export PQ_SQL_RULES=explicit ;;
  S3) TAG=s3 ;;
  *) echo "ARM must be S1, S1E or S3"; exit 1 ;;
esac
[ "$RERUN" = 1 ] && SUFFIX=-rerun
export PQ_RESULTS_TAG=$MODELTAG-a19-$TAG$SUFFIX
export PQ_SET=sweep PQ_MESH=E
K=$A/code/packages
export PYTHONPATH=$K/nl_expr:$K/nl_core:$K/neurolang:$K/neurolang_apps PQ_PROVSQL_TEMPLATE=$B/agentdb_a18
cd $A/code/tools/biomedsql_benchmark/probquery
echo "model $PQ_MODEL at $PQ_BASE_URL; tag $PQ_RESULTS_TAG set $PQ_SET mesh $PQ_MESH dev ${DEV:-0}; node $(hostname); code $(cat $A/code/SHA)"
RUN=S3; [ "$ARM" != S3 ] && RUN=S1
$B/venv/bin/python -W ignore run.py $RUN --no-lock --max-usd ${CAP:-1e9} $([ "$DEV" = 1 ] && echo --dev)
if [ "$DEV" = 1 ]; then
  $B/venv/bin/python -W ignore a16_devcheck.py results/$PQ_RESULTS_TAG/dev/$RUN.jsonl
fi
