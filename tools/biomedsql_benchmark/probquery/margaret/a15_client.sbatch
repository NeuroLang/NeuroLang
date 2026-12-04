#!/bin/bash
# Amendment 15: one client, one cell of the ProvSQL arm (S3), Sonnet 5.5 on
# the Anthropic API (PQ_PROVIDER=anthropic), with its own PostgreSQL +
# ProvSQL server on this node (a copy of the read-only template agentdb).
# A copy of a14_client.sbatch with the route changed. The key
# ANTHROPIC_API_INRIA_KEY comes in the environment of the submitting shell
# (sbatch --export=ALL), never on a command line or in this file.
# Submit as
#   sbatch --export=ALL,SET=fresh,DEV=1,CAP=4 a15_client.sbatch    (dev, fresh set)
#   sbatch --export=ALL,SET=fresh,DEV=0,CAP=12 --dependency=afterok:<dev job> a15_client.sbatch
#   sbatch --export=ALL,PREFLIGHT=1 a15_client.sbatch               (one tiny request)
# SET is fresh or original (PQ_SET); DEV=1 runs the 44 dev questions of the
# fresh set and then the dev gate; CAP is the cell's --max-usd (tokens at
# list price). RERUN=1 writes to the -rerun folder (infrastructure
# failures, once).
#SBATCH --job-name=pq_a15_client
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=/scratch/dwasserm/nl_provsql/a15/logs/a15_client_%j.out
set -e
B=/scratch/dwasserm/nl_provsql
A=$B/a15
export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
export PQ_PROVIDER=anthropic PQ_MODEL=claude-sonnet-5-5 PQ_BASE_URL=https://api.anthropic.com/v1/ PQ_API_KEY_ENV=ANTHROPIC_API_INRIA_KEY
[ -n "$ANTHROPIC_API_INRIA_KEY" ] || { echo "no key in the environment"; exit 1; }
K=$A/code/packages
export PYTHONPATH=$K/nl_expr:$K/nl_core:$K/neurolang:$K/neurolang_apps PQ_PROVSQL_TEMPLATE=$B/agentdb
cd $A/code/tools/biomedsql_benchmark/probquery
if [ "$PREFLIGHT" = 1 ]; then
  echo "preflight on $(hostname); code $(cat $A/code/SHA)"
  exec $B/venv/bin/python -W ignore amend15_preflight.py
fi
[ "$RERUN" = 1 ] && SUFFIX=-rerun
export PQ_RESULTS_TAG=sonnet55-anthropic-s3-$SET$SUFFIX
[ "$SET" = fresh ] && export PQ_SET=fresh
echo "model $PQ_MODEL at $PQ_BASE_URL ($PQ_PROVIDER); tag $PQ_RESULTS_TAG set ${PQ_SET:-original} dev ${DEV:-0} cap ${CAP}; node $(hostname); code $(cat $A/code/SHA)"
$B/venv/bin/python -W ignore run.py S3 --no-lock --max-usd ${CAP:?} $([ "$DEV" = 1 ] && echo --dev)
# the dev gate (exit non-zero if the harness does not work): the scored
# clients depend on this job with afterok
if [ "$DEV" = 1 ]; then
  $B/venv/bin/python -W ignore s10_devcheck.py results/$PQ_RESULTS_TAG/dev/S3.jsonl
fi
