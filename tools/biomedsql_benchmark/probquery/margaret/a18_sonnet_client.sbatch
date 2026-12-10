#!/bin/bash
# Amendment 18 (scored): Sonnet 5.5 on the Anthropic API, ARM S1E or S3, the
# 120 scored questions of the hard set (PQ_SET=hard, PQ_MESH=E), one run, no
# dev run (Amendment 18). Code, template and server as a18_client.sbatch. The
# key ANTHROPIC_API_INRIA_KEY comes in the environment of the submitting shell
# (sbatch --export=ALL), never on a command line or in a file. CAP is the
# cell's --max-usd (tokens at list price): S1E 36, S3 27 (Amendment 18).
#   sbatch --export=ALL,PREFLIGHT=1 a18_sonnet_client.sbatch          (one tiny request)
#   sbatch --export=ALL,ARM=S3,CAP=27 a18_sonnet_client.sbatch
#   sbatch --export=ALL,ARM=S1E,CAP=36 a18_sonnet_client.sbatch
# RERUN=1 with IDS=<comma-separated ids> writes to the -rerun folder
# (infrastructure failures, once).
#SBATCH --job-name=pq_a18_sonnet
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=/scratch/dwasserm/nl_provsql/a18/logs/a18_sonnet_%x_%j.out
set -e
B=/scratch/dwasserm/nl_provsql
A=$B/a18
export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
export PQ_PROVIDER=anthropic PQ_MODEL=claude-sonnet-5-5 PQ_BASE_URL=https://api.anthropic.com/v1/ PQ_API_KEY_ENV=ANTHROPIC_API_INRIA_KEY
[ -n "$ANTHROPIC_API_INRIA_KEY" ] || { echo "no key in the environment"; exit 1; }
unset PQ_SET PQ_MESH PQ_GUIDANCE PQ_INSPECT PQ_SQL_RULES PQ_CODE_RULES PQ_RESULTS_TAG
K=$A/code/packages
export PYTHONPATH=$K/nl_expr:$K/nl_core:$K/neurolang:$K/neurolang_apps PQ_PROVSQL_TEMPLATE=$B/agentdb_a18
cd $A/code/tools/biomedsql_benchmark/probquery
if [ "$PREFLIGHT" = 1 ]; then
  echo "preflight on $(hostname); code $(cat $A/code/SHA)"
  exec $B/venv/bin/python -W ignore amend15_preflight.py
fi
export PQ_SET=hard PQ_MESH=E
RUN=S3; TAG=s3
if [ "$ARM" = S1E ]; then RUN=S1; TAG=s1e; export PQ_SQL_RULES=explicit
  # S1 needs duckdb, which the venv lacks: installed beside it, not in it
  [ -d $A/pylib/duckdb ] || /home/mind/dwasserm/.guix-profile/bin/uv pip install -q --python $B/venv/bin/python --target $A/pylib duckdb
  export PYTHONPATH=$A/pylib:$PYTHONPATH
elif [ "$ARM" != S3 ]; then echo "ARM must be S1E or S3"; exit 1; fi
[ "$RERUN" = 1 ] && SUFFIX=-rerun
export PQ_RESULTS_TAG=sonnet55-anthropic-a18-$TAG$SUFFIX
echo "model $PQ_MODEL ($PQ_PROVIDER); tag $PQ_RESULTS_TAG set $PQ_SET mesh $PQ_MESH cap ${CAP}; node $(hostname); code $(cat $A/code/SHA)"
$B/venv/bin/python -W ignore run.py $RUN --no-lock --max-usd ${CAP:?} $([ -n "$IDS" ] && echo --ids $IDS)
