#!/bin/bash
# Amendment 9: one client, one cell of the SQL arm. Submit as
#   sbatch --export=ALL,TAG=s1e-fresh,SET=fresh,ARM=s1e,DEV=0 s9_client.sbatch
# TAG names the cell (results/qwen36-27b-s9-<TAG>), SET is fresh or original
# (PQ_SET), ARM is s1 (the prompt unchanged) or s1e (PQ_SQL_RULES=explicit),
# DEV=1 runs the dev questions of the set. RERUN=1 writes to the -rerun
# folder (infrastructure failures, once). SUFFIX=-r, IDS_FILE=<file of
# comma-separated ids> split a cell over a second client (a comma cannot go
# through --export).
#SBATCH --job-name=pq_s9_client
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=48:00:00
#SBATCH --output=/scratch/dwasserm/nl_probquery/sqlE/logs/client_%x_%j.out
set -e
B=/scratch/dwasserm/nl_probquery/sqlE
ENV=$B/server.env
for i in $(seq 1 5000); do [ -f $ENV ] && break; sleep 30; done
[ -f $ENV ] || { echo "no server chosen"; exit 1; }
source $ENV
export PQ_BASE_URL=$URL PQ_MODEL=qwen36-27b-vllm PQ_API_KEY_ENV=QWEN_KEY QWEN_KEY=EMPTY
[ "$RERUN" = 1 ] && SUFFIX=-rerun
[ -n "$IDS_FILE" ] && IDS=$(cat $IDS_FILE)
export PQ_RESULTS_TAG=qwen36-27b-s9-$TAG$SUFFIX
[ "$SET" = fresh ] && export PQ_SET=fresh
[ "$ARM" = s1e ] && export PQ_SQL_RULES=explicit
export PYTHONPATH=$B/code/packages/neurolang_apps
cd $B/code/tools/biomedsql_benchmark/probquery
echo "server $SERVER at $URL; tag $PQ_RESULTS_TAG set ${PQ_SET:-original} rules ${PQ_SQL_RULES:-none}"
PY=$B/venv/bin/python
$PY run.py S1 --no-lock --max-usd 1e9 $([ "$DEV" = 1 ] && echo --dev) $([ -n "$IDS" ] && echo --ids $IDS)
