#!/bin/bash
# Amendment 8: one client, one cell. Submit as
#   sbatch --export=ALL,TAG=q0-fresh,SET=fresh,ARM=q0,DEV=0 g_client.sbatch
# TAG names the cell (results/qwen36-27b-g-<TAG>), SET is fresh or original
# (PQ_SET), ARM is q0 (no benchmark guidance) or qg (PQ_GUIDANCE=v3
# PQ_INSPECT=1), DEV=1 runs the dev questions of the set. RERUN=1 writes to
# the -rerun folder (infrastructure failures, once). To split a cell over two
# clients, a second one takes the last questions into the folder with
# SUFFIX=-r, IDS_FILE=<file of comma-separated ids> (a comma cannot go through
# --export); the first is cancelled when it reaches them (g_stop.sh).
#SBATCH --job-name=pq_g_client
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=48:00:00
#SBATCH --output=/scratch/dwasserm/nl_probquery/logs/g_client_%x_%j.out
set -e
ENV=/scratch/dwasserm/nl_probquery/server_g.env
for i in $(seq 1 5000); do [ -f $ENV ] && break; sleep 30; done
[ -f $ENV ] || { echo "no server chosen"; exit 1; }
source $ENV
export PQ_BASE_URL=$URL PQ_MODEL=qwen36-27b-vllm PQ_API_KEY_ENV=QWEN_KEY QWEN_KEY=EMPTY
[ "$RERUN" = 1 ] && SUFFIX=-rerun
[ -n "$IDS_FILE" ] && IDS=$(cat $IDS_FILE)
export PQ_RESULTS_TAG=qwen36-27b-g-$TAG$SUFFIX
[ "$SET" = fresh ] && export PQ_SET=fresh
if [ "$ARM" = qg ]; then export PQ_GUIDANCE=v3 PQ_INSPECT=1; fi
cd /scratch/dwasserm/nl_probquery/master_g/tools/biomedsql_benchmark/probquery
echo "server $SERVER at $URL; NeuroLang $(cat /scratch/dwasserm/nl_probquery/master_g/MASTER_COMMIT); tag $PQ_RESULTS_TAG set ${PQ_SET:-original} guidance ${PQ_GUIDANCE:-none} inspect ${PQ_INSPECT:-0}"
PY=../../../.venv/bin/python
$PY run.py S2 --no-lock --max-usd 1e9 $([ "$DEV" = 1 ] && echo --dev) $([ -n "$IDS" ] && echo --ids $IDS)
if [ "$DEV" = 1 ]; then F=results/$PQ_RESULTS_TAG/dev/S2.jsonl; else F=results/$PQ_RESULTS_TAG/S2.jsonl; fi
$PY classify_queries.py $F
