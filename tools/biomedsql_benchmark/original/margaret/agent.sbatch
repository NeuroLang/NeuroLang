#!/bin/bash
# One arm of the qwen run, one job per arm; ARM=N runs 2 clients, ARM=S 1
# (ILAAS is shared: at most 2 clients per arm). The key comes in the
# environment of the submitting shell (read from ssh stdin, then
# sbatch --export=ALL); never on a command line or in a file.
#   MODE=smoke  ARM=N sbatch --export=ALL --mem=160G agent.sbatch  (5 dev items, unscored)
#   MODE=scored ARM=N sbatch --export=ALL --mem=160G agent.sbatch  (needs PROTOCOL.at)
#   MODE=scored ARM=S sbatch --export=ALL --mem=32G  agent.sbatch
# Memory: an N client is its process plus one query child of at most
# 60,000 MB (QUERY_MEMORY_MB of agents.py); S has DuckDB's memory_limit of
# 24 GB. A resume (the same command) runs the questions without a record
# (run.py).
#SBATCH --job-name=nlbo_agent
#SBATCH --partition=parietal
#SBATCH --cpus-per-task=8
#SBATCH --time=72:00:00
#SBATCH --output=/scratch/dwasserm/nl_biomedsql_orig/logs/agent_%j.out
set -e
B=/scratch/dwasserm/nl_biomedsql_orig
export BIOMEDSQL_DB=$B/db SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
export PQ_MODEL=qwen-3.8-27b PQ_BASE_URL=https://devllm.ilaas.fr/v1 PQ_API_KEY_ENV=ILAAS_API_KEY
[ -n "$ILAAS_API_KEY" ] || { echo "no key in the environment"; exit 1; }
TAG=${TAG:-qwen38-27b-ilaas}   # another TAG only for a smoke test
[ "$MODE" = smoke ] || [ "$MODE" = scored ] || { echo "MODE is smoke or scored"; exit 1; }
[ "$MODE" = smoke ] || [ "$TAG" = qwen38-27b-ilaas ] || { echo "the scored run has its own TAG"; exit 1; }
case "$ARM" in N) SHARDS=2;; S) SHARDS=1;; *) echo "ARM is N or S"; exit 1;; esac
cd $B/code/tools/biomedsql_benchmark/original
[ "$(cat $B/code/SHA)" = "$(cat ENGINE)" ] || { echo "engine $(cat $B/code/SHA) is not ENGINE $(cat ENGINE)"; exit 1; }
echo "node $(hostname); engine $(cat $B/code/SHA); harness $(cat $B/code/HARNESS_SHA); $MODE $PQ_MODEL $ARM, $SHARDS clients"
for K in $(seq 0 $((SHARDS - 1))); do
  $B/venv/bin/python -W ignore run.py $ARM --$MODE --tag $TAG --shard $K/$SHARDS \
    > $B/logs/${MODE}_${TAG}_${ARM}${K}_$SLURM_JOB_ID.log 2>&1 &
done
wait
