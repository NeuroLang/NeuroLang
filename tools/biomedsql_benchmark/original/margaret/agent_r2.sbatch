#!/bin/bash
# One arm of the qwen run of the second freeze (PROTOCOL_R2.md): engine
# ENGINE_R2 in code_r2/ and venv_r2/, 2 clients per arm (4 ILAAS clients
# in all), records in results/qwen38-27b-ilaas-r2/. The key comes in the
# environment of the submitting shell (read from ssh stdin, then
# sbatch --export=ALL); never on a command line or in a file.
#   MODE=smoke  ARM=N TAG=... sbatch --export=ALL --mem=160G agent_r2.sbatch  (5 dev items, unscored)
#   MODE=scored ARM=N sbatch --export=ALL --mem=160G agent_r2.sbatch  (needs PROTOCOL_R2.at)
#   MODE=scored ARM=S sbatch --export=ALL --mem=64G  agent_r2.sbatch
#   MODE=scored ARM=N TAG=qwen38-27b-ilaas-r2-rerun ONLY=ids.txt sbatch ...
#     (the one rerun of infrastructure failures, PROTOCOL_R2.md)
# Memory: an N client is its process plus one query child of at most
# 60,000 MB (QUERY_MEMORY_MB of agents.py); an S client has DuckDB's
# memory_limit of 24 GB. A resume (the same command) runs the questions
# without a record (run.py).
#SBATCH --job-name=nlbo_r2
#SBATCH --partition=parietal
#SBATCH --cpus-per-task=8
#SBATCH --time=72:00:00
#SBATCH --output=/scratch/dwasserm/nl_biomedsql_orig/logs/agent_r2_%j.out
set -e
B=/scratch/dwasserm/nl_biomedsql_orig
C=$B/code_r2; V=$B/venv_r2
export BIOMEDSQL_DB=$B/db SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
export PQ_MODEL=qwen-3.8-27b PQ_BASE_URL=https://devllm.ilaas.fr/v1 PQ_API_KEY_ENV=ILAAS_API_KEY
[ -n "$ILAAS_API_KEY" ] || { echo "no key in the environment"; exit 1; }
TAG=${TAG:-qwen38-27b-ilaas-r2}   # another TAG only for a smoke test
[ "$MODE" = smoke ] || [ "$MODE" = scored ] || { echo "MODE is smoke or scored"; exit 1; }
[ "$MODE" = smoke ] || [ "$TAG" = qwen38-27b-ilaas-r2 ] || { [ "$TAG" = qwen38-27b-ilaas-r2-rerun ] && [ -n "$ONLY" ]; } || { echo "the scored run has its own TAG"; exit 1; }
case "$ARM" in N|S) SHARDS=2;; *) echo "ARM is N or S"; exit 1;; esac
cd $C/tools/biomedsql_benchmark/original
[ "$(cat $C/SHA)" = "$(cat ENGINE_R2)" ] || { echo "engine $(cat $C/SHA) is not ENGINE_R2 $(cat ENGINE_R2)"; exit 1; }
echo "node $(hostname); engine $(cat $C/SHA); harness $(cat $C/HARNESS_SHA); $MODE $PQ_MODEL $ARM, $SHARDS clients"
for K in $(seq 0 $((SHARDS - 1))); do
  $V/bin/python -W ignore run_r2.py $ARM --$MODE --tag $TAG --shard $K/$SHARDS ${ONLY:+--only $ONLY} \
    > $B/logs/${MODE}_${TAG}_${ARM}${K}_$SLURM_JOB_ID.log 2>&1 &
done
wait
