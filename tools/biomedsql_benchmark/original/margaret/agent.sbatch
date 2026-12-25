#!/bin/bash
# One model, both arms, one client each (2 clients: ILAAS concurrency <= 2).
# The key comes in the environment of the submitting shell (read from ssh
# stdin, then sbatch --export=ALL); never on a command line or in a file.
#   MODE=smoke  MODEL=qwen   sbatch --export=ALL agent.sbatch   (5 dev items, unscored)
#   MODE=scored MODEL=qwen   sbatch --export=ALL agent.sbatch   (needs PROTOCOL.at)
#   MODE=scored MODEL=sonnet sbatch --export=ALL agent.sbatch   (needs PROTOCOL.at; 28 USD budget, both arms)
#SBATCH --job-name=nlbo_agent
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=72:00:00
#SBATCH --output=/scratch/dwasserm/nl_biomedsql_orig/logs/agent_%j.out
set -e
B=/scratch/dwasserm/nl_biomedsql_orig
export BIOMEDSQL_DB=$B/db SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
case "$MODEL" in
  qwen) export PQ_MODEL=qwen-3.8-27b PQ_BASE_URL=https://devllm.ilaas.fr/v1 PQ_API_KEY_ENV=ILAAS_API_KEY
        [ -n "$ILAAS_API_KEY" ] || { echo "no key in the environment"; exit 1; }
        TAG=qwen38-27b-ilaas; CAP=0;;
  sonnet) export PQ_PROVIDER=anthropic PQ_MODEL=claude-sonnet-5-5 PQ_BASE_URL=https://api.anthropic.com/v1/ PQ_API_KEY_ENV=ANTHROPIC_API_INRIA_KEY
        [ -n "$ANTHROPIC_API_INRIA_KEY" ] || { echo "no key in the environment"; exit 1; }
        TAG=sonnet55-anthropic; CAP=28;;
  *) echo "MODEL is qwen or sonnet"; exit 1;;
esac
[ "$MODE" = smoke ] || [ "$MODE" = scored ] || { echo "MODE is smoke or scored"; exit 1; }
cd $B/code/tools/biomedsql_benchmark/original
echo "node $(hostname); engine $(cat $B/code/SHA); harness $(cat $B/code/HARNESS_SHA); $MODE $PQ_MODEL"
for ARM in S N; do
  $B/venv/bin/python -W ignore run.py $ARM --$MODE --tag $TAG --max-usd $CAP > $B/logs/${MODE}_${TAG}_${ARM}_$SLURM_JOB_ID.log 2>&1 &
done
wait
