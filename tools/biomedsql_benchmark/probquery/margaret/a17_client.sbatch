#!/bin/bash
# Amendment 17 (note of 2026-12-04): one client, one shard of one cell, Sonnet
# 5.5 on the Anthropic API, NeuroLang build e3ff28833 (S2, the Datalog arm).
# The key ANTHROPIC_API_INRIA_KEY comes in the environment of the submitting
# shell (sbatch --export=ALL), never on a command line or in this file.
#   sbatch --export=ALL,ARM=q0,SET=fresh,DEV=1,CAP=2,SHARD=1,NSH=2 a17_client.sbatch
#   sbatch --export=ALL,ARM=qg,SET=original,DEV=0,CAP=3.6,SHARD=2,NSH=4 --dependency=afterok:<dev jobs> a17_client.sbatch
# ARM q0 or qg (qg: PQ_GUIDANCE=v3 PQ_INSPECT=1); SET fresh or original; DEV=1
# the 44 dev questions of the fresh set; SHARD k of NSH: the k-th slice of the
# sorted ids of the split (amend17_margaret.py ids), written to results/<tag>
# (k=1), <tag>-r, -r2, -r3; CAP this shard's --max-usd (tokens at list price).
# RERUN=1 with IDS_FILE=<file of comma-separated ids> writes to <tag>-rerun.
# PREFLIGHT=1 runs amend17_preflight.py only.
#SBATCH --job-name=pq_a17_client
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/dwasserm/nl_probquery/a17/logs/a17_client_%x_%j.out
set -e
A=/scratch/dwasserm/nl_probquery/a17
export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
export XDG_CACHE_HOME=$A/cache/$SLURM_JOB_ID; mkdir -p $XDG_CACHE_HOME
export PQ_PROVIDER=anthropic PQ_MODEL=claude-sonnet-5-5 PQ_BASE_URL=https://api.anthropic.com/v1/ PQ_API_KEY_ENV=ANTHROPIC_API_INRIA_KEY
[ -n "$ANTHROPIC_API_INRIA_KEY" ] || { echo "no key in the environment"; exit 1; }
unset PQ_SET PQ_GUIDANCE PQ_INSPECT PQ_SQL_RULES PQ_CODE_RULES PQ_MESH PQ_RESULTS_TAG
PY=$A/code/.venv/bin/python
cd $A/code/tools/biomedsql_benchmark/probquery
if [ "$PREFLIGHT" = 1 ]; then
  echo "preflight on $(hostname); NeuroLang $(cat $A/code/SHA)"
  PYTHONPATH=. exec $PY -W ignore amend17_preflight.py
fi
SPLIT=scored; [ "$DEV" = 1 ] && SPLIT=dev
SETN=original; [ "$SET" = fresh ] && { SETN=fresh; export PQ_SET=fresh; }
if [ "$ARM" = qg ]; then export PQ_GUIDANCE=v3 PQ_INSPECT=1; fi
case ${SHARD:-1} in 1) SUF="";; 2) SUF=-r;; 3) SUF=-r2;; 4) SUF=-r3;; esac
if [ "$RERUN" = 1 ]; then SUF=-rerun; IDS=$(cat $IDS_FILE)
else IDS=$($PY amend17_margaret.py ids $SETN $SPLIT ${SHARD:-1} ${NSH:-1}); fi
export PQ_RESULTS_TAG=sonnet55-anthropic-a17-$ARM-$SETN$SUF
echo "model $PQ_MODEL ($PQ_PROVIDER); tag $PQ_RESULTS_TAG set $SETN dev ${DEV:-0} shard ${SHARD:-1}/${NSH:-1} cap ${CAP}; guidance ${PQ_GUIDANCE:-none} inspect ${PQ_INSPECT:-0}; node $(hostname); NeuroLang $(cat $A/code/SHA); ids $(echo $IDS | tr ',' '\n' | wc -l)"
PYTHONPATH=. $PY -W ignore run.py S2 --no-lock --max-usd ${CAP:?} $([ "$DEV" = 1 ] && echo --dev) --ids $IDS
