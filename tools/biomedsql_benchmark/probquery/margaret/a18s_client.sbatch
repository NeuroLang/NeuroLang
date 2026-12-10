#!/bin/bash
# Amendment 18 (scored): S3 on the 120 scored questions of the hard set
# (PQ_SET=hard, PQ_MESH=E), qwen-3.8-27b on ILAAS, three runs one after the
# other: run 1 in results/qwen38-27b-ilaas-a18-s3/, runs 2 and 3 in
# ...-s3-rep2/ and ...-s3-rep3/. The code, the template (agentdb_a18) and the
# server are those of a18_client.sbatch (Amendment 18a, harness frozen). The key
# ILAAS_API_KEY comes in the environment of the submitting shell
# (sbatch --export=ALL), never on a command line or in a file.
#   sbatch --export=ALL a18s_client.sbatch
#SBATCH --job-name=pq_a18s_client
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=/scratch/dwasserm/nl_provsql/a18/logs/a18s_client_%j.out
set -e
B=/scratch/dwasserm/nl_provsql
A=$B/a18
export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
export PQ_MODEL=qwen-3.8-27b PQ_BASE_URL=https://devllm.ilaas.fr/v1 PQ_API_KEY_ENV=ILAAS_API_KEY
[ -n "$ILAAS_API_KEY" ] || { echo "no key in the environment"; exit 1; }
export PQ_SET=hard PQ_MESH=E
K=$A/code/packages
export PYTHONPATH=$K/nl_expr:$K/nl_core:$K/neurolang:$K/neurolang_apps PQ_PROVSQL_TEMPLATE=$B/agentdb_a18
cd $A/code/tools/biomedsql_benchmark/probquery
echo "model $PQ_MODEL at $PQ_BASE_URL; set $PQ_SET mesh $PQ_MESH scored; node $(hostname); code $(cat $A/code/SHA)"
for REP in 1 2 3; do
  SUFFIX=; [ "$REP" != 1 ] && SUFFIX=-rep$REP
  export PQ_RESULTS_TAG=qwen38-27b-ilaas-a18-s3$SUFFIX
  echo "run $REP -> $PQ_RESULTS_TAG"
  $B/venv/bin/python -W ignore run.py S3 --no-lock --max-usd 1e9
done
