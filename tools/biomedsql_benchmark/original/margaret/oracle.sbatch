#!/bin/bash
# The two oracles (no model call): the gold SQL in DuckDB and the gold
# Datalog in NeuroLang on the 546 questions; then the prompts of both arms,
# the leak checks and the sha256 of the five tables. sbatch oracle.sbatch
# (the Datalog top-k programs peaked near 108 GB in job 1088778).
#SBATCH --job-name=nlbo_oracle
#SBATCH --partition=parietal
#SBATCH --cpus-per-task=4
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/dwasserm/nl_biomedsql_orig/logs/oracle_%j.out
set -e
B=/scratch/dwasserm/nl_biomedsql_orig
export BIOMEDSQL_DB=$B/db
cd $B/code/tools/biomedsql_benchmark/original
echo "node $(hostname); engine $(cat $B/code/SHA); harness $(cat $B/code/HARNESS_SHA)"
[ "$(cat $B/code/SHA)" = "$(cat ENGINE)" ] || { echo "engine $(cat $B/code/SHA) is not ENGINE $(cat ENGINE)"; exit 1; }
# The installed packages are those of code/ (a stale venv would run another engine).
for p in nl_expr nl_core neurolang neurolang_apps; do
  diff -rq -x __pycache__ -x '*.pyc' -x tests $B/code/packages/$p/$p \
    "$($B/venv/bin/python -c "import $p, os; print(os.path.dirname($p.__file__))")" \
    || { echo "installed $p differs from code/"; exit 1; }
done
sha256sum $B/db/*.parquet | tee results/tables.sha256
$B/venv/bin/python -W ignore oracle_sql.py
$B/venv/bin/python -W ignore dump_prompts.py
$B/venv/bin/python -W ignore leaks.py results/prompts/N_syntax_reference.txt results/prompts/N_system_prompt.txt results/prompts/S_system_prompt.txt
$B/venv/bin/python -W ignore oracle_nl.py
