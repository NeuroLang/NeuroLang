#!/bin/bash
# The two oracles (no model call): the gold SQL in DuckDB and the gold
# Datalog in NeuroLang on the 546 questions; then the prompts of both arms
# and the sha256 of the five tables. sbatch oracle.sbatch
#SBATCH --job-name=nlbo_oracle
#SBATCH --partition=parietal
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/dwasserm/nl_biomedsql_orig/logs/oracle_%j.out
set -e
B=/scratch/dwasserm/nl_biomedsql_orig
export BIOMEDSQL_DB=$B/db
cd $B/code/tools/biomedsql_benchmark/original
echo "node $(hostname); engine $(cat $B/code/SHA); harness $(cat $B/code/HARNESS_SHA)"
sha256sum $B/db/*.parquet | tee results/tables.sha256
$B/venv/bin/python -W ignore oracle_sql.py
$B/venv/bin/python -W ignore dump_prompts.py
$B/venv/bin/python -W ignore leaks.py results/prompts/N_syntax_reference.txt results/prompts/N_system_prompt.txt results/prompts/S_system_prompt.txt
$B/venv/bin/python -W ignore oracle_nl.py
