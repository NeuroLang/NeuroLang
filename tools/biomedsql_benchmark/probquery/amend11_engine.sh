#!/bin/bash
# The S2 build of PROTOCOL.md, amendment 11 (as run on 2 December): NeuroLang
# e3ff28833 (amendment 8's commit) with this branch's biomedsql engine and
# this probquery folder, in its own uv environment. The commands that built
# /private/tmp/nl-code-arm-engine.
#
#   amend11_engine.sh NEUROLANG_REPO WORKTREE BRANCH_CHECKOUT DATA_ROOT
#
# NEUROLANG_REPO: a clone holding e3ff28833; WORKTREE: where the build goes
# (outside ~); BRANCH_CHECKOUT: a checkout of feat/biomedsql-engine at the
# protocol commit; DATA_ROOT: the folder holding neurolang_data/ and
# tools/biomedsql_benchmark/probquery/data/ (gitignored inputs).
#
# The dev runs of the amendment were run.py --dev with the environment of the
# lanes of amend11_runs.py (the same variables, PQ_RESULTS_TAG the cell's).
set -e
REPO=$1 W=$2 B=$3 D=$4
ENG=packages/neurolang_apps/neurolang_apps/utils/engines
PQ=tools/biomedsql_benchmark/probquery
git -C "$REPO" worktree add --detach "$W" e3ff28833
ln -s "$D/neurolang_data" "$W/neurolang_data"
# The biomedsql engine: its folder, and its block of engines.yaml (from its
# key to the end of the file).
cp -R "$B/$ENG/biomedsql" "$W/$ENG/"
sed -n '/^  biomedsql:$/,$p' "$B/$ENG/engines.yaml" >> "$W/$ENG/engines.yaml"
(cd "$W" && uv sync --all-packages --extra llm --extra apps)
# The harness, as of the protocol commit; results go to the branch checkout.
mkdir -p "$W/tools/biomedsql_benchmark"
rsync -a --exclude results --exclude __pycache__ --exclude data "$B/$PQ" \
    "$W/tools/biomedsql_benchmark/"
ln -s "$D/$PQ/data" "$W/$PQ/data"
ln -s "$B/$PQ/results" "$W/$PQ/results"
