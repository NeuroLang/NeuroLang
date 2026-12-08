#!/bin/bash
# The S2-orig build of PROTOCOL.md, amendment 13: the NeuroLang of the original
# Qwen3.6-27B S2 run (job 988206): master 9848159f5 ("Lifting: constants a
# deterministic atom excludes (#1402)"), with this branch's biomedsql engine
# folder and engines.yaml block (byte-identical to the Margaret copy's), this
# probquery folder, its own uv environment. As amend11_engine.sh, with the
# commit as a parameter. Builds /private/tmp/nl-a13-engine.
#
#   amend13_engine.sh NEUROLANG_REPO WORKTREE BRANCH_CHECKOUT DATA_ROOT
#
# NEUROLANG_REPO: a clone holding 9848159f5; WORKTREE: where the build goes
# (outside ~); BRANCH_CHECKOUT: a checkout of feat/biomedsql-engine; DATA_ROOT:
# the folder holding neurolang_data/ and tools/biomedsql_benchmark/probquery/data/.
set -e
REPO=$1 W=$2 B=$3 D=$4
ENG=packages/neurolang_apps/neurolang_apps/utils/engines
PQ=tools/biomedsql_benchmark/probquery
git -C "$REPO" worktree add --detach "$W" 9848159f5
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
