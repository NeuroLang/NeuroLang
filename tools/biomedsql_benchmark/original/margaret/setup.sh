#!/bin/bash
# Run on the Mac, from a committed worktree: builds the one scratch
# directory of this experiment on Margaret (no git clone there).
#   bash margaret/setup.sh ENGINE_COMMIT DB_DIR [SUFFIX]
# SUFFIX (e.g. _r2, the second freeze) names code$SUFFIX/ and venv$SUFFIX/;
# db/, python/ and uv_cache/ are shared.
# - code/: NeuroLang master at ENGINE_COMMIT (git archive, unmodified), with
#   this commit's tools/biomedsql_benchmark folder laid over it (master has
#   no such folder); code/SHA and code/HARNESS_SHA name the two commits;
# - db/: the five BiomedSQL parquet tables (rsync from DB_DIR);
# - code/tools/biomedsql_benchmark/original/data/: dev_sample.csv and the
#   smoke items;
# - venv/: uv venv (Python 3.12, installed in python/: compute nodes do
#   not see store3) with the four NeuroLang packages of
#   ENGINE_COMMIT (from code/packages; uv installs three of them editable,
#   in place in code/, which is the archive), duckdb and sqlglot pinned; uv's caches in
#   scratch (B/uv_cache). The install runs on a compute node (srun);
#   only mkdir, rsync and srun run on the login node.
set -euo pipefail
ENGINE=$1; DBDIR=$2; SUF=${3:-}
B=/scratch/dwasserm/nl_biomedsql_orig
W=/data/parietal/store3/work/dwasserm
SSH="ssh -F $HOME/ssh_config_dw margaret"
RSYNC_SSH="ssh -F $HOME/ssh_config_dw"
ROOT=$(git rev-parse --show-toplevel)
HARNESS=$(git rev-parse HEAD)
[ -z "$(git status --porcelain -- tools/biomedsql_benchmark/original ':!tools/biomedsql_benchmark/original/data')" ] || { echo "commit first"; exit 1; }
T=$(mktemp -d /private/tmp/nlbo.XXXX)
git -C "$ROOT" archive "$ENGINE" | tar -x -C "$T"
git -C "$ROOT" archive "$HARNESS" tools/biomedsql_benchmark | tar -x -C "$T"
echo "$ENGINE" > "$T/SHA"; echo "$HARNESS" > "$T/HARNESS_SHA"
mkdir -p "$T/tools/biomedsql_benchmark/original/data"
cp "$ROOT/tools/biomedsql_benchmark/original/data/"{dev_sample.csv,smoke_items.json} "$T/tools/biomedsql_benchmark/original/data/"
$SSH "mkdir -p $B/code$SUF $B/db $B/logs"
rsync -a --delete --exclude 'original/results/' -e "$RSYNC_SSH" "$T/" margaret:$B/code$SUF/
rsync -a -e "$RSYNC_SSH" "$DBDIR/" margaret:$B/db/
rm -rf "$T"
$SSH "srun -p parietal -c 4 --mem=16G -t 60 bash -c \"set -e; export UV_NO_CONFIG=1 UV_CACHE_DIR=$B/uv_cache UV_PYTHON_INSTALL_DIR=$B/python SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0+${ENGINE:0:9}; UV=\\\$HOME/.guix-profile/bin/uv; cd $B/code$SUF
  [ -x $B/venv$SUF/bin/python ] && $B/venv$SUF/bin/python -c 1 && grep -q '^home = $B/python' $B/venv$SUF/pyvenv.cfg || { rm -rf $B/venv$SUF;  \\\$UV python install 3.12 && \\\$UV venv --managed-python --python 3.12 $B/venv$SUF; }
  \\\$UV pip install -q --python $B/venv$SUF/bin/python ./packages/nl_expr ./packages/nl_core ./packages/neurolang './packages/neurolang_apps[llm]' duckdb==2.0.1 sqlglot==30.41.0 pyarrow numpy pyyaml
  \\\$UV pip freeze --python $B/venv$SUF/bin/python > $B/code$SUF/tools/biomedsql_benchmark/original/venv_freeze.txt\""
echo "set up $B: engine $ENGINE, harness $HARNESS"
