#!/bin/bash
#SBATCH --job-name=nl_scal_a2
#SBATCH --partition=normal
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time 3-00:00:00
#SBATCH --exclude=marg001,marg013,marg014,marg015,marg016,marg017,marg018,marg019,marg020,marg022,marg023,marg024,marg025,marg026,marg027,marg028,marg029,marg030,marg031,marg032
#SBATCH --output=/scratch/dwasserm/nl_scaling/a2/logs/grid_%A_%a.out
# Amendment 2: the NeuroLang chains on master f212ec64b, one chain per exclusive
# node of the type (submit with --array=0-(N-1)%12, N = lines of a2/chains.txt).
# (c): a fresh grammar cache on the node's disk; for a default chain the first
# process is the cold run at n = 100 (results apart, runs_cold); then the grid,
# every run loading the cache file.
W=/scratch/dwasserm/nl_scaling
A=$W/a2
M=$W/master_f212
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $A/chains.txt)
IFS='|' read -r S CFG Q <<< "$LINE"
echo "node $(hostname) $(grep -m1 'model name' /proc/cpuinfo) $S $CFG $Q load $(cut -d' ' -f1 /proc/loadavg)"
export BENCH_NEUROLANG_SHA=$(cat $M/MASTER_COMMIT) BENCH_CODE_SHA=$(cat $A/code/SHA)
export XDG_CACHE_HOME=/tmp/nl_grammar_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
rm -rf $XDG_CACHE_HOME
trap 'rm -rf $XDG_CACHE_HOME' EXIT
CACHE=$XDG_CACHE_HOME/neurolang/datalog_grammar.lark
P=$M/.venv/bin/python
cd $A/code/tools/biomedsql_benchmark/scaling
if [ "$CFG" = "{}" ]; then
  BENCH_GRAMMAR_CACHE=cold $P -W ignore driver.py $S "$CFG" $Q $A/data $A/out_cold --dev --sizes 100
fi
if [ ! -f $CACHE ]; then
  echo "untimed warm-up"
  $P -W ignore -c "from neurolang.frontend.datalog.standard_syntax import compiled_grammar; compiled_grammar()"
fi
[ -f $CACHE ] || { echo "grammar cache not written: abort"; exit 1; }
ls -ld $XDG_CACHE_HOME/neurolang; ls -l $CACHE
BENCH_GRAMMAR_CACHE=warm $P -W ignore driver.py $S "$CFG" $Q $A/data $A/out
