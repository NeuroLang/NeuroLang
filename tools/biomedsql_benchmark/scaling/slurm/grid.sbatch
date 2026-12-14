#!/bin/bash
#SBATCH --job-name=nl_scal
#SBATCH --partition=normal
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time 3-00:00:00
#SBATCH --exclude=marg001,marg013,marg014,marg015,marg016,marg017,marg018,marg019,marg020,marg022,marg023,marg024,marg025,marg026,marg027,marg028,marg029,marg030,marg031,marg032
#SBATCH --output=/scratch/dwasserm/nl_scaling/logs/grid_%A_%a.out
# Timed grid (PROTOCOL.md amendment 1): one chain (system, option set, query) per array task,
# one task per exclusive node of the type; submit with --array=0-(N-1)%12, N = lines of chains.txt.
W=/scratch/dwasserm/nl_scaling
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $W/chains.txt)
IFS='|' read -r S CFG Q <<< "$LINE"
echo "node $(hostname) $(grep -m1 'model name' /proc/cpuinfo) $S $CFG $Q load $(cut -d' ' -f1 /proc/loadavg)"
export BENCH_NEUROLANG_SHA=$(cat $W/master/MASTER_COMMIT) BENCH_CODE_SHA=$(cat $W/code/SHA)
cd $W/code/tools/biomedsql_benchmark/scaling
$W/master/.venv/bin/python -W ignore driver.py $S "$CFG" $Q $W/data $W/out
