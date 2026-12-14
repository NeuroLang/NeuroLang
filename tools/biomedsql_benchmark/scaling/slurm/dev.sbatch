#!/bin/bash
#SBATCH --job-name=nl_scal_dev
#SBATCH --partition=normal
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time 3-00:00:00
#SBATCH --array=0-23%12
#SBATCH --exclude=marg001,marg013,marg014,marg015,marg016,marg017,marg018,marg019,marg020,marg022,marg023,marg024,marg025,marg026,marg027,marg028,marg029,marg030,marg031,marg032
#SBATCH --output=/scratch/dwasserm/nl_scaling/logs/dev_%A_%a.out
# Dev tuning (PROTOCOL.md amendment 1 (c)): one (system, query) per task, exclusive node.
SYSTEMS=(neurolang problog scallop-exact)
QUERIES=(S1 S2 S3 S4 S5 S6 U1 U2)
S=${SYSTEMS[$((SLURM_ARRAY_TASK_ID / 8))]}
Q=${QUERIES[$((SLURM_ARRAY_TASK_ID % 8))]}
W=/scratch/dwasserm/nl_scaling
echo "node $(hostname) $(grep -m1 'model name' /proc/cpuinfo) $S $Q load $(cut -d' ' -f1 /proc/loadavg)"
export BENCH_NEUROLANG_SHA=$(cat $W/master/MASTER_COMMIT) BENCH_CODE_SHA=$(cat $W/code/SHA)
cd $W/code/tools/biomedsql_benchmark/scaling
$W/master/.venv/bin/python -W ignore tune.py run $S $Q $W/data $W/dev
