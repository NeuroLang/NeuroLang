#!/bin/bash
# Amendment 3 (c): ProvSQL's dev tuning, one query per task (all its options,
# n = 10^3 and 10^4, one run each), exclusive node of the type of Amendment 1.
#SBATCH --job-name=provsql_dev
#SBATCH --partition=normal
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time 3-00:00:00
#SBATCH --array=0-7%8
#SBATCH --exclude=marg001,marg013,marg014,marg015,marg016,marg017,marg018,marg019,marg020,marg022,marg023,marg024,marg025,marg026,marg027,marg028,marg029,marg030,marg031,marg032
#SBATCH --output=/scratch/dwasserm/nl_provsql/logs/dev_%A_%a.out
QUERIES=(S1 S2 S3 S4 S5 S6 U1 U2)
Q=${QUERIES[$SLURM_ARRAY_TASK_ID]}
B=/scratch/dwasserm/nl_provsql
echo "node $(hostname) $(grep -m1 'model name' /proc/cpuinfo) provsql $Q load $(cut -d' ' -f1 /proc/loadavg)"
export BENCH_CODE_SHA=$(cat $B/code/SHA)
cd $B/code/tools/biomedsql_benchmark/scaling
$B/venv/bin/python -W ignore tune.py run provsql $Q $B/data $B/results/dev
