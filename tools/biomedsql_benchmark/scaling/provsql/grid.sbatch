#!/bin/bash
# Amendment 3 (d): one ProvSQL chain per exclusive node of the type of
# Amendment 1 (submit with --array=0-(N-1)%12, N = lines of chains.txt, one
# 'provsql|options json|query' per line).
#SBATCH --job-name=provsql_grid
#SBATCH --partition=normal
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time 3-00:00:00
#SBATCH --exclude=marg001,marg013,marg014,marg015,marg016,marg017,marg018,marg019,marg020,marg022,marg023,marg024,marg025,marg026,marg027,marg028,marg029,marg030,marg031,marg032
#SBATCH --output=/scratch/dwasserm/nl_provsql/logs/grid_%A_%a.out
B=/scratch/dwasserm/nl_provsql
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $B/chains.txt)
IFS='|' read -r S CFG Q <<< "$LINE"
echo "node $(hostname) $(grep -m1 'model name' /proc/cpuinfo) $S $CFG $Q load $(cut -d' ' -f1 /proc/loadavg) tmp $(df -h /tmp | tail -1)"
export BENCH_CODE_SHA=$(cat $B/code/SHA)
cd $B/code/tools/biomedsql_benchmark/scaling
$B/venv/bin/python -W ignore driver.py $S "$CFG" $Q $B/data $B/results/runs
