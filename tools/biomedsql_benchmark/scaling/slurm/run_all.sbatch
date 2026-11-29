#!/bin/bash
#SBATCH --job-name=nl_scal
#SBATCH --partition=normal
#SBATCH -c 1
#SBATCH --mem 40G
#SBATCH --time 24:00:00
#SBATCH --array=0-31%8
#SBATCH --exclude=marg001,marg013,marg014,marg015,marg016,marg017,marg018,marg019,marg020,marg021,marg022,marg023,marg024,marg025,marg026,marg027,marg028,marg029,marg030,marg031,marg032
#SBATCH --output=/scratch/dwasserm/nl_scaling/logs/run_%A_%a.out
SYSTEMS=(neurolang problog scallop-exact scallop-topk)
QUERIES=(S1 S2 S3 S4 S5 S6 U1 U2)
S=${SYSTEMS[$((SLURM_ARRAY_TASK_ID / 8))]}
Q=${QUERIES[$((SLURM_ARRAY_TASK_ID % 8))]}
echo "node $(hostname) $(lscpu | grep 'Model name' | tr -s ' ') $S $Q"
cd /scratch/dwasserm/nl_scaling/code/tools/biomedsql_benchmark/scaling
/scratch/dwasserm/nl_scaling/master/.venv/bin/python driver.py $S $Q /scratch/dwasserm/nl_scaling/data /scratch/dwasserm/nl_scaling/out
