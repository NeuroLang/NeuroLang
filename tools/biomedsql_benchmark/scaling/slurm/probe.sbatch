#!/bin/bash
#SBATCH --job-name=nl_scal_probe
#SBATCH --partition=normal
#SBATCH -c 1
#SBATCH --mem 40G
#SBATCH --time 03:00:00
#SBATCH --output=/scratch/dwasserm/nl_scaling/logs/probe_%j.out
cd /scratch/dwasserm/nl_scaling/code/tools/biomedsql_benchmark/scaling
export OMP_NUM_THREADS=1
P=/scratch/dwasserm/nl_scaling/master/.venv/bin/python
ulimit -v 33554432
for n in 100 316 1000 3162; do for m in 1; do
  echo "== U1 n=$n minimize=$m"; timeout 900 $P -W ignore wmc_minimize_probe.py /scratch/dwasserm/nl_scaling/data/n$n U1 $m 2>&1 | tail -3 | cut -c1-300
done; done
for n in 100 316 1000; do echo "== U2 n=$n minimize=1"; timeout 900 $P -W ignore wmc_minimize_probe.py /scratch/dwasserm/nl_scaling/data/n$n U2 1 2>&1 | tail -3 | cut -c1-300; done
