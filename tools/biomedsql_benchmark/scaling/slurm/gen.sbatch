#!/bin/bash
#SBATCH --job-name=nl_scal_gen
#SBATCH --partition=normal
#SBATCH -c 1
#SBATCH --mem 32G
#SBATCH --time 04:00:00
#SBATCH --output=/scratch/dwasserm/nl_scaling/logs/gen_%j.out
# Not timed. Real tables exported to CSV beforehand (export in RESULTS.md).
W=/scratch/dwasserm/nl_scaling
cd $W/code/tools/biomedsql_benchmark/scaling
P=$W/master/.venv/bin/python
$P -W ignore gen_data.py --real $W/realcsv $W/data
$P -W ignore gen_data.py $W/data
