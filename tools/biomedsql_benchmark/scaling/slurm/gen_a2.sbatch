#!/bin/bash
#SBATCH --job-name=nl_scal_gen_a2
#SBATCH --partition=normal
#SBATCH -c 1
#SBATCH --mem 32G
#SBATCH --time 04:00:00
#SBATCH --output=/scratch/dwasserm/nl_scaling/a2/logs/gen_%j.out
# Amendment 2 (d): the data again, not timed, with the venv of amendment 1
# (the one that made the grid's data); full sha256 of every file.
W=/scratch/dwasserm/nl_scaling
A=$W/a2
cd $A/code/tools/biomedsql_benchmark/scaling
P=$W/master/.venv/bin/python
$P -W ignore gen_data.py --real $W/realcsv $A/data
$P -W ignore gen_data.py $A/data
(cd $A/data && find . -name '*.csv' | sort | xargs sha256sum) > $A/results/data_sha256.txt
