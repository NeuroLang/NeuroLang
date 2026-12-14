#!/bin/bash
#SBATCH --job-name=provsql_gen
#SBATCH --partition=normal
#SBATCH -c 1
#SBATCH --mem 32G
#SBATCH --time 04:00:00
#SBATCH --output=/scratch/dwasserm/nl_provsql/logs/gen_%j.out
# Amendment 3: the data of Amendment 2 again, with the venv of Amendment 1 (read only).
B=/scratch/dwasserm/nl_provsql
W=/scratch/dwasserm/nl_scaling
cd $B/code/tools/biomedsql_benchmark/scaling
P=$W/master/.venv/bin/python
$P -W ignore -B gen_data.py --real $W/realcsv $B/data
$P -W ignore -B gen_data.py $B/data
(cd $B/data && find . -name '*.csv' | sort | xargs sha256sum) > $B/data_sha256.txt
