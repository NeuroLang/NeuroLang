#!/bin/bash
# Amendment 10: cancel the server when the clients are done (submit with
# --dependency=afterany:<client jobs>).
#SBATCH --job-name=pq_s10_cleanup
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/dwasserm/nl_provsql/logs/s10_cleanup_%j.out
source /scratch/dwasserm/nl_provsql/server.env && scancel $SERVER && echo "cancelled $SERVER"
