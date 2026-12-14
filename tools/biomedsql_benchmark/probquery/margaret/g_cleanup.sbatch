#!/bin/bash
# Amendment 8: cancel the server when the clients are done (submit with
# --dependency=afterany:<client jobs>).
#SBATCH --job-name=pq_g_cleanup
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/dwasserm/nl_probquery/logs/g_cleanup_%j.out
source /scratch/dwasserm/nl_probquery/server_g.env && scancel $SERVER && echo "cancelled $SERVER"
