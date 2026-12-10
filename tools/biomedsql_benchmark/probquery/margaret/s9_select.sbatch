#!/bin/bash
# Amendment 9: choose the one vLLM server of the run (the first of the two
# submitted jobs to answer), cancel the other and write its address to
# server.env, which the clients read. Submit as:
#   sbatch --export=ALL,JOBS=<job>:<port>+<job>:<port> s9_select.sbatch
#SBATCH --job-name=pq_s9_select
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=48:00:00
#SBATCH --output=/scratch/dwasserm/nl_probquery/sqlE/logs/select_%j.out
set -e
ENV=/scratch/dwasserm/nl_probquery/sqlE/server.env
rm -f $ENV
for i in $(seq 1 5000); do
  for pair in ${JOBS//+/ }; do
    J=${pair%%:*}; P=${pair##*:}
    if [ "$(squeue -h -j $J -o %T)" = RUNNING ]; then
      N=$(squeue -h -j $J -o %N)
      if curl -sf http://$N:$P/v1/models >/dev/null; then
        echo "URL=http://$N:$P/v1" > $ENV.tmp; echo "SERVER=$J" >> $ENV.tmp
        for other in ${JOBS//+/ }; do [ "${other%%:*}" != "$J" ] && scancel ${other%%:*} || true; done
        mv $ENV.tmp $ENV; cat $ENV; exit 0
      fi
    fi
  done
  sleep 30
done
echo "no server became ready"; exit 1
