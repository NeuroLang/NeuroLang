#!/bin/bash
# Amendment 8: cancel a client job once its results file holds N records (the
# questions after them are the second client's). Usage: g_stop.sh JOB FILE N
J=$1; F=$2; N=$3
while squeue -h -j $J | grep -q .; do
  [ "$(wc -l < $F)" -ge "$N" ] && { scancel $J; echo "cancelled $J at $(wc -l < $F)"; exit 0; }
  sleep 60
done
