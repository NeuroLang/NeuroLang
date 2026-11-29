#!/bin/bash
#SBATCH --job-name=nl_scal_gen
#SBATCH --partition=normal
#SBATCH -c 1
#SBATCH --mem 32G
#SBATCH --time 04:00:00
#SBATCH --output=/scratch/dwasserm/nl_scaling/logs/gen_%j.out
cd /scratch/dwasserm/nl_scaling/scal_dev
/scratch/dwasserm/nl_scaling/master/.venv/bin/python -W ignore gen_data.py /scratch/dwasserm/nl_scaling/data
