#!/bin/bash
# Amendment 24: ProvSQL's master (commit in src/provsql_master, cloned on the login node) into a copy of the prefix of
# scaling/provsql/build.sbatch, then the template of the N3 tables and the check of the 80 known questions. No model call.
#SBATCH --job-name=a24_provsql
#SBATCH --partition=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/dwasserm/nl_provsql/a24/logs/build_%j.out
set -e
B=/scratch/dwasserm/nl_provsql; A=$B/a24; P=$B/opt; M=$A/opt_master
module load boost/1.90.0
export PERL5LIB=$B/perl5lib
if [ ! -d $M ]; then
  cp -r $P $M
  rm -rf $A/build; cp -r $A/provsql_master $A/build; cd $A/build
  export PATH=$M/bin:$PATH CPLUS_INCLUDE_PATH=$BOOST_INC:$P/include C_INCLUDE_PATH=$P/include LIBRARY_PATH=$BOOST_LIB:$P/lib
  make -j16 PG_CONFIG=$M/bin/pg_config LDFLAGS_SL="-Wl,-rpath,$BOOST_LIB" > $A/logs/make.log 2>&1
  make install PG_CONFIG=$M/bin/pg_config >> $A/logs/make.log 2>&1
fi
export BENCH_PG_PREFIX=$M
cd $A/code/probquery/n3
$B/venv/bin/python -W ignore provsql_n3.py build --tables $A/tables --template $A/agentdb_n3_master
$B/venv/bin/python -W ignore provsql_n3.py check --template $A/agentdb_n3_master --gold $A/gold_n3.json --out $A/probe_master.json --ways "default,tree-decomposition,expected counts"
