#!/bin/bash
# Amendment 3: build PostgreSQL, ProvSQL and d4 from source in user space,
# under /scratch/dwasserm/nl_provsql (sources downloaded beforehand on the
# login node into src/: postgresql-18.7.tar.bz2 (sha256 441dfae4...),
# provsql at tag v1.14.0 (d69107ce), crillab/d4 (333370cc), gmp-6.3.0.tar.xz).
#SBATCH --job-name=provsql_build
#SBATCH --partition=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/dwasserm/nl_provsql/logs/build_%j.out
set -ex
B=/scratch/dwasserm/nl_provsql
P=$B/opt
module load boost/1.90.0
# the nodes' perl lacks FindBin (PostgreSQL's generators need it): the login
# node's /usr/share/perl5/FindBin.pm copied into perl5lib/
export PERL5LIB=$B/perl5lib
mkdir -p $P $B/build
cd $B/build
# GMP (headers missing on the nodes), with the C++ interface for d4
if [ ! -f $P/include/gmpxx.h ]; then
rm -rf gmp-6.3.0 && tar xf $B/src/gmp-6.3.0.tar.xz && cd gmp-6.3.0
./configure --prefix=$P --enable-cxx CFLAGS="-O2 -std=gnu17"
make -j16
make install
fi
cd $B/build
# PostgreSQL 18.7 with uuid-ossp
if [ ! -x $P/bin/postgres ]; then
rm -rf postgresql-18.7 && tar xf $B/src/postgresql-18.7.tar.bz2 && cd postgresql-18.7
# the nodes have libuuid.so.1 but no headers / dev link: uuid.h copied from
# the login node into $P/include/uuid, $P/lib/libuuid.so -> /usr/lib64/libuuid.so.1
./configure --prefix=$P --without-icu --with-uuid=e2fs --without-readline \
  CPPFLAGS="-I$P/include" LDFLAGS="-L$P/lib -Wl,-rpath,$P/lib"
make -j16
make install
make -C contrib/uuid-ossp install
fi
cd $B/build
# d4
rm -rf d4 && cp -r $B/src/d4 d4 && cd d4
make -j16 CXX="g++ -std=c++17 -I$P/include -I$BOOST_INC" LFLAGS="-L$P/lib -Wl,-rpath,$P/lib -lz -lgmpxx -lgmp patoh/libpatoh.a"
cp d4 $P/bin/d4
cd $B/build
# (Boost 1.90 needs C++14 or later: d4 built as C++17, not its default C++11)
# ProvSQL v1.14.0
rm -rf provsql && cp -r $B/src/provsql provsql && cd provsql
export PATH=$P/bin:$PATH
export CPLUS_INCLUDE_PATH=$BOOST_INC:$P/include C_INCLUDE_PATH=$P/include LIBRARY_PATH=$BOOST_LIB:$P/lib
make -j16 PG_CONFIG=$P/bin/pg_config LDFLAGS_SL="-Wl,-rpath,$BOOST_LIB"
make install PG_CONFIG=$P/bin/pg_config
ls $P/lib/postgresql/provsql* $P/share/postgresql/extension/provsql* | head
$P/bin/postgres --version
