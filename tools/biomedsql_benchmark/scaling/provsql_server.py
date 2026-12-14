"""A throw-away PostgreSQL + ProvSQL server, one per run (PROTOCOL.md,
amendment 3), used by ``run_one.py`` (system ``provsql``) and by the agent
arm of ``../probquery/provsql_agent.py``.

``Server()`` runs ``initdb`` into a fresh directory on the node's local disk
(``/tmp/nl_provsql_pg_<pid>``: never the NFS scratch), writes the settings
below, starts ``postgres`` as a child of this process (so it inherits this
process's ``RLIMIT_AS``; PostgreSQL forks one backend per connection, each
capped separately) and creates the extension.  ``stop()`` shuts it down and
waits for it (so the peak resident set of the backends reaches this
process's ``RUSAGE_CHILDREN``), then deletes the directory.  ``sweep(pid)``
kills any process left whose working directory is under the data directory
of the run process ``pid`` (backends call ``setsid``, so a ``killpg`` of the
run does not reach them; nor the knowledge compiler they start).

Settings, fixed by the amendment (everything else is PostgreSQL's and
ProvSQL's default): ``shared_preload_libraries = 'provsql'``; Unix socket in
the data directory, no TCP; ``max_parallel_workers_per_gather = 0`` and
``max_parallel_maintenance_workers = 0`` (one CPU); ``fsync``,
``synchronous_commit`` and ``full_page_writes`` off (a throw-away database
reloaded at every run: no durability, like the in-memory systems);
``provsql.tool_search_path`` = the directory of the ``d4`` binary;
``search_path`` with ``provsql`` (as the ProvSQL tutorial sets it).

The install prefix is ``BENCH_PG_PREFIX`` (default
``/scratch/dwasserm/nl_provsql/opt``).
"""

import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

PREFIX = Path(os.environ.get("BENCH_PG_PREFIX", "/scratch/dwasserm/nl_provsql/opt"))
SETTINGS = {
    "shared_preload_libraries": "'provsql'",
    "listen_addresses": "''",
    "max_parallel_workers_per_gather": "0",
    "max_parallel_maintenance_workers": "0",
    "fsync": "off",
    "synchronous_commit": "off",
    "full_page_writes": "off",
    "logging_collector": "off",
    "search_path": "'\"$user\", public, provsql'",
}


def data_dir(pid):
    return Path(tempfile.gettempdir()) / f"nl_provsql_pg_{pid}"


def sweep(pid):
    """Kill what is left of the server of run process *pid*; delete its
    directory. Returns the pids killed."""
    root = str(data_dir(pid))
    killed = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            cwd = os.readlink(p / "cwd")
        except OSError:
            continue
        if cwd.startswith(root):
            try:
                os.kill(int(p.name), signal.SIGKILL)
                killed.append(int(p.name))
            except OSError:
                pass
    if killed:
        time.sleep(1)
    shutil.rmtree(root, ignore_errors=True)
    return killed


class Server:
    def __init__(self, settings=None, template=None):
        """A new cluster (``initdb``), or a copy of the stopped cluster
        *template* (its settings are kept, but for the socket directory)."""
        self.dir = data_dir(os.getpid())
        shutil.rmtree(self.dir, ignore_errors=True)
        self.data = self.dir / "data"
        self.log = self.dir / "server.log"
        self.dir.mkdir(parents=True)
        if template is not None:
            shutil.copytree(template, self.data, symlinks=True)
            os.chmod(self.data, 0o700)
            with open(self.data / "postgresql.conf", "a") as f:
                f.write(f"unix_socket_directories = '{self.dir}'\n")
            self._start()
            return
        subprocess.run(
            [PREFIX / "bin/initdb", "-D", self.data, "-U", "postgres",
             "-A", "trust", "--no-sync", "-E", "UTF8", "--locale", "C"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
        )
        conf = {**SETTINGS, "unix_socket_directories": f"'{self.dir}'",
                "provsql.tool_search_path": f"'{PREFIX / 'bin'}'",
                **(settings or {})}
        with open(self.data / "postgresql.conf", "a") as f:
            for k, v in conf.items():
                f.write(f"{k} = {v}\n")
        self._start()

    @classmethod
    def from_data(cls, template):
        return cls(template=template)

    def _start(self):
        self.proc = subprocess.Popen(
            [PREFIX / "bin/postgres", "-D", self.data],
            stdout=open(self.log, "w"), stderr=subprocess.STDOUT,
        )
        self.conninfo = f"host={self.dir} dbname=postgres user=postgres"
        for _ in range(600):
            if self.proc.poll() is not None:
                raise RuntimeError("postgres did not start: " + self.log_tail())
            try:
                with self.connect() as c:
                    c.execute("CREATE EXTENSION IF NOT EXISTS provsql CASCADE")
                break
            except Exception:  # noqa: BLE001 (the server is starting)
                time.sleep(0.1)
        else:
            raise RuntimeError("postgres not ready: " + self.log_tail())

    def connect(self):
        import psycopg

        return psycopg.connect(self.conninfo, autocommit=True)

    def log_tail(self, n=1500):
        try:
            return self.log.read_text()[-n:]
        except OSError:
            return ""

    def stop(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)   # fast shutdown
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        shutil.rmtree(self.dir, ignore_errors=True)


def backend_peak_mb(conn):
    """The peak resident set (VmHWM) of the connection's backend, in MB."""
    pid = conn.execute("SELECT pg_backend_pid()").fetchone()[0]
    for line in open(f"/proc/{pid}/status"):
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024
    return None
