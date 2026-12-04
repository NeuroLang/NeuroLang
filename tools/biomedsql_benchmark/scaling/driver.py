"""Run one chain: a system, an option set and a query over the sizes.

    python driver.py SYSTEM CONFIG_JSON QUERY DATA_ROOT RESULTS_DIR \
        [--sizes N ...] [--anchors real realscaled] [--dev]

Protocol of PROTOCOL.md (amendment 1):

* one process per run (``run_one.py``), threads limited to 1, address space
  limited to 32 GiB (``RLIMIT_AS``), wall-clock limit 30 min;
* ProvSQL (amendment 3): the run starts its own PostgreSQL server as a child
  (``provsql_server.py``), so the address-space cap applies to the server and
  to each backend; after the run every process left in its data directory is
  killed (``swept_pids``);
* every (size) has 3 repeats.  When a repeat is not ``ok`` the size is the
  *failing size*: the 3 repeats are completed, one more run is made at double
  the caps (64 GiB, 2 h, file suffix ``_cap2``, reported separately) and the
  chain stops;
* the real-data anchors (``real``, ``realscaled``) run after the sweep, 3
  repeats, when their number of uncertain tuples is at most that of the
  failing size (or the sweep finished); no ``cap2`` run;
* ``--dev``: the tuning runs of the amendment, one repeat per size, the chain
  stops at the first failure (no ``cap2`` run).

A run is ``ok``, ``timeout``, ``oom`` (``MemoryError``, an allocation failure
including pysdd's ``calloc failed``, or the kernel's kill) or ``error``
(anything else, with the end of stderr).  The process wall time, the peak
resident set (``wait4``), the node, its load before the run and the versions
are recorded next to the in-process phase times.  Files
``SYSTEM_CONFIG_QUERY_SIZE_R<R>[_cap2].json`` hold one run each.
"""

import functools
import json
import os
import platform
import resource
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
TIMEOUT = 30 * 60
MEMORY = 32 * 2**30
CAP2 = (2 * 3600, 64 * 2**30)
REPEATS = 3
SIZES = [100, 316, 1000, 3162, 10000, 31623, 100000, 316228, 1000000]
ANCHORS = ["real", "realscaled"]
ENV = {
    k: "1" for k in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    )
}
OOM_MARKERS = (
    "memoryerror", "memory allocation", "bad_alloc", "out of memory",
    "cannot allocate memory", "calloc failed", "malloc failed",
)


def limit(memory):
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))


def classify(status, killed, stderr):
    if killed:
        return "timeout"
    if os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL:
        return "oom"
    if any(m in stderr.lower() for m in OOM_MARKERS):
        return "oom"
    return "error"


def environment():
    def version(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    cpu = ""
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo")
                   if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {
        "node": socket.gethostname(), "cpu": cpu,
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "slurm_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "python": platform.python_version(),
        "problog": version("problog"), "pysdd": version("pysdd"),
        "scallopy": version("scallopy"), "polars": version("polars"),
        "numpy": version("numpy"), "pandas": version("pandas"),
        "neurolang_commit": os.environ.get("BENCH_NEUROLANG_SHA"),
        "code_commit": os.environ.get("BENCH_CODE_SHA"),
        "grammar_cache": os.environ.get("BENCH_GRAMMAR_CACHE"),
    }


def run(system, cfg, query, directory, out, timeout=TIMEOUT, memory=MEMORY):
    err = out.with_suffix(".err")
    cmd = [sys.executable, "-W", "ignore", str(HERE / "run_one.py"),
           system, query, str(directory), str(out), json.dumps(cfg)]
    load = os.getloadavg()[0]
    t0 = time.perf_counter()
    with open(err, "w") as f:
        proc = subprocess.Popen(
            cmd, stdout=f, stderr=subprocess.STDOUT,
            preexec_fn=functools.partial(limit, memory),
            start_new_session=True, env={**os.environ, **ENV},
        )
        flag = threading.Event()

        def kill():
            flag.set()
            os.killpg(proc.pid, signal.SIGKILL)

        timer = threading.Timer(timeout, kill)
        timer.start()
        _, status, usage = os.wait4(proc.pid, 0)
        timer.cancel()
    wall = time.perf_counter() - t0
    swept = []
    if system == "provsql":
        # backends call setsid: kill what the run's group kill missed
        from provsql_server import sweep
        swept = sweep(proc.pid)
    stderr = err.read_text()[-2000:]
    ok = os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0 and out.exists()
    record = {
        "system": system, "query": query, "wall": wall,
        "max_rss_mb": usage.ru_maxrss / 1024, "load_before": load,
        "caps": {"timeout_s": timeout, "memory_gib": memory / 2**30},
        "status": "ok" if ok else classify(status, flag.is_set(), stderr),
    }
    if system == "provsql":
        record["swept_pids"] = swept
    if ok:
        record.update(json.load(open(out)))
        err.unlink()
    else:
        record["stderr_tail"] = stderr[-800:]
    return record


def safe(text):
    return re.sub(r"[^A-Za-z0-9_.=,+-]", "_", text)


def main(system, cfg, query, root, results, sizes, anchors, dev):
    sys.path.insert(0, str(HERE))
    from queries import uncertain_rows
    from run_one import config_id, problog_file

    cfg = json.loads(cfg) if cfg else {}
    name = config_id(system, cfg)
    root, results = Path(root), Path(results)
    results.mkdir(parents=True, exist_ok=True)
    env = environment()
    repeats = 1 if dev else REPEATS

    def one(size, r, cap2=False):
        directory = root / (f"n{size}" if isinstance(size, int) else size)
        if system == "problog":
            problog_file(query, directory)
        stem = f"{system}_{safe(name)}_{query}_{size}_r{r}" + ("_cap2" if cap2 else "")
        out = results / f"{stem}.json"
        record = run(system, cfg, query, directory, out.with_suffix(".run"),
                     *(CAP2 if cap2 else ()))
        record.update(size=size, repeat=r, cap2=cap2, config=name,
                      options=cfg, env=env)
        json.dump(record, open(out, "w"))
        print(system, name, query, size, f"r{r}", "cap2" if cap2 else "",
              record["status"], f"{record['wall']:.1f}s",
              f"{record['max_rss_mb']:.0f}MB", flush=True)
        out.with_suffix(".run").unlink(missing_ok=True)
        return record["status"]

    failed = None
    for n in sizes:
        statuses = []
        for r in range(1, repeats + 1):
            statuses.append(one(n, r))
        if any(s != "ok" for s in statuses):
            failed = n
            if not dev:
                one(n, 1, cap2=True)
            print("stop:", statuses, flush=True)
            break
    if dev:
        return
    limit_tuples = (
        uncertain_rows(query, root / f"n{failed}") if failed else None)
    for a in anchors:
        t = uncertain_rows(query, root / a)
        if limit_tuples is not None and t > limit_tuples:
            print("anchor", a, "not run: more tuples than the failing size",
                  flush=True)
            continue
        for r in range(1, REPEATS + 1):
            one(a, r)
    print("chain done", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    sizes, anchors, dev = SIZES, ANCHORS, False
    if "--dev" in args:
        dev = True
        args.remove("--dev")
    if "--anchors" in args:
        i = args.index("--anchors")
        anchors = args[i + 1:]
        args = args[:i]
    if "--sizes" in args:
        i = args.index("--sizes")
        sizes = [int(x) for x in args[i + 1:]]
        args = args[:i]
    main(*args[:5], sizes, [] if dev else anchors, dev)
