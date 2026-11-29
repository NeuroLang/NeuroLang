"""Run one chain: a system and a query over the sizes, 3 repeats each.

    python driver.py SYSTEM QUERY DATA_ROOT RESULTS_DIR [--sizes N N ...]

One process per run (``run_one.py``), threads limited to 1, address space
limited to 32 GiB (``RLIMIT_AS``), wall-clock limit 30 min.  A run is
``ok``, ``timeout``, ``oom`` (``MemoryError`` or an allocation failure, or
the kernel's kill) or ``error`` (anything else, with the end of stderr).  The
process wall time (interpreter start and imports included) and the peak
resident set (``wait4``) are recorded next to the in-process phase times.

Early stop (PROTOCOL.md): when the first repeat of a size is not ``ok``, the
other repeats and all larger sizes are not run.  Files
``SYSTEM_QUERY_n<N>_r<R>.json`` hold one run each.
"""

import json
import os
import resource
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TIMEOUT = 30 * 60
MEMORY = 32 * 2**30
REPEATS = 3
SIZES = [100, 316, 1000, 3162, 10000, 31623, 100000, 316228, 1000000]
ENV = {
    k: "1" for k in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    )
}


def limit():
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))


def classify(status, killed, stderr):
    if killed:
        return "timeout"
    sig = os.WTERMSIG(status) if os.WIFSIGNALED(status) else None
    if sig == signal.SIGKILL:
        return "oom"
    low = stderr.lower()
    if any(m in low for m in (
        "memoryerror", "memory allocation", "bad_alloc", "out of memory",
        "cannot allocate memory",
    )):
        return "oom"
    return "error"


def run(system, query, directory, out):
    err = out.with_suffix(".err")
    cmd = [sys.executable, "-W", "ignore", str(HERE / "run_one.py"),
           system, query, str(directory), str(out)]
    t0 = time.perf_counter()
    with open(err, "w") as f:
        proc = subprocess.Popen(
            cmd, stdout=f, stderr=subprocess.STDOUT, preexec_fn=limit,
            start_new_session=True, env={**os.environ, **ENV},
        )
        flag = threading.Event()

        def kill():
            flag.set()
            os.killpg(proc.pid, signal.SIGKILL)

        timer = threading.Timer(TIMEOUT, kill)
        timer.start()
        _, status, usage = os.wait4(proc.pid, 0)
        timer.cancel()
    wall = time.perf_counter() - t0
    stderr = err.read_text()[-2000:]
    ok = os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0 and out.exists()
    record = {
        "system": system, "query": query, "wall": wall,
        "max_rss_mb": usage.ru_maxrss / 1024,
        "status": "ok" if ok else classify(status, flag.is_set(), stderr),
    }
    if ok:
        record.update(json.load(open(out)))
        err.unlink()
    else:
        record["stderr_tail"] = stderr[-800:]
    return record


def main(system, query, root, results, sizes):
    root, results = Path(root), Path(results)
    results.mkdir(parents=True, exist_ok=True)
    if system == "problog":
        sys.path.insert(0, str(HERE))
        from run_one import problog_file
    for n in sizes:
        directory = root / f"n{n}"
        if system == "problog":
            problog_file(query, directory)
        for r in range(1, REPEATS + 1):
            out = results / f"{system}_{query}_n{n}_r{r}.json"
            record = run(system, query, directory, out.with_suffix(".run"))
            record["size"], record["repeat"] = n, r
            json.dump(record, open(out, "w"))
            print(system, query, n, r, record["status"],
                  f"{record['wall']:.1f}s {record['max_rss_mb']:.0f}MB",
                  flush=True)
            out.with_suffix(".run").unlink(missing_ok=True)
            if record["status"] != "ok":
                print("early stop:", record["status"], flush=True)
                return
    print("chain done", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    sizes = SIZES
    if "--sizes" in args:
        i = args.index("--sizes")
        sizes = [int(x) for x in args[i + 1:]]
        args = args[:i]
    main(*args[:4], sizes)
