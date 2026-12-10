"""The update of the checkout the REPL server runs from, and its service
(systemd, launchd)."""

import getpass
import os
import plistlib
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from .config import HEALTH_PATH


# The checkout the server runs from, which the console's update brings to
# the upstream of its branch (origin/master), and the project whose
# extras installed the update keeps.
CHECKOUT = Path(__file__).resolve().parents[2]


WORKSPACE = "neurolang-workspace"


def _run(command: list, env=None, label=None) -> str:
    """Return the output of *command*, run in the checkout; a failure is a
    ValueError telling its errors, as those of *label* (else the program's
    and its first word)."""
    done = subprocess.run(command, cwd=CHECKOUT, capture_output=True,
                          text=True, env=env)
    if done.returncode:
        label = label or " ".join([Path(command[0]).name, next(
            (w for w in command[1:] if w[:1] != "-" and "=" not in w), "")])
        errors = (done.stderr or done.stdout).strip()[-2000:]
        raise ValueError(f"{label.strip()} failed: {errors}")
    return done.stdout.strip()


def _git(*args: str) -> str:
    """Run git in the checkout, which it trusts if the server runs as
    another user than the checkout's (the service's root)."""
    return _run(["git", "-c", f"safe.directory={CHECKOUT}", *args])


def update_check() -> dict:
    """Fetch the upstream of the checkout's branch (origin/master); tell
    the checkout's commit, its commits the checkout lacks, newest first,
    and whether the checkout has changes of its own."""
    if not (CHECKOUT / ".git").exists():
        raise ValueError(f"The server runs from no git checkout: {CHECKOUT}")
    upstream = _git("rev-parse", "--abbrev-ref", "--symbolic-full-name",
                    "@{u}")
    remote, _, branch = upstream.partition("/")
    try:
        _git("fetch", "--quiet", remote, branch)
    finally:
        _give_back(CHECKOUT / _git("rev-parse", "--git-common-dir"))
    return {
        "head": _git("log", "-1", "--format=%h %s"), "upstream": upstream,
        "new": _git("log", "--format=%h %s", "HEAD..@{u}").splitlines(),
        "changed": bool(_git("status", "--porcelain",
                             "--untracked-files=no")),
    }


# Whether an update runs (one at a time), and what checks that the server,
# updated, starts: its options as now, its sessions' module.
UPDATING = threading.Lock()


STARTS = ("import sys, serve_repl, neurolang_apps.utils.tui.sessions; "
          "serve_repl.parse_args(sys.argv[1:])")


def update() -> dict:
    """Bring the checkout to its upstream, if it moved, by a fast-forward,
    and the server's environment to the lock, with the extras it has;
    then check that the server starts, else bring both back. Return what
    :func:`update_check` told before."""
    if not UPDATING.acquire(blocking=False):
        raise ValueError("An update is running")
    try:
        check = update_check()
        if not check["new"]:
            return check
        if check["changed"]:
            raise ValueError("The checkout has changes of its own: update "
                             "it by hand")
        uv = shutil.which("uv")
        if uv is None:
            raise ValueError("The update needs uv, which the server's PATH "
                             "lacks")
        env = dict(os.environ)
        if sys.prefix != sys.base_prefix:  # the server's, wherever it is
            env["UV_PROJECT_ENVIRONMENT"] = sys.prefix
        # --inexact: what the lock does not name stays (installed by hand)
        sync = [uv, "sync", "--frozen", "--inexact",
                *(f"--extra={extra}" for extra in installed_extras())]
        before = _git("rev-parse", "HEAD")
        try:
            _git("merge", "--ff-only", "--quiet", "@{u}")
            _run(sync, env)
            path = os.pathsep.join(filter(None, [
                str(CHECKOUT / "tools"), env.get("PYTHONPATH")]))
            _run([sys.executable, "-c", STARTS, *sys.argv[1:]],
                 {**env, "PYTHONPATH": path}, "the updated server's start")
        except ValueError as error:
            _git("reset", "--hard", "--quiet", before)
            _run(sync, env)
            raise ValueError(f"{error}\nThe checkout and its environment "
                             f"are back at {before[:8]}") from error
        finally:
            _give_back(CHECKOUT)
        return check
    finally:
        UPDATING.release()


def installed_extras(project: str = WORKSPACE) -> list:
    """Return the extras of *project* installed in this environment (all
    their packages are, those of their extras too)."""
    from importlib import metadata

    def installed(name, extra=None):
        try:
            requires = metadata.requires(name) or []
        except metadata.PackageNotFoundError:
            return False
        if extra is None:
            return True
        marker = re.compile(rf"""extra\s*==\s*["']{re.escape(extra)}["']""")
        own = [re.match(r"\s*([\w.-]+)\s*(?:\[([^\]]*)\])?", line).groups()
               for line in requires if marker.search(line)]
        return bool(own) and all(
            installed(name) and all(installed(name, e.strip())
                                    for e in (extras or "").split(",")
                                    if e.strip())
            for name, extras in own)

    try:
        offered = metadata.metadata(project).get_all("Provides-Extra") or []
    except metadata.PackageNotFoundError:
        return []
    return [extra for extra in offered if installed(project, extra)]


def _give_back(directory: Path) -> None:
    """Give the files of *directory* back to the checkout's owner, if the
    server runs as root and wrote some: its owner's git and uv change them
    again."""
    owner = CHECKOUT.stat()
    if os.geteuid() != 0 or owner.st_uid == 0:
        return
    for path in [directory, *directory.rglob("*")]:
        os.lchown(path, owner.st_uid, owner.st_gid)


# The service running the server, of this user: a unit of systemd's user
# manager, or a launchd agent on macOS.
SERVICE = "neurolang-repl"


LAUNCHD_LABEL = "org.neurolang.repl"


def service_file() -> Path:
    """Return the file of the service of this user."""
    if sys.platform == "darwin":
        return (Path.home() / "Library" / "LaunchAgents"
                / f"{LAUNCHD_LABEL}.plist")
    return (Path.home() / ".config" / "systemd" / "user"
            / f"{SERVICE}.service")


def interpreter() -> str:
    """Return the Python of this environment: that of its virtual one
    (uv's .venv), whose ``bin/python`` is a link to the Python it was made
    from, which ``sys.executable`` may name instead, without its packages."""
    venv = Path(sys.prefix) / "bin" / "python"
    if sys.prefix != sys.base_prefix and venv.exists():
        return str(venv)
    return sys.executable


def service_command(args) -> list:
    """Return the command the service runs: this one serving as *args*
    say, with no browser, nothing to build again and absolute paths."""
    python = args.python or interpreter()
    if os.sep not in python:  # a name, in the PATH
        python = shutil.which(python) or sys.exit(
            f"--python {python}: no such program in the PATH")
    python = str(Path(python).absolute())
    if args.config:  # the file says it all, as it will when it changes
        return [python, "-m", "serve_repl", "--no-browser", "--config",
                str(args.config.resolve())]
    command = [
        python, "-m", "serve_repl", "--no-browser",
        "--host", args.host, "--port", str(args.port),
        "--site", str(args.site.resolve()),
        "--embeddings", str(args.embeddings.resolve()),
        "--downloads", str(args.downloads.resolve()),
    ]
    for engine in args.engines or ():
        command += ["--engine", engine]
    for name in args.server_names or ():
        command += ["--server-name", name]
    if args.local:
        command += ["--local", "--data-dir", str(args.data_dir.resolve()),
                    "--resolution", str(args.resolution)]
        if args.default_engine:
            command += ["--default-engine", args.default_engine]
        command += ["--light"] if args.light else []
        command += [] if args.prepare else ["--no-prepare"]
        command += [] if args.preload_embeddings else [
            "--no-preload-embeddings"]
        command += [] if args.prebuild else ["--no-prebuild"]
        command += ["--prebuild-reserve", str(args.prebuild_reserve)]
    command += ["--max-upload-mb", str(args.max_upload_mb),
                "--max-uploads-mb", str(args.max_uploads_mb)]
    if args.users:
        command += ["--max-sessions", str(args.max_sessions),
                    "--idle-minutes", str(args.idle_minutes),
                    "--query-minutes", str(args.query_minutes),
                    "--session-memory-mb", str(args.session_memory_mb),
                    "--uploads-dir", str(args.uploads_dir.resolve())]
        if args.mcp:
            command += ["--mcp", "--mcp-results-dir",
                        str(args.mcp_results_dir.resolve())]
        if args.max_running:
            command += ["--max-running", str(args.max_running)]
    if args.secure_cookie:
        command += ["--secure-cookie"]
    if args.dashboard:
        command += ["--dashboard"]
    if args.unconfined:
        command += ["--unconfined"]
    if args.guests:
        command += ["--guests", "--max-guest-sessions",
                    str(args.max_guest_sessions), "--max-all-guest-sessions",
                    str(args.max_all_guest_sessions), "--guest-questions",
                    str(args.guest_questions)]
    if args.notify_email:
        command += ["--notify-email", args.notify_email, "--smtp-host",
                    args.smtp_host, "--smtp-port", str(args.smtp_port)]
    for option, value in (("--pr", args.pr), ("--run-id", args.run_id)):
        if value is not None:
            command += [option, str(value), "--repo", args.repo]
    for option, path in (
        ("--cert", args.cert), ("--key", args.key),
        ("--key-password-file", args.key_password_file),
        ("--password-file", args.password_file), ("--env-file", args.env_file),
        ("--users", args.users), ("--feedback-db", args.feedback_db),
        ("--orcid", args.orcid), ("--secrets", args.secrets),
        ("--activity-db", args.activity_db),
    ):
        if path is not None:
            command += [option, str(path.resolve())]
    return command


def service_environment(python: str) -> dict:
    """Return the variables of the service's environment: the PATH of the
    one installing it, so that it finds the same programs (gh...), and the
    virtual environment of *python*, if it is one's."""
    environment = {"PATH": os.environ.get("PATH", os.defpath)}
    venv = Path(python).parent.parent
    if (venv / "pyvenv.cfg").is_file():
        environment["VIRTUAL_ENV"] = str(venv)
    return environment


def systemd_quote(word: str, dollar: str = "$$") -> str:
    """Return *word* as systemd reads it back: in double quotes, its
    backslashes and quotes escaped, its specifiers (%) and, in ExecStart,
    variables ($, as *dollar*) not expanded."""
    for character, escaped in (("\\", "\\\\"), ('"', '\\"'), ("%", "%%"),
                               ("$", dollar)):
        word = word.replace(character, escaped)
    return f'"{word}"'


def systemd_unit(command: list, directory: Path) -> str:
    """Return the systemd unit running *command* in *directory*."""
    run = " ".join(map(systemd_quote, command))
    environment = "".join(
        f"Environment={systemd_quote(f'{name}={value}', '$')}\n"
        for name, value in service_environment(command[0]).items()
    )
    directory = str(directory).replace("%", "%%")
    # A process killed for memory (a session's query, the builder) does not
    # stop the server, as systemd's default (OOMPolicy=stop) would: the
    # server tells the session, and the others go on.
    return (
        "[Unit]\n"
        "Description=The NeuroLang REPL (neurolang-repl-serve)\n"
        "After=network-online.target\n\n"
        "[Service]\n"
        f"ExecStart={run}\n"
        f"WorkingDirectory={directory}\n"
        f"{environment}"
        "Restart=on-failure\n"
        "RestartSec=5\n"
        "OOMPolicy=continue\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def launchd_plist(command: list, directory: Path) -> bytes:
    """Return the launchd agent running *command* in *directory*."""
    log = str(Path.home() / "Library" / "Logs" / f"{SERVICE}.log")
    return plistlib.dumps({
        "Label": LAUNCHD_LABEL, "ProgramArguments": command,
        "WorkingDirectory": str(directory), "RunAtLoad": True,
        "EnvironmentVariables": service_environment(command[0]),
        "KeepAlive": {"SuccessfulExit": False},
        "StandardOutPath": log, "StandardErrorPath": log,
    })


def manager() -> list:
    """Return the command of the service manager, systemctl --user, or
    launchctl on macOS; stop, telling why, if this machine lacks it."""
    command = (["launchctl"] if sys.platform == "darwin"
               else ["systemctl", "--user"])
    if shutil.which(command[0]) is None:
        sys.exit(f"--daemon needs {command[0]}, which this machine lacks")
    return command


def service_manager(*args, check=True):
    """Run the service manager with *args*."""
    subprocess.run([*manager(), *args], check=check)


# What the service imports, by mode, and the extras of the workspace that
# have it.
SERVICE_IMPORTS = "serve_repl"


LOCAL_IMPORTS = "neurolang_apps.utils.tui.local_backend"


LOCAL_EXTRAS = "--extra apps --extra tui --extra llm"


DASHBOARD_IMPORTS = "datasette, datasette_vega"


def check_service_python(command: list, local: bool,
                         dashboard: bool = False) -> None:
    """Stop, telling which extras to install with, if the Python of the
    service *command* cannot import what it serves with (its *dashboard*'s
    too)."""
    modules = SERVICE_IMPORTS + (f", {LOCAL_IMPORTS}" if local else "") + \
        (f", {DASHBOARD_IMPORTS}" if dashboard else "")
    extras = (LOCAL_EXTRAS if local else "--extra apps") + \
        (" --extra dashboard" if dashboard else "")
    result = subprocess.run(
        [command[0], "-c", f"import {modules}"], capture_output=True,
        text=True, env=service_environment(command[0]), cwd="/",
    )
    if result.returncode:
        error = (result.stderr.strip().splitlines() or ["?"])[-1]
        sys.exit(
            f"The Python of the service, {command[0]}, cannot serve: "
            f"{error}. Install it from the environment that has what it "
            f"needs: uv run {extras} "
            "neurolang-repl-serve --daemon install ..."
        )


def install_service(command: list) -> None:
    """Install the service running *command*, start it and enable it at
    login; if the service manager fails, remove it and stop, telling so."""
    path = service_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if sys.platform == "darwin":
            path.write_bytes(launchd_plist(command, Path.cwd()))
            # The bootout of a reinstall ends after it returns: until then
            # the bootstrap fails (error 5).
            for attempt in range(10):
                try:
                    service_manager("bootstrap", f"gui/{os.getuid()}",
                                    str(path))
                    break
                except subprocess.CalledProcessError:
                    if attempt == 9:
                        raise
                    time.sleep(0.5)
            where = f"its log is {Path.home() / 'Library/Logs' / SERVICE}.log"
        else:
            path.write_text(systemd_unit(command, Path.cwd()))
            service_manager("daemon-reload")
            service_manager("enable", "--now", SERVICE)
            where = (f"journalctl --user -u {SERVICE} shows its log; it "
                     "stops at logout unless: loginctl enable-linger "
                     f"{getpass.getuser()}")
    except subprocess.CalledProcessError as error:
        remove_service()
        sys.exit(f"{shlex.join(error.cmd)} failed (exit status "
                 f"{error.returncode}): the service is not installed")
    print(f"Installed {path}, running {command[0]}: the REPL serves at "
          f"login; {where}", flush=True)


def remove_service() -> None:
    """Stop the service, disable it and remove its file, if installed."""
    path = service_file()
    if not path.exists():
        print("No service of the REPL is installed", flush=True)
        return
    if sys.platform == "darwin":
        service_manager("bootout", f"gui/{os.getuid()}/{LAUNCHD_LABEL}",
                        check=False)
        path.unlink()
    else:
        service_manager("disable", "--now", SERVICE, check=False)
        path.unlink()
        service_manager("daemon-reload", check=False)
    print(f"Removed {path}", flush=True)


def service_status() -> None:
    """Tell whether the service runs, since when, how often it restarted
    and how its last run ended, as its service manager says."""
    if not service_file().exists():
        print("No service of the REPL is installed", flush=True)
        return
    if sys.platform == "darwin":
        result = subprocess.run(
            [*manager(), "print", f"gui/{os.getuid()}/{LAUNCHD_LABEL}"],
            capture_output=True, text=True)
        lines = [line.strip() for line in result.stdout.splitlines()
                 if line.strip().startswith(
                     ("state =", "pid =", "runs =", "last exit code ="))]
        log = f"~/Library/Logs/{SERVICE}.log"
    else:
        result = subprocess.run(
            [*manager(), "show", SERVICE, "--property", "ActiveState,"
             "SubState,ActiveEnterTimestamp,NRestarts,MainPID,"
             "ExecMainStatus,Result"],
            capture_output=True, text=True)
        lines = result.stdout.strip().splitlines()
        log = f"journalctl --user -u {SERVICE} -n 80"
    for line in lines or [result.stderr.strip() or "no answer"]:
        print(line, flush=True)
    print(f"Its log: {log}; whether it serves: GET {HEALTH_PATH}",
          flush=True)
