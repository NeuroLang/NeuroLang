"""The update of the checkout the REPL server runs from, and its service
(systemd, launchd)."""

import argparse
import getpass
import json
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

from .config import (
    HEALTH_PATH, DEFAULTS, DEFAULT_SITE, DEFAULT_UPLOADS, DEFAULT_MCP_RESULTS)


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


def find_uv() -> str:
    """Return the path of uv, or None: in the PATH, else where it installs
    itself (``~/.local/bin``, ``~/.cargo/bin``) for the user running the
    server and the owner of the checkout, else in /usr/local/bin or
    Homebrew's. A service has a short PATH (systemd's, or sudo's), which
    lacks the one the user's shell has."""
    import pwd

    homes = [Path.home()]
    try:
        homes.append(Path(pwd.getpwuid(CHECKOUT.stat().st_uid).pw_dir))
    except (KeyError, OSError):
        pass
    places = [home / sub for home in homes
              for sub in (".local/bin", ".cargo/bin")]
    places += [Path("/usr/local/bin"), Path("/opt/homebrew/bin")]
    return shutil.which("uv") or shutil.which(
        "uv", path=os.pathsep.join(map(str, places)))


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
        uv = find_uv()
        if uv is None:
            raise ValueError("The update needs uv, which the server's PATH "
                             "lacks, as do the places it installs to: put "
                             "it in the PATH of the service (--daemon "
                             "reinstall, with uv in the PATH)")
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
# manager, or a launchd agent on macOS; or, run as another user
# (--service-user), a unit of the system.
SERVICE = "neurolang-repl"


LAUNCHD_LABEL = "org.neurolang.repl"


SYSTEM_UNITS = Path("/etc/systemd/system")


def service_file(system: bool = False) -> Path:
    """Return the file of the service of this user, or of the *system*."""
    if system:
        return SYSTEM_UNITS / f"{SERVICE}.service"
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
    say, with no browser and absolute paths."""
    python = args.python or interpreter()
    if os.sep not in python:  # a name, in the PATH
        python = shutil.which(python) or sys.exit(
            f"--python {python}: no such program in the PATH")
    python = str(Path(python).absolute())
    if args.config:  # the file says it all, as it will when it changes
        return [python, "-m", "serve_repl", "--no-browser", "--config",
                str(args.config.resolve()),
                *(["--allow-root"] if args.allow_root else [])]
    command = [
        python, "-m", "serve_repl", "--no-browser",
        "--host", args.host, "--port", str(args.port),
        "--site", str(args.site.resolve()),
        "--data-dir", str(args.data_dir.resolve()),
        "--resolution", str(args.resolution),
    ]
    for engine in args.engines or ():
        command += ["--engine", engine]
    for name in args.server_names or ():
        command += ["--server-name", name]
    if args.default_engine:
        command += ["--default-engine", args.default_engine]
    command += ["--light"] if args.light else []
    command += [] if args.prepare else ["--no-prepare"]
    command += [] if args.preload_embeddings else ["--no-preload-embeddings"]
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
    command += ["--allow-root"] if args.allow_root else []
    if args.secure_cookie:
        command += ["--secure-cookie"]
    command += ["--hsts-seconds", str(args.hsts_seconds),
                "--login-attempts", str(args.login_attempts),
                "--address-login-attempts", str(args.address_login_attempts),
                "--login-window-minutes", str(args.login_window_minutes)]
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
    one installing it, so that it finds the same programs and uv (the
    update needs it), and the virtual environment of *python*, if it is
    one's."""
    path = os.environ.get("PATH", os.defpath)
    uv = find_uv()  # which the update runs: kept in the PATH it has
    if uv and str(Path(uv).parent) not in path.split(os.pathsep):
        path += os.pathsep + str(Path(uv).parent)
    environment = {"PATH": path}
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


def systemd_unit(command: list, directory: Path, user: str = None) -> str:
    """Return the systemd unit running *command* in *directory*: of the
    user manager, or, as *user*, of the system, which may bind a port
    below 1024 (443) and nothing more of root's."""
    run = " ".join(map(systemd_quote, command))
    environment = "".join(
        f"Environment={systemd_quote(f'{name}={value}', '$')}\n"
        for name, value in service_environment(command[0]).items()
    )
    directory = str(directory).replace("%", "%%")
    as_user = (
        f"User={user}\n"
        "AmbientCapabilities=CAP_NET_BIND_SERVICE\n"
        "CapabilityBoundingSet=CAP_NET_BIND_SERVICE\n"
        "NoNewPrivileges=yes\n"
    ) if user else ""
    # A process killed for memory (a session's query, the builder) does not
    # stop the server, as systemd's default (OOMPolicy=stop) would: the
    # server tells the session, and the others go on.
    return (
        "[Unit]\n"
        "Description=The NeuroLang REPL (neurolang-repl-serve)\n"
        f"{'Wants=network-online.target' + chr(10) if user else ''}"
        "After=network-online.target\n\n"
        "[Service]\n"
        f"ExecStart={run}\n"
        f"WorkingDirectory={directory}\n"
        f"{as_user}"
        f"{environment}"
        "Restart=on-failure\n"
        "RestartSec=5\n"
        "OOMPolicy=continue\n\n"
        "[Install]\n"
        f"WantedBy={'multi-user' if user else 'default'}.target\n"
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


def manager(system: bool = False) -> list:
    """Return the command of the service manager, systemctl --user (of
    the *system*: systemctl), or launchctl on macOS; stop, telling why,
    if this machine lacks it."""
    command = (["launchctl"] if sys.platform == "darwin"
               else ["systemctl"] if system else ["systemctl", "--user"])
    if shutil.which(command[0]) is None:
        sys.exit(f"--daemon needs {command[0]}, which this machine lacks")
    return command


def service_manager(*args, check=True, system: bool = False):
    """Run the service manager (of the *system*) with *args*."""
    subprocess.run([*manager(system), *args], check=check)


def installed_services() -> list:
    """Return which services of the REPL are installed: False for this
    user's, True for the system's."""
    return [system for system in (False, True)
            if service_file(system).exists()]


# What the service imports, and the extras of the workspace that have it.
SERVICE_IMPORTS = "serve_repl"


LOCAL_IMPORTS = "neurolang_apps.utils.tui.local_backend"


LOCAL_EXTRAS = "--extra apps --extra tui --extra llm"


DASHBOARD_IMPORTS = "datasette, datasette_vega"


def run_as(user: str = None) -> dict:
    """Return the options of :func:`subprocess.run` that run a process as
    *user*, with their groups and none of root's; none if *user* is None."""
    if user is None:
        return {}
    import pwd

    gid = pwd.getpwnam(user).pw_gid
    return {"user": user, "group": gid,
            "extra_groups": os.getgrouplist(user, gid)}


def args_of_user(args, home: str):
    """Return *args* as the service of a user of home *home* reads them:
    a default under ``~``, which was expanded for the one installing, is
    under *home*."""
    moved = argparse.Namespace(**vars(args))
    for name, default in (("site", DEFAULT_SITE),
                          ("uploads_dir", DEFAULT_UPLOADS),
                          ("mcp_results_dir", DEFAULT_MCP_RESULTS)):
        if getattr(args, name) is default:  # not one that was given
            under = DEFAULTS[name].partition("/")[2]
            setattr(moved, name, Path(home) / under)
    return moved


def check_service_python(command: list, dashboard: bool = False,
                         user: str = None) -> None:
    """Stop, telling which extras to install with, if the Python of the
    service *command* cannot import what it serves with (its *dashboard*'s
    too), run as the service's *user* if given."""
    modules = f"{SERVICE_IMPORTS}, {LOCAL_IMPORTS}" + \
        (f", {DASHBOARD_IMPORTS}" if dashboard else "")
    extras = LOCAL_EXTRAS + (" --extra dashboard" if dashboard else "")
    result = subprocess.run(
        [command[0], "-c", f"import {modules}"], capture_output=True,
        text=True, env=service_environment(command[0]), cwd="/",
        **run_as(user),
    )
    if result.returncode:
        error = (result.stderr.strip().splitlines() or ["?"])[-1]
        sys.exit(
            f"The Python of the service, {command[0]}, cannot serve"
            f"{f' as {user}' if user else ''}: "
            f"{error}. Install it from the environment that has what it "
            f"needs: uv run {extras} "
            "neurolang-repl-serve --daemon install ..."
        )


def service_paths(args) -> list:
    """Return what the server reads (``r``: its files and its working
    directory) and writes (``w``: the folders of the users file, rewritten
    whole, and its requests; the databases and their folders; the site,
    the uploads', the MCP results' and the data's), as (path, ``r`` or
    ``w``)."""
    read = [args.config, args.cert, args.key, args.key_password_file,
            args.password_file, args.env_file, args.orcid, args.secrets,
            args.users]
    written = [args.users, args.feedback_db, args.activity_db]
    paths = [(Path(p).resolve(), "r") for p in read if p is not None]
    paths += [(Path(p).resolve().parent, "w") for p in written
              if p is not None]
    paths += [(Path(p).resolve(), "w")
              for p in (args.feedback_db, args.activity_db)
              if p is not None and Path(p).exists()]
    paths.append((Path.cwd(), "r"))
    for folder in (args.site, args.uploads_dir if args.users else None,
                   args.mcp_results_dir if args.mcp else None,
                   args.data_dir):
        if folder is not None:  # or the folder it will be made in
            folder = Path(folder).resolve()
            while not folder.exists() and folder != folder.parent:
                folder = folder.parent
            paths.append((folder, "w"))
    return paths


def check_service_files(python: str, args, user: str) -> None:
    """Stop, telling which, if the service's *user* cannot read a file of
    the server or write in one of its folders (:func:`service_paths`)."""
    paths = [[str(path), mode] for path, mode in service_paths(args)]
    script = (
        "import json, os, sys\n"
        "for path, mode in json.loads(sys.argv[1]):\n"
        "    need = os.R_OK | (os.W_OK if mode == 'w' else 0)\n"
        "    need |= os.X_OK if os.path.isdir(path) else 0\n"
        "    if not os.access(path, need):\n"
        "        print(f'{path} ({\"write in\" if mode == \"w\" else"
        " \"read\"})')\n"
    )
    result = subprocess.run([python, "-I", "-c", script, json.dumps(paths)],
                            capture_output=True, text=True, cwd="/",
                            **run_as(user))
    lacking = result.stdout.split("\n")[:-1] or (
        [result.stderr.strip()] if result.returncode else [])
    if lacking:
        sys.exit(f"The service's user {user} cannot: "
                 + "; ".join(lacking) + ". Give them to it (chown, chmod) "
                 "and install again")


def install_service(command: list, user: str = None) -> None:
    """Install the service running *command* (as *user*, a service of the
    system), start it and enable it at login (at boot); if the service
    manager fails, remove it and stop, telling so."""
    system = user is not None
    path = service_file(system)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if system:
            path.write_text(systemd_unit(command, Path.cwd(), user))
            service_manager("daemon-reload", system=True)
            service_manager("enable", "--now", SERVICE, system=True)
            where = (f"journalctl -u {SERVICE} shows its log; it runs as "
                     f"{user} from boot")
        elif sys.platform == "darwin":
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
        remove_service(system)
        sys.exit(f"{shlex.join(error.cmd)} failed (exit status "
                 f"{error.returncode}): the service is not installed")
    print(f"Installed {path}, running {command[0]}: the REPL serves at "
          f"login; {where}", flush=True)


def remove_service(system: bool = False) -> None:
    """Stop the service (of the *system*), disable it and remove its file,
    if installed."""
    path = service_file(system)
    if not path.exists():
        print("No service of the REPL is installed", flush=True)
        return
    if sys.platform == "darwin" and not system:
        service_manager("bootout", f"gui/{os.getuid()}/{LAUNCHD_LABEL}",
                        check=False)
        path.unlink()
    else:
        service_manager("disable", "--now", SERVICE, check=False,
                        system=system)
        path.unlink()
        service_manager("daemon-reload", check=False, system=system)
    print(f"Removed {path}", flush=True)


def service_status() -> None:
    """Tell whether the service runs, since when, how often it restarted
    and how its last run ended, as its service manager says."""
    installed = installed_services()
    if not installed:
        print("No service of the REPL is installed", flush=True)
        return
    system = installed[-1]  # the system's, if both
    if sys.platform == "darwin" and not system:
        result = subprocess.run(
            [*manager(), "print", f"gui/{os.getuid()}/{LAUNCHD_LABEL}"],
            capture_output=True, text=True)
        lines = [line.strip() for line in result.stdout.splitlines()
                 if line.strip().startswith(
                     ("state =", "pid =", "runs =", "last exit code ="))]
        log = f"~/Library/Logs/{SERVICE}.log"
    else:
        result = subprocess.run(
            [*manager(system), "show", SERVICE, "--property", "ActiveState,"
             "SubState,ActiveEnterTimestamp,NRestarts,MainPID,"
             "ExecMainStatus,Result,User"],
            capture_output=True, text=True)
        lines = result.stdout.strip().splitlines()
        log = f"journalctl {'' if system else '--user '}-u {SERVICE} -n 80"
    for line in lines or [result.stderr.strip() or "no answer"]:
        print(line, flush=True)
    print(f"Its log: {log}; whether it serves: GET {HEALTH_PATH}",
          flush=True)
