"""The service that runs the server, of the user's service manager."""

import getpass
import os
import plistlib
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path


from .config import (
    HEALTH_PATH,
)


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
                    str(args.max_guest_sessions)]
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
