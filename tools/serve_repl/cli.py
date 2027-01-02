"""The command line of the REPL server: its options, users, daemon and main."""

import argparse
import functools
import getpass
import importlib.util
import os
import signal
import sys
import time
import webbrowser
from pathlib import Path

from . import orcid
from .config import (
    DEFAULTS, DEFAULT_SITE, CLAUDE_CODE, DEFAULT_UPLOADS, DEFAULT_MCP_RESULTS,
    read_password, read_config, read_secrets, read_env_file, endpoints_path)
from .preparation import (
    bundle_engines, prepare_engines, Preparation, prepare_local_site,
    engines_path, feedback_target, AllowedEndpoints)
from .accounts import hash_password, Users
from .assistant import server_key_names, users_assistants, default_assistant
from .sessions import session_identity
from .service import (
    service_file,
    service_command,
    manager,
    check_service_python,
    install_service,
    remove_service,
    service_status,
    LOCAL_EXTRAS,
    installed_services,
    check_service_files,
    args_of_user)
from .handlers import tls_context, make_server, write_index


def parse_args(argv=None):
    """Return the options of the command line *argv*."""
    parser = argparse.ArgumentParser(
        prog="neurolang-repl-serve", description=__doc__.split("\n\n")[0],
        allow_abbrev=False,
    )
    parser.add_argument(
        "--config", type=Path, metavar="FILE",
        help="the YAML FILE of the options, each by its name (port, "
        "data_dir or data-dir, engines: [...]...), its paths relative to "
        "it; the options given here replace its own",
    )
    parser.add_argument(
        "--secrets", type=Path, metavar="FILE",
        help="the YAML FILE of the secrets, readable by its owner only: "
        "orcid (the client of --orcid), env (the variables of --env-file), "
        "password (of --password-file), key_password (of "
        "--key-password-file)",
    )
    parser.add_argument("--port", type=int, default=DEFAULTS["port"])
    parser.add_argument(
        "--host", default=DEFAULTS["host"],
        help="0.0.0.0 to serve the other machines of the network too (with "
        "--password-file or --server-name)",
    )
    parser.add_argument(
        "--server-name", action="append", dest="server_names", metavar="NAME",
        help="without --password-file, a name of this machine that the "
        "server answers to, besides localhost and --host (repeat for "
        "several): those of the network need it",
    )
    parser.add_argument("--site", type=Path, default=DEFAULT_SITE)
    parser.add_argument(
        "--engine", action="append", choices=bundle_engines(), dest="engines",
        help="an engine to offer (repeat for several; default: all of "
        "them)",
    )
    parser.add_argument(
        "--default-engine", choices=bundle_engines(), metavar="NAME",
        help="the engine the page starts with (default: the bundle's, if "
        "offered); the admin console may choose another",
    )
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--cert", type=Path, metavar="PEM",
        help="serve HTTPS with this certificate (PEM, its chain after it)",
    )
    parser.add_argument(
        "--key", type=Path, metavar="PEM",
        help="the private key of --cert, if not in its file",
    )
    parser.add_argument(
        "--key-password-file", type=Path, metavar="FILE",
        help="the passphrase of the key of --cert, on the first line of FILE "
        "as it is but for its line ending (else asked in a terminal; a "
        "service needs the file)",
    )
    parser.add_argument(
        "--password-file", type=Path, metavar="FILE",
        help="ask every visitor the password on the first line of FILE, "
        "as it is but for its line ending (HTTP Basic, any user name); "
        "with --cert unless on this machine",
    )
    parser.add_argument(
        "--users", type=Path, metavar="FILE",
        help="ask every visitor the name and the password of a user of the "
        "YAML FILE (their hashes, --hash-password); each tab "
        "of a user has a session of its own, in a process of its own, "
        "with the variables (the assistant's key) FILE gives the user",
    )
    parser.add_argument(
        "--guests", action="store_true",
        help="with --users, let a visitor in as a guest, with "
        "sessions of their own and no key of the server's: they bring "
        "their own",
    )
    parser.add_argument(
        "--unconfined", action="store_true",
        help="with --users or a password, let the statements of the users "
        "read and write the server's files and fetch addresses, as the "
        "server can (by default they read its data directory only, and "
        "write nothing: neurolang.confine)",
    )
    parser.add_argument(
        "--orcid", type=Path, metavar="FILE",
        help="with --users, let the users named by an ORCID iD sign in with "
        "ORCID, the client of the YAML FILE (client_id, client_secret; "
        "ORCID's developer tools); an iD of no user may ask for an "
        "account, which an admin approves",
    )
    parser.add_argument(
        "--secure-cookie", action="store_true",
        help="with --users behind a reverse proxy of HTTPS (no --cert), "
        "send the login cookie over HTTPS only",
    )
    parser.add_argument(
        "--hsts-seconds", type=int, default=DEFAULTS["hsts_seconds"],
        metavar="N",
        help="over HTTPS (--cert or --secure-cookie), tell browsers to reach "
        "this name over HTTPS only for N seconds (a year, 31536000, is the "
        "recommended value; 0: do not; default: %(default)s). It covers all "
        "the ports of the name, and browsers keep it until it expires",
    )
    parser.add_argument(
        "--login-attempts", type=int, default=DEFAULTS["login_attempts"],
        metavar="N",
        help="the failed sign-ins of a name after which it is refused for "
        "--login-window-minutes (0: never; default: %(default)s)",
    )
    parser.add_argument(
        "--address-login-attempts", type=int,
        default=DEFAULTS["address_login_attempts"], metavar="N",
        help="the same, of an address, a loopback one (a reverse proxy on "
        "this machine) not counted; all come from the address of a proxy on "
        "another host: give 0 (0: never; default: %(default)s)",
    )
    parser.add_argument(
        "--login-window-minutes", type=float,
        default=DEFAULTS["login_window_minutes"], metavar="M",
        help="the minutes a failed sign-in counts (default: %(default)s)",
    )
    parser.add_argument(
        "--allow-root", action="store_true",
        help="serve as root, which is refused otherwise",
    )
    parser.add_argument(
        "--max-guest-sessions", type=int,
        default=DEFAULTS["max_guest_sessions"], metavar="N",
        help="with --guests, the sessions each guest has at most at once, "
        "one for each tab (default: %(default)s)",
    )
    parser.add_argument(
        "--max-all-guest-sessions", type=int,
        default=DEFAULTS["max_all_guest_sessions"], metavar="N",
        help="with --guests, the sessions all the guests have at most at "
        "once (default: %(default)s)",
    )
    parser.add_argument(
        "--guest-questions", type=int,
        default=DEFAULTS["guest_questions"], metavar="N",
        help="with --guests and --orcid, after N questions to the assistant "
        "a guest is asked to sign in and ask for an account (0: never; "
        "default: %(default)s)",
    )
    parser.add_argument(
        "--notify-email", metavar="ADDRESS",
        help="with --orcid, mail ADDRESS each request of an account, "
        "through --smtp-host",
    )
    parser.add_argument(
        "--smtp-host", default=DEFAULTS["smtp_host"], metavar="HOST",
        help="with --notify-email, the mail server (default: %(default)s)",
    )
    parser.add_argument(
        "--smtp-port", type=int, default=DEFAULTS["smtp_port"],
        metavar="PORT",
        help="with --notify-email, the port of the mail server (default: "
        "%(default)s)",
    )
    parser.add_argument(
        "--max-sessions", type=int, default=DEFAULTS["max_sessions"],
        metavar="N",
        help="with --users, the sessions at most at once "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--idle-minutes", type=float,
        default=float(DEFAULTS["idle_minutes"]),
        metavar="M",
        help="with --users, end a session unused for M minutes "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--mcp", action="store_true", default=DEFAULTS["mcp"],
        help="with --users, answer MCP clients (an LLM agent "
        "such as Claude Code) at /mcp, each user with the token their "
        "account page gives, in a session of their own: the assistant's "
        "tools on the engines, the client's model answering",
    )
    parser.add_argument(
        "--mcp-results-dir", type=Path, default=DEFAULT_MCP_RESULTS,
        metavar="DIR",
        help="with --mcp, the directory of the files of the MCP answers (the "
        "viewer, the images, the rows), served to the users logged in; a "
        "session's older than 7 days are removed (default: %(default)s)",
    )
    parser.add_argument(
        "--uploads-dir", type=Path, default=DEFAULT_UPLOADS,
        metavar="DIR",
        help="with --users, the directory of the files the "
        "pages upload, a folder per session, removed when it ends (stopped, "
        "or idle for --idle-minutes); emptied when the server starts "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--max-upload-mb", type=float,
        default=float(DEFAULTS["max_upload_mb"]), metavar="MB",
        help="a file a page uploads takes at most MB megabytes "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--max-uploads-mb", type=float,
        default=float(DEFAULTS["max_uploads_mb"]), metavar="MB",
        help="the files a session's page uploads take at most MB megabytes "
        "together (default: %(default)s)",
    )
    parser.add_argument(
        "--max-running", type=int, metavar="N",
        help="with --users, run at most N queries at once, of "
        "all the sessions, the others waiting their turn (default: the "
        "number of CPUs of this machine)",
    )
    parser.add_argument(
        "--query-minutes", type=float,
        default=float(DEFAULTS["query_minutes"]),
        metavar="M",
        help="with --users, stop a query running for more than "
        "M minutes, ending its session's process (0: never; default: "
        "%(default)s)",
    )
    parser.add_argument(
        "--session-memory-mb", type=float,
        default=float(DEFAULTS["session_memory_mb"]), metavar="MB",
        help="with --users, on Linux, stop a query taking its "
        "session's process more than MB megabytes of memory of its own, "
        "the session staying (0: never; default: %(default)s)",
    )
    parser.add_argument(
        "--feedback-db", type=Path, metavar="FILE",
        help="store the ratings of the page in the SQLite "
        "database FILE (made if need be), with the name and the groups of "
        "the user who rates (--users); the admin console shows them and "
        "exports them as YAML",
    )
    parser.add_argument(
        "--activity-db", type=Path, metavar="FILE",
        help="with --users, log what each user runs, its "
        "result as text, how long it took, the CPU time and the memory of "
        "their session, in the SQLite database FILE (made if need be); the "
        "admin console shows the totals of each user and gives their log; "
        "the page tells the users their inputs are logged",
    )
    parser.add_argument(
        "--dashboard", action="store_true",
        help="with --activity-db, serve a dashboard of the activity log and "
        "the ratings to the admins, at /admin/logs/: Datasette, with its "
        "charts and queries of the uptime (install with --extra dashboard)",
    )
    parser.add_argument(
        "--hash-password", action="store_true",
        help="ask a password and print its hash, for a users file",
    )
    # The users of --users FILE, changed from the command line as the
    # admin console does; a server running reads the file again.
    manage = parser.add_mutually_exclusive_group()
    manage.add_argument("--list-users", action="store_true",
                        help="list the users of --users, their groups and "
                        "their assistant's key (whose, never the key)")
    manage.add_argument("--add-user", metavar="NAME",
                        help="add the user NAME to --users (made if need "
                        "be), asking their password; with --groups")
    manage.add_argument("--set-password", metavar="NAME",
                        help="ask a new password of the user NAME")
    manage.add_argument("--set-groups", metavar="NAME",
                        help="give the user NAME the --groups")
    manage.add_argument("--set-key", nargs=2, metavar=("NAME", "VARIABLE"),
                        help="ask the key of the user NAME's assistant, "
                        "in their variable VARIABLE (e.g. ALBERT_API_KEY); "
                        "an empty one removes it")
    manage.add_argument("--set-group-key", nargs=2,
                        metavar=("GROUP", "VARIABLE"),
                        help="ask the key of the assistant of the users of "
                        "GROUP, in their variable VARIABLE, which a user's "
                        "own replaces; an empty one removes it")
    manage.add_argument("--set-llm", nargs="+",
                        metavar=("NAME PROVIDER", "MODEL"),
                        help="give the user NAME the assistant of PROVIDER "
                        "(anthropic, openai, openrouter...), with its MODEL "
                        "if given, asking its key; an empty key removes it")
    manage.add_argument("--set-group-llm", nargs="+",
                        metavar=("GROUP PROVIDER", "MODEL"),
                        help="give the users of GROUP the assistant of "
                        "PROVIDER, as --set-llm")
    parser.add_argument("--llm-name", default="", metavar="NAME",
                        help="with --set-llm or --set-group-llm: the name "
                        "of the assistant (default: the one named default)")
    parser.add_argument("--llm-effort", default="", metavar="LEVEL",
                        help="with --set-llm or --set-group-llm: how hard "
                        "the model thinks (low, medium, high, xhigh, max)")
    parser.add_argument("--make-default", action="store_true",
                        help="with --set-group-llm: the assistant the users "
                        "of the group have unless they choose")
    manage.add_argument("--copy-llm", nargs="+",
                        metavar=("FROM", "TO"),
                        help="copy the assistants of FROM (a user or "
                        "group:GROUP; only --llm-name's if given) to each "
                        "TO, with their keys, which are not shown; one a "
                        "TO has by that name is kept, unless --replace")
    parser.add_argument("--replace", action="store_true",
                        help="with --copy-llm: replace an assistant of the "
                        "same name")
    manage.add_argument("--own-key", nargs=2,
                        metavar=("NAME|group:GROUP", "yes|no|inherit"),
                        help="let a user, or the users of a group, give "
                        "their own key in the page, or not (a user's "
                        "inherit: as their groups say)")
    manage.add_argument("--default-llm", nargs=2,
                        metavar=("group:GROUP", "ASSISTANT"),
                        help="the assistant the users of a group have "
                        "unless they choose (none: the first)")
    manage.add_argument("--claude-code", nargs=2,
                        metavar=("NAME|group:GROUP", "yes|no|inherit"),
                        help="let a user, or the users of a group, use the "
                        "Claude Code provider, which runs on the sign-in to "
                        "claude of whoever runs the server: never unless "
                        "you say yes (a user's inherit: as their groups "
                        "say)")
    manage.add_argument("--remove-user", metavar="NAME",
                        help="remove the user NAME")
    manage.add_argument("--merge-orcid", nargs=2, metavar=("ORCID", "USER"),
                        help="merge the user named by the ORCID iD into the "
                        "user USER, who then signs in with it too")
    manage.add_argument("--separate-orcid", metavar="USER",
                        help="separate the ORCID iD of USER: a user of its "
                        "own again, in USER's groups but admin")
    manage.add_argument("--list-requests", action="store_true",
                        help="list the requests of an account of those who "
                        "signed in with ORCID (--orcid)")
    manage.add_argument("--approve-request", metavar="ORCID",
                        help="add the user of the request of ORCID, with "
                        "--groups")
    manage.add_argument("--decline-request", metavar="ORCID",
                        help="decline the request of ORCID")
    parser.add_argument("--groups", default="", metavar="G1,G2",
                        help="the groups of --add-user, --set-groups or "
                        "--approve-request (admin: the admin console)")
    parser.add_argument(
        "--env-file", type=Path, metavar="FILE",
        help="with --password-file or --users, put the "
        "NAME=VALUE lines of FILE in the server's environment: the key of "
        "the AI assistant's provider (its api_key_env), which those who "
        "log in use unless their page, or their user, gives one",
    )
    parser.add_argument(
        "--python", metavar="PATH",
        help="with --daemon, the Python the service runs (default: that of "
        "the environment installing it)",
    )
    parser.add_argument(
        "--service-user", metavar="USER",
        help="with --daemon install or reinstall, as root on Linux: a "
        "service of the system running as USER, not root, which may bind "
        "a port below 1024 (443) and gains no other privilege; the "
        "server's files and folders must be USER's to read and write",
    )
    parser.add_argument(
        "--daemon", choices=("install", "reinstall", "remove", "status"),
        help="install, reinstall or remove a "
        "service of this user serving the REPL as the other options say, "
        "at login: systemd's user manager, or launchd on macOS; or tell "
        "whether it runs, since when and how often it restarted",
    )
    parser.add_argument(
        "--local", action="store_true",
        help="kept for existing configurations: it does nothing, NeuroLang "
        "always runs in the Python of this machine",
    )
    # Kept, doing nothing, for the units installed before (their ExecStart
    # has them, and the admin console's update runs that argv).
    for ignored in ("--embeddings", "--downloads"):
        parser.add_argument(ignored, metavar="PATH", help=argparse.SUPPRESS)
    parser.add_argument(
        "--data-dir", type=Path, default=Path(DEFAULTS["data_dir"]),
        help="the data directory of the engines (default: "
        "%(default)s)",
    )
    parser.add_argument(
        "--resolution", type=float, default=float(DEFAULTS["resolution"]),
        metavar="MM",
        help="the resolution of the engines' MNI grid "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--light", action="store_true",
        help="leave out the analyses that need the most memory",
    )
    parser.add_argument(
        "--no-prepare", action="store_false", dest="prepare",
        default=DEFAULTS["prepare"],
        help="do not build each engine before serving (which "
        "keeps what it downloads in --data-dir): its first session does",
    )
    parser.add_argument(
        "--no-prebuild", action="store_false", dest="prebuild",
        default=DEFAULTS["prebuild"],
        help="with --users, do not build the engines the page "
        "offers when the server starts: the first session of each does, "
        "and waits for it",
    )
    parser.add_argument(
        "--prebuild-reserve", type=float,
        default=DEFAULTS["prebuild_reserve"], metavar="FRACTION",
        help="with --users, build an engine ahead only if the "
        "share FRACTION of the memory (the machine's, or the service's "
        "limit) stays for the queries of the sessions; the others are "
        "built by their first session",
    )
    parser.add_argument(
        "--no-preload-embeddings", action="store_false",
        dest="preload_embeddings", default=DEFAULTS["preload_embeddings"],
        help="do not load the text embeddings of an engine "
        "(its documents', from their cache or computed into it, and the "
        "query model) when it is built: its first query of them does, in "
        "each session (in memory of its own, with --users)",
    )
    config, _ = parser.parse_known_args(argv)
    if config.config:
        parser.set_defaults(**read_config(parser, config.config))
    args = parser.parse_args(argv)
    args.secret = read_secrets(args.secrets) if args.secrets else {}
    for option, key in (("password_file", "password"), ("env_file", "env"),
                        ("orcid", "orcid"),
                        ("key_password_file", "key_password")):
        if getattr(args, option) and key in args.secret:
            parser.error(f"--{option.replace('_', '-')} or the {key} of "
                         f"{args.secrets}, not both")
    password = args.password_file or "password" in args.secret
    if (args.key or args.key_password_file
            or "key_password" in args.secret) and not args.cert:
        parser.error("--key and --key-password-file are those of --cert")
    if args.python and not args.daemon:
        parser.error("--python is that of the service: with --daemon")
    if args.service_user and args.daemon not in ("install", "reinstall"):
        parser.error("--service-user is that of the service: with --daemon "
                     "install or reinstall")
    if args.service_user and sys.platform == "darwin":
        parser.error("--service-user installs a unit of systemd: Linux only")
    if password and args.users:
        parser.error("--password-file or --users, not both")
    if args.max_sessions < 1 or not args.idle_minutes > 0:
        parser.error("--max-sessions is at least 1, --idle-minutes above 0")
    if min(args.max_guest_sessions, args.max_all_guest_sessions) < 1:
        parser.error("--max-guest-sessions and --max-all-guest-sessions "
                     "are at least 1")
    if (args.max_running is not None and args.max_running < 1) or \
            not args.query_minutes >= 0 or not args.session_memory_mb >= 0:
        parser.error("--max-running is at least 1, --query-minutes and "
                     "--session-memory-mb 0 or more")
    if ((password or args.users) and not args.cert
            and args.host not in ("127.0.0.1", "localhost", "::1")):
        parser.error("a password goes in clear without --cert: give a "
                     "certificate")
    if args.secure_cookie and not args.users:
        parser.error("--secure-cookie is that of the login of --users")
    if (args.orcid or "orcid" in args.secret) and not args.users:
        parser.error("--orcid signs in the users of --users")
    if args.guests and not args.users:
        parser.error("--guests needs --users")
    if args.hsts_seconds < 0:
        parser.error("--hsts-seconds is 0 or more")
    if min(args.login_attempts, args.address_login_attempts) < 0 or \
            not args.login_window_minutes > 0:
        parser.error("--login-attempts and --address-login-attempts are 0 "
                     "or more, --login-window-minutes above 0")
    if args.guest_questions < 0:
        parser.error("--guest-questions is 0 or more")
    if args.notify_email and not (args.orcid or "orcid" in args.secret):
        parser.error("--notify-email mails the requests of --orcid")
    if args.mcp and not args.users:
        parser.error("--mcp needs --users")
    if args.default_engine and args.engines and \
            args.default_engine not in args.engines:
        parser.error(f"--default-engine {args.default_engine} is not one of "
                     f"--engine {', '.join(args.engines)}")
    if args.activity_db and not args.users:
        parser.error("--activity-db logs the sessions of --users")
    if args.dashboard and not args.activity_db:
        parser.error("--dashboard shows the log of --activity-db")
    if (args.env_file or "env" in args.secret) and not (
            password or args.users):
        parser.error("--env-file is the key of those who log in: with "
                     "--password-file or --users")
    # Whoever takes a server of root's over is root. Refused here, which the
    # updated server's start (service.STARTS) runs too.
    if serves(args) and hasattr(os, "geteuid") and os.geteuid() == 0 \
            and not (args.allow_root or args.service_user):
        sys.exit("neurolang-repl-serve does not serve as root: run it as a "
                 "user of its own (--daemon install --service-user USER may "
                 "bind port 443), or give --allow-root")
    return args


def manages_users(args) -> bool:
    """Whether *args* only read or change the users of ``--users``."""
    return bool(args.list_users or args.add_user or args.set_password
                or args.set_groups or args.set_key or args.set_group_key
                or args.set_llm or args.set_group_llm or args.own_key
                or args.claude_code or args.default_llm or args.copy_llm
                or args.remove_user or args.list_requests
                or args.approve_request or args.decline_request
                or args.merge_orcid or args.separate_orcid)


def serves(args) -> bool:
    """Whether *args* are those of a server, run now or by a service."""
    return not (args.hash_password or args.daemon in ("remove", "status")
                or manages_users(args))


def require_root_for_system_service() -> None:
    """Stop, changing nothing, if a service of the system is installed and
    this process, not root's, cannot remove it."""
    if service_file(system=True).exists() and os.geteuid() != 0:
        sys.exit(f"{service_file(system=True)} is a service of the system: "
                 "as root (sudo -H)")


def daemon(args) -> None:
    """Install or reinstall the service, as *args* say; the service
    installed before is removed only once its Python can serve."""
    user = args.service_user
    if args.daemon == "install" and installed_services():
        sys.exit("A service of the REPL is installed "
                 f"({service_file(installed_services()[0])}): "
                 "--daemon reinstall replaces it")
    require_root_for_system_service()
    if user is None and True in installed_services():
        sys.exit(f"{service_file(system=True)} runs as its own user: "
                 "give --service-user USER to reinstall it")
    checked = args
    if user is not None:
        import pwd

        if os.geteuid() != 0:
            sys.exit("--service-user installs a service of the system: as "
                     "root (sudo -H)")
        try:
            entry = pwd.getpwnam(user)
        except KeyError:
            sys.exit(f"--service-user {user}: no such user")
        if entry.pw_uid == 0:
            sys.exit(f"--service-user {user} is root: give another user")
        checked = args_of_user(args, entry.pw_dir)
    manager(user is not None)
    command = service_command(checked)
    check_service_python(command, args.dashboard, user)
    if user is not None:
        check_service_files(command[0], checked, user)
    if args.daemon == "reinstall":  # either, as root's of its user manager
        for system in installed_services():
            remove_service(system)
    install_service(command, user)


def ask_password(prompt: str = "Password: ") -> str:
    """Ask a password twice; stop if it is empty or they differ."""
    password = getpass.getpass(prompt)
    if not password or password != getpass.getpass("Again: "):
        sys.exit("The passwords are empty or differ")
    return password


def ask_password_hash() -> None:
    """Ask a password twice and print its hash, for a users file."""
    print(hash_password(ask_password()))


def manage_users(args) -> None:
    """Change the users of ``--users`` as the command line *args* say."""
    if not args.users:
        sys.exit("Give the users file: --users FILE")
    users = Users(args.users, new=bool(args.add_user))
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    try:
        if args.list_users:
            groups = users.group_envs()
            for name, entry in sorted(users.current().items()):
                status = users.status(name)
                print(f"{name}\tgroups: {', '.join(entry['groups']) or '-'}"
                      f"\tassistant: {status['assistant']}"
                      + (f" of {status['group']}" if "group" in status
                         else "")
                      + (f" ({status['variable']})"
                         if status.get("variable") else "")
                      + f"\t{status.get('provider', '')}"
                      + ("" if status["own_key"] else "\tno own key")
                      + ("\tclaude code" if status["claude_code"] else ""))
            for group in sorted(groups):
                info = users.group_status(group)
                print(f"group {group}\tassistant: {info['llm'] or '-'}"
                      + (f" (default: {info['default']})"
                         if info["default"] else "")
                      + f"\tvariables: {', '.join(info['variables']) or '-'}"
                      + ("" if info["own_key"] else "\tno own key")
                      + ("\tclaude code" if info["claude_code"] else ""))
            return
        requests = orcid.AccountRequests(orcid.requests_path(args.users))
        if args.list_requests:
            for asked in requests.list():
                when = time.strftime("%Y-%m-%d %H:%M",
                                     time.localtime(asked["when"]))
                print(f"{asked['orcid']}\t{asked['name'] or '-'}\t{when}"
                      f"\t{asked['message']}")
            return
        if args.merge_orcid:
            orcid_id, into = args.merge_orcid
            users.merge_orcid(orcid_id, into)
            done = f"{into} signs in with the ORCID iD {orcid_id} now"
        elif args.separate_orcid:
            orcid_id = users.separate_orcid(args.separate_orcid)
            done = (f"Separated {orcid_id} from {args.separate_orcid}: a "
                    "user of its own")
        elif args.approve_request or args.decline_request:
            orcid_id = args.approve_request or args.decline_request
            asked = requests.current().get(orcid_id)
            if asked is None:
                sys.exit(f"No request of {orcid_id}")
            if args.approve_request:
                users.change(orcid_id, groups=groups, create=True,
                             orcid_name=asked.get("name", ""))
            requests.remove(orcid_id)
            done = (f"Added {orcid_id}, in: {', '.join(groups) or '-'}"
                    if args.approve_request
                    else f"Declined the request of {orcid_id}")
        elif args.add_user and orcid.is_orcid(args.add_user):
            # they sign in with ORCID: no password
            users.change(args.add_user, groups=groups, create=True)
            done = f"Added {args.add_user}, who signs in with ORCID"
        elif args.add_user:
            users.change(args.add_user, password=ask_password(
                f"Password of {args.add_user}: "), groups=groups, create=True)
            done = f"Added {args.add_user}"
        elif args.set_password:
            users.change(args.set_password, password=ask_password(
                f"New password of {args.set_password}: "))
            done = f"Changed the password of {args.set_password}"
        elif args.set_groups:
            users.change(args.set_groups, groups=groups)
            done = f"{args.set_groups} is in: {', '.join(groups) or '-'}"
        elif args.set_llm or args.set_group_llm:
            words = args.set_llm or args.set_group_llm
            if len(words) not in (2, 3):
                sys.exit("Give the name, the provider and, if you like, "
                         "the model")
            if args.make_default and args.set_llm:
                sys.exit("--make-default is for --set-group-llm: a user "
                         "has the assistant they chose")
            target, provider, model = (words + [""])[:3]
            # Claude Code has no key: the server's sign-in.
            key = "" if provider == CLAUDE_CODE else getpass.getpass(
                f"The key of {provider} for {target} (empty: none): ")
            name = args.llm_name or "default"
            llm = {"name": name, "provider": provider, "model": model,
                   "key": key,
                   "default": args.make_default and bool(args.set_group_llm),
                   "effort": args.llm_effort or None,
                   "base_url": input("The address of its API (base_url): ")
                   if key and provider == "custom" else ""} \
                if key or provider == CLAUDE_CODE else \
                {"name": name, "remove": True}
            if args.set_llm:
                users.change(target, llm=llm)
            else:
                users.change_group(target, llm=llm)
            removed = llm.get("remove")
            done = (f"{'Removed' if removed else 'Set'} the assistant "
                    f"{name} of {'the group ' if args.set_group_llm else ''}"
                    f"{target}")
        elif args.copy_llm:
            if len(args.copy_llm) < 2:
                sys.exit("--copy-llm FROM TO [TO...]")
            source, *targets = args.copy_llm
            changed = users.copy_assistants(
                source, targets, args.llm_name, args.replace)
            done = (f"Copied the assistants of {source} to "
                    f"{', '.join(changed)}" if changed else
                    "Nothing to copy: they have them (--replace)")
        elif args.default_llm:
            target, chosen = args.default_llm
            chosen = "" if chosen == "none" else chosen
            if not target.startswith("group:"):
                sys.exit("--default-llm is for a group (group:NAME): a "
                         "user's is the assistant they chose, which the "
                         "console's Answers with sets")
            users.change_group(target[6:], llm_default=chosen)
            done = f"The default assistant of {target} is {chosen or 'the first'}"
        elif args.own_key:
            target, choice = args.own_key
            if choice not in ("yes", "no", "inherit"):
                sys.exit("--own-key: yes, no or inherit")
            own = {"yes": True, "no": False}.get(choice, "inherit")
            if target.startswith("group:"):
                if own == "inherit":
                    sys.exit("A group says yes or no")
                users.change_group(target[6:], own_key=own)
            else:
                users.change(target, own_key=own)
            done = f"{target} may give their own key: {choice}"
        elif args.claude_code:
            target, choice = args.claude_code
            if choice not in ("yes", "no", "inherit"):
                sys.exit("--claude-code: yes, no or inherit")
            allow = {"yes": True, "no": False}.get(choice, "inherit")
            if target.startswith("group:"):
                if allow == "inherit":
                    sys.exit("A group says yes or no")
                users.change_group(target[6:], claude_code=allow)
            else:
                users.change(target, claude_code=allow)
            done = f"{target} may use Claude Code: {choice}"
        elif args.set_group_key:
            group, variable = args.set_group_key
            key = getpass.getpass(f"{variable} of the group {group} "
                                  "(empty: none): ")
            users.change_group(group, {variable: key or None})
            done = (f"{'Set' if key else 'Removed'} {variable} of the "
                    f"group {group}")
        elif args.set_key:
            name, variable = args.set_key
            key = getpass.getpass(f"{variable} of {name} (empty: none): ")
            users.change(name, env={variable: key or None})
            done = f"{'Set' if key else 'Removed'} {variable} of {name}"
        else:
            users.remove(args.remove_user)
            done = f"Removed {args.remove_user}"
    except ValueError as error:
        sys.exit(str(error))
    print(f"{done} ({users.path}; a server running reads it again)")


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.hash_password:
        return ask_password_hash()
    if args.daemon == "remove":  # whatever the other options
        require_root_for_system_service()
        for system in installed_services() or [False]:
            remove_service(system)
        return
    if args.daemon == "status":
        return service_status()
    if manages_users(args):
        return manage_users(args)
    # A certificate, a password or a key that cannot serve fails now, not
    # in the service.
    secret = args.secret
    tls = tls_context(args.cert, args.key, args.key_password_file,
                      ask=not args.daemon,
                      key_password=secret.get("key_password")) \
        if args.cert else None
    password = read_password(args.password_file) if args.password_file \
        else secret.get("password")
    env_file_names = []
    variables = read_env_file(args.env_file) if args.env_file \
        else secret.get("env", {})
    if variables:
        env_file_names = list(variables)
        os.environ.update(variables)
        print(f"The AI assistant answers with {default_assistant()} for "
              "those who log in", flush=True)
    users = Users(args.users) if args.users else None
    orcid_client = None
    if args.orcid or "orcid" in secret:
        try:
            orcid_client = orcid.OrcidClient.from_file(args.orcid) \
                if args.orcid else orcid.OrcidClient.from_mapping(
                    secret["orcid"], f"the orcid of {args.secrets}")
        except ValueError as error:
            sys.exit(str(error))
        print(f"The users sign in with ORCID ({orcid_client.base}) too; "
              "the requests of an account are in "
              f"{orcid.requests_path(args.users)}", flush=True)
    if users:
        for name, assistant in users_assistants(users).items():
            print(f"{name}: the AI assistant answers with "
                  f"{assistant or 'the key their page gives'}", flush=True)
    if args.daemon:
        return daemon(args)
    backend = engines = endpoints = None
    if (users or password) and not args.unconfined:
        # The statements of those who log in read the engines' data only,
        # and write no file of the server: they run with its rights.
        from neurolang.confine import CONFINE_ENV

        os.environ[CONFINE_ENV] = str(args.data_dir.resolve())
        endpoints = AllowedEndpoints(endpoints_path(users.path)) \
            if users else None
        print("The users' statements read the data of "
              f"{args.data_dir.resolve()} only, and write no file "
              "(--unconfined lifts it)", flush=True)
    try:
        from neurolang_apps.utils.tui.local_backend import LocalBackend
    except ImportError as error:
        sys.exit(f"The server cannot serve: {error}. Install it from the "
                 f"environment that has what it needs: uv run "
                 f"{LOCAL_EXTRAS} neurolang-repl-serve ...")

    # How large the files the pages upload may be (session.Uploads).
    uploads = {"most_file": int(args.max_upload_mb * (1 << 20)),
               "most_all": int(args.max_uploads_mb * (1 << 20))}
    args.site = args.site / "local"
    engines = prepare_local_site(
        args.site, args.engines, bool(users), args.default_engine,
        users and engines_path(users.path))
    page = engines.page
    if endpoints is not None:  # the form's presets are the console's
        endpoints.publish = engines.set_presets
        endpoints.offer()
    print(f"The page offers the engines {', '.join(engines.on())}, "
          f"starting with {engines.default}"
          + (f": the admin console's choice, kept in {engines.saved}, "
             "holds over the configuration's (remove the file to go "
             "back to it)" if engines.overrides else ""), flush=True)
    to_prepare = list(args.engines or bundle_engines())
    if args.prepare and not users:
        prepare_engines(
            args.data_dir.resolve(), to_prepare, args.resolution,
            args.light, embeddings=args.preload_embeddings,
        )
    options = dict(resolution=args.resolution, light=args.light,
                   feedback=feedback_target())
    if users:
        from neurolang_apps.utils.tui.sessions import Sessions

        strip = server_key_names(env_file_names)

        def identity(name):
            return session_identity(users, name, strip, endpoints)

        backend = Sessions(
            args.data_dir, identity=identity, withhold=strip,
            uploads={**uploads, "directory": str(args.uploads_dir)},
            feedback_db=args.feedback_db and args.feedback_db.resolve(),
            activity_db=args.activity_db and args.activity_db.resolve(),
            most=args.max_sessions, idle=args.idle_minutes * 60,
            running=args.max_running,
            query_seconds=args.query_minutes * 60,
            memory_mb=args.session_memory_mb,
            preload_embeddings=args.preload_embeddings,
            prebuild_reserve=args.prebuild_reserve,
            **options,
        )
        backend.prebuilds = args.prebuild
        backend.exit_without_builder = True
        if args.prepare:
            # The server serves while the engines are prepared, those
            # the page offers first, the default first of them; each
            # is built ahead, if it is to be (see below), once it is
            # prepared; a session of one not yet prepared waits.
            offered = engines.to_build()
            order = offered + [e for e in to_prepare if e not in offered]
            backend.preparing = Preparation(
                args.data_dir.resolve(), order, args.resolution,
                args.light, embeddings=args.preload_embeddings,
                ready=lambda name: (
                    args.prebuild and name in engines.on()
                    and backend.prebuild([name])
                ),
            ).start()
        elif args.prebuild:
            # Their sessions then start at once (a fork), the first
            # ones too.
            backend.prebuild(engines.to_build())
        if args.activity_db:
            print("What the users run is logged in "
                  f"{args.activity_db.resolve()}", flush=True)
    else:
        if args.feedback_db:
            options["feedback"] = {
                "path": str(args.feedback_db.resolve()), "user": "",
                "groups": ""}
        backend = LocalBackend(
            args.data_dir, preload_embeddings=args.preload_embeddings,
            uploads=uploads, **options)
    if args.feedback_db:
        from neurolang_apps.utils.llm.feedback_server import (
            FeedbackStore,
        )

        FeedbackStore(args.feedback_db)  # made now, its errors here
        print(f"The ratings are stored in {args.feedback_db.resolve()}",
              flush=True)
    print(f"NeuroLang runs in {sys.executable}, on the data of "
          f"{args.data_dir.resolve()}", flush=True)
    write_index(args.site, page)
    board = None
    if args.dashboard:
        board = start_dashboard(args)
    server = make_server(args.site, args.host, args.port, backend, tls,
                         password, args.server_names or (), users,
                         args.feedback_db, args.guests,
                         args.max_guest_sessions, args.secure_cookie,
                         orcid_client, board, engines,
                         args.mcp_results_dir.expanduser()
                         if args.mcp else None, args.guest_questions,
                         functools.partial(
                             orcid.mail_request, args.smtp_host,
                             args.smtp_port, args.notify_email)
                         if args.notify_email else None,
                         args.max_all_guest_sessions, endpoints,
                         hsts_seconds=args.hsts_seconds,
                         login_attempts=args.login_attempts,
                         address_login_attempts=args.address_login_attempts,
                         login_window_minutes=args.login_window_minutes)
    host = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host
    scheme = "https" if tls else "http"
    url = (f"{scheme}://{host}:{server.server_address[1]}/"
           f"{page.relative_to(args.site).as_posix()}")
    print(f"The REPL is at {url} (Ctrl+C stops it)"
          + (", for those with the password" if password else "")
          + (f", for its {len(users.current())} users; the admins' "
             "console is at /admin" if users else ""),
          flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    # The service manager stops the server with SIGTERM: as Ctrl+C, it
    # ends the sessions and logs its stop.
    signal.signal(signal.SIGTERM, _interrupt)
    serve(server, backend, board)


def serve(server, backend=None, board=None) -> None:
    """Serve until stopped, then end the sessions of *backend* and the
    dashboard *board*; restart, as started, if the console updated it."""
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if hasattr(backend, "close"):
            backend.close()
        if board is not None:
            board.close()
    if getattr(server, "restarting", False):
        print("The server restarts, updated", flush=True)
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def start_dashboard(args):
    """Start the dashboard of the activity log of *args* (and of their
    ratings), or stop, telling what to install."""
    if importlib.util.find_spec("datasette") is None or \
            importlib.util.find_spec("datasette_vega") is None:
        sys.exit("--dashboard needs Datasette: uv run ... --extra dashboard "
                 "neurolang-repl-serve ...")
    from neurolang_apps.utils.tui.dashboard import Dashboard

    paths = [args.activity_db] + ([args.feedback_db] if args.feedback_db
                                  else [])
    board = Dashboard(paths)
    print("The dashboard of the activity is at /admin/logs/", flush=True)
    return board
