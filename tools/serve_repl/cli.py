"""The command line of the server."""

import argparse
import importlib.util
import os
import re
import signal
import sys
import webbrowser
from pathlib import Path


from . import orcid
from .config import (
    DEFAULTS,
    DEFAULT_DOWNLOADS,
    DEFAULT_EMBEDDINGS,
    DEFAULT_MCP_RESULTS,
    DEFAULT_SITE,
    DEFAULT_UPLOADS,
    REPOSITORY,
    read_file,
    read_password,
)
from .handler import (
    make_server,
    tls_context,
    write_index,
)
from .service import (
    check_service_python,
    install_service,
    manager,
    remove_service,
    service_command,
    service_file,
    service_status,
)
from .site import (
    Preparation,
    bundle_engines,
    engines_path,
    feedback_target,
    fetch_site,
    prepare_engines,
    prepare_local_site,
    prepare_site,
)
from .users import (
    Users,
    ask_password_hash,
    default_assistant,
    manage_users,
    server_key_names,
    session_identity,
    users_assistants,
)


# The options a configuration file cannot give: what to do now, not how
# to serve.
NOT_CONFIGURED = {"help", "config", "daemon", "hash_password", "list_users",
                  "add_user", "set_password", "set_groups", "set_key",
                  "set_group_key", "set_llm", "set_group_llm", "own_key",
                  "claude_code", "default_llm", "copy_llm", "replace", "llm_name",
                  "llm_effort",
                  "make_default", "remove_user", "list_requests",
                  "approve_request", "decline_request", "merge_orcid",
                  "separate_orcid", "groups"}


def read_config(parser, path: Path) -> dict:
    """
    Return the options of the YAML file *path*, as the defaults of the
    *parser*: each by its name, that of the option (``data-dir``) or of
    its value (``data_dir``), a list for one given several times
    (``engines: [neurosynth]``), true for a flag; a relative path is
    relative to the file. Stop, telling why, if it is not one.
    """
    import yaml

    try:
        data = yaml.safe_load(Path(path).read_text()) or {}
    except (OSError, yaml.YAMLError) as error:
        sys.exit(f"The configuration {path} cannot be read: {error}")
    if not isinstance(data, dict):
        sys.exit(f"The configuration {path} is not a mapping of options")
    actions = {}
    for action in parser._actions:
        if action.dest in NOT_CONFIGURED:
            continue
        actions[action.dest] = action
        for option in action.option_strings:
            actions[option.lstrip("-").replace("-", "_")] = action
    base = Path(path).resolve().parent
    options = {}
    for key, value in data.items():
        action = actions.get(str(key).replace("-", "_"))
        if action is None:
            sys.exit(f"{path}: no option {key!r}; the options are "
                     f"{', '.join(sorted({a.dest for a in actions.values()}))}")
        many = isinstance(action, argparse._AppendAction)
        values = value if isinstance(value, list) else [value]
        if many is not isinstance(value, list) and value is not None:
            sys.exit(f"{path}: {key} is " + ("a list" if many else "one value"))
        if action.nargs == 0 and not isinstance(value, bool):
            sys.exit(f"{path}: {key} is true or false")
        if action.type is not None and action.nargs != 0:
            try:
                values = [None if v is None else action.type(v)
                          for v in values]
            except (TypeError, ValueError):
                sys.exit(f"{path}: {key} is not a "
                         f"{getattr(action.type, '__name__', 'value')}")
        if action.type is Path:
            values = [v if v is None or v.is_absolute() else base / v
                      for v in values]
        if action.choices is not None:
            bad = [v for v in values if v not in action.choices]
            if bad:
                sys.exit(f"{path}: {key} is one of "
                         f"{', '.join(map(str, action.choices))}, not "
                         f"{', '.join(map(str, bad))}")
        options[action.dest] = values if many else values[0]
    return options


# What a file of secrets holds.
SECRETS = ("orcid", "env", "password", "key_password")


def read_secrets(path: Path) -> dict:
    """
    Return the secrets of the YAML file *path*, readable by its owner
    only: ``orcid`` (``client_id``, ``client_secret``...), ``env`` (the
    variables of the server), ``password`` and ``key_password``. Stop,
    telling why, if it is not one, or others may read it.
    """
    import yaml

    path = Path(path)
    try:
        mode = path.stat().st_mode
        data = yaml.safe_load(path.read_text()) or {}
    except (OSError, yaml.YAMLError) as error:
        sys.exit(f"The secrets {path} cannot be read: {error}")
    if mode & 0o077:
        sys.exit(f"The secrets {path} may be read by others: chmod 600 "
                 f"{path}")
    if not isinstance(data, dict) or set(data) - set(SECRETS):
        sys.exit(f"{path}: the secrets are those of {', '.join(SECRETS)}")
    if not isinstance(data.get("env", {}), dict):
        sys.exit(f"{path}: env is a mapping NAME: VALUE")
    if not isinstance(data.get("orcid", {}), dict):
        sys.exit(f"{path}: orcid is a mapping (client_id, client_secret)")
    secrets_ = {k: v for k, v in data.items() if v is not None}
    if "env" in secrets_:
        secrets_["env"] = {str(k): str(v) for k, v in secrets_["env"].items()}
    for key in ("password", "key_password"):
        if key in secrets_:
            secrets_[key] = str(secrets_[key])
    return secrets_


def read_env_file(path: Path) -> dict:
    """Return the variables of the file *path*: lines NAME=VALUE (``export``
    before, quotes around the value and ``#`` comments may be there, after
    a space if on the line of a value)."""
    variables = {}
    for number, line in enumerate(read_file(path).splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, equals, value = line.removeprefix("export ").partition("=")
        if not equals or not name.strip().isidentifier():
            sys.exit(f"{path}:{number}: not a NAME=VALUE line")
        value = value.strip()
        end = value.find(value[:1], 1) if value[:1] in ("'", '"') else -1
        if end > 0:
            value = value[1:end]
        else:
            value = re.split(r"\s#", value, maxsplit=1)[0].rstrip()
        variables[name.strip()] = value
    return variables


def parse_args(argv=None):
    """Return the options of the command line *argv*."""
    parser = argparse.ArgumentParser(
        prog="neurolang-repl-serve", description=__doc__.split("\n\n")[0],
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
    parser.add_argument("--rebuild", action="store_true",
                        help="build the bundle again, from this checkout")
    parser.add_argument(
        "--clear", action="store_true",
        help="remove the bundle built before, then build it again (the "
        "text embeddings in --embeddings are kept)",
    )
    parser.add_argument(
        "--embeddings", type=Path, default=DEFAULT_EMBEDDINGS,
        help="data directory keeping the text embeddings (default: "
        "%(default)s)",
    )
    parser.add_argument(
        "--downloads", type=Path, default=DEFAULT_DOWNLOADS,
        help="directory keeping what the engines of the bundle download, "
        "for the next build (default: %(default)s)",
    )
    parser.add_argument(
        "--engine", action="append", choices=bundle_engines(), dest="engines",
        help="an engine to put in the bundle (repeat for several; default: "
        "all of them)",
    )
    parser.add_argument(
        "--default-engine", choices=bundle_engines(), metavar="NAME",
        help="with --local, the engine the page starts with (default: the "
        "bundle's, if offered); the admin console may choose another",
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
        "YAML FILE (their hashes, --hash-password); with --local, each tab "
        "of a user has a session of its own, in a process of its own, "
        "with the variables (the assistant's key) FILE gives the user",
    )
    parser.add_argument(
        "--guests", action="store_true",
        help="with --users and --local, let a visitor in as a guest, with "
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
        "--max-guest-sessions", type=int,
        default=DEFAULTS["max_guest_sessions"], metavar="N",
        help="with --guests, the sessions the guests have at most at once "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--max-sessions", type=int, default=DEFAULTS["max_sessions"],
        metavar="N",
        help="with --users and --local, the sessions at most at once "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--idle-minutes", type=float,
        default=float(DEFAULTS["idle_minutes"]),
        metavar="M",
        help="with --users and --local, end a session unused for M minutes "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--mcp", action="store_true", default=DEFAULTS["mcp"],
        help="with --users and --local, answer MCP clients (an LLM agent "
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
        help="with --users and --local, the directory of the files the "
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
        help="with --users and --local, run at most N queries at once, of "
        "all the sessions, the others waiting their turn (default: the "
        "number of CPUs of this machine)",
    )
    parser.add_argument(
        "--query-minutes", type=float,
        default=float(DEFAULTS["query_minutes"]),
        metavar="M",
        help="with --users and --local, stop a query running for more than "
        "M minutes, ending its session's process (0: never; default: "
        "%(default)s)",
    )
    parser.add_argument(
        "--session-memory-mb", type=float,
        default=float(DEFAULTS["session_memory_mb"]), metavar="MB",
        help="with --users and --local, on Linux, stop a query taking its "
        "session's process more than MB megabytes of memory of its own, "
        "the session staying (0: never; default: %(default)s)",
    )
    parser.add_argument(
        "--feedback-db", type=Path, metavar="FILE",
        help="with --local, store the ratings of the page in the SQLite "
        "database FILE (made if need be), with the name and the groups of "
        "the user who rates (--users); the admin console shows them and "
        "exports them as YAML",
    )
    parser.add_argument(
        "--activity-db", type=Path, metavar="FILE",
        help="with --local and --users, log what each user runs, its "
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
        help="with --local and --password-file or --users, put the "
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
        "--daemon", choices=("install", "reinstall", "remove", "status"),
        help="install (building its bundle now), reinstall or remove a "
        "service of this user serving the REPL as the other options say, "
        "at login: systemd's user manager, or launchd on macOS; or tell "
        "whether it runs, since when and how often it restarted",
    )
    parser.add_argument(
        "--local", action="store_true",
        help="run NeuroLang in the Python of this machine rather than in "
        "the browser: no bundle is built",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path(DEFAULTS["data_dir"]),
        help="with --local, the data directory of the engines (default: "
        "%(default)s)",
    )
    parser.add_argument(
        "--resolution", type=float, default=float(DEFAULTS["resolution"]),
        metavar="MM",
        help="with --local, the resolution of the engines' MNI grid "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--light", action="store_true",
        help="with --local, leave out the analyses a browser cannot hold, "
        "as the page does",
    )
    parser.add_argument(
        "--no-prepare", action="store_false", dest="prepare",
        default=DEFAULTS["prepare"],
        help="with --local, do not build each engine before serving (which "
        "keeps what it downloads in --data-dir): its first session does",
    )
    parser.add_argument(
        "--no-prebuild", action="store_false", dest="prebuild",
        default=DEFAULTS["prebuild"],
        help="with --users and --local, do not build the engines the page "
        "offers when the server starts: the first session of each does, "
        "and waits for it",
    )
    parser.add_argument(
        "--prebuild-reserve", type=float,
        default=DEFAULTS["prebuild_reserve"], metavar="FRACTION",
        help="with --users and --local, build an engine ahead only if the "
        "share FRACTION of the memory (the machine's, or the service's "
        "limit) stays for the queries of the sessions; the others are "
        "built by their first session",
    )
    parser.add_argument(
        "--no-preload-embeddings", action="store_false",
        dest="preload_embeddings", default=DEFAULTS["preload_embeddings"],
        help="with --local, do not load the text embeddings of an engine "
        "(its documents', from their cache or computed into it, and the "
        "query model) when it is built: its first query of them does, in "
        "each session (in memory of its own, with --users)",
    )
    built = parser.add_mutually_exclusive_group()
    built.add_argument(
        "--pr", type=int,
        help="serve the REPL that CI built for this pull request",
    )
    built.add_argument(
        "--run-id", type=int, help="serve the REPL that this CI run built",
    )
    parser.add_argument(
        "--repo", default=REPOSITORY,
        help="the repository of --pr and --run-id (default: %(default)s)",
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
    if (args.pr or args.run_id) and (args.rebuild or args.clear):
        parser.error("--pr and --run-id build nothing: no --rebuild nor "
                     "--clear")
    if args.local and (args.pr or args.run_id or args.rebuild
                       or args.clear):
        parser.error("--local builds no bundle: no --pr, --run-id, "
                     "--rebuild nor --clear")
    if (args.key or args.key_password_file
            or "key_password" in args.secret) and not args.cert:
        parser.error("--key and --key-password-file are those of --cert")
    if args.python and not args.daemon:
        parser.error("--python is that of the service: with --daemon")
    if password and args.users:
        parser.error("--password-file or --users, not both")
    if args.max_sessions < 1 or not args.idle_minutes > 0:
        parser.error("--max-sessions is at least 1, --idle-minutes above 0")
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
    if args.guests and not (args.users and args.local):
        parser.error("--guests needs --users and --local")
    if args.mcp and not (args.users and args.local):
        parser.error("--mcp needs --users and --local")
    if args.feedback_db and not args.local:
        parser.error("--feedback-db stores the ratings of --local")
    if args.default_engine and not args.local:
        parser.error("--default-engine is that of --local")
    if args.default_engine and args.engines and \
            args.default_engine not in args.engines:
        parser.error(f"--default-engine {args.default_engine} is not one of "
                     f"--engine {', '.join(args.engines)}")
    if args.activity_db and not (args.local and args.users):
        parser.error("--activity-db logs the sessions of --local --users")
    if args.dashboard and not args.activity_db:
        parser.error("--dashboard shows the log of --activity-db")
    if (args.env_file or "env" in args.secret) and not (
            args.local and (password or args.users)):
        parser.error("--env-file is the key of those who log in: with "
                     "--local and --password-file or --users")
    return args


def daemon(args) -> None:
    """Install or reinstall the service, as *args* say; the bundle of the
    page in the browser is built now, its errors told here, and the
    service installed before is removed only once all is ready."""
    if args.daemon == "install" and service_file().exists():
        sys.exit(f"A service of the REPL is installed ({service_file()}): "
                 "--daemon reinstall replaces it")
    manager()
    command = service_command(args)
    check_service_python(command, args.local, args.dashboard)
    if not (args.local or args.pr is not None or args.run_id is not None):
        prepare_site(args.site, args.rebuild, args.embeddings,
                     clear=args.clear, engines=args.engines)
    if args.daemon == "reinstall":
        remove_service()
    install_service(command)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.hash_password:
        return ask_password_hash()
    if args.daemon == "remove":  # whatever the other options
        return remove_service()
    if args.daemon == "status":
        return service_status()
    if (args.list_users or args.add_user or args.set_password
            or args.set_groups or args.set_key or args.set_group_key
            or args.set_llm or args.set_group_llm or args.own_key
            or args.claude_code or args.default_llm or args.copy_llm
            or args.remove_user or args.list_requests
            or args.approve_request or args.decline_request
            or args.merge_orcid or args.separate_orcid):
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
    if users and args.local:
        for name, assistant in users_assistants(users).items():
            print(f"{name}: the AI assistant answers with "
                  f"{assistant or 'the key their page gives'}", flush=True)
    if args.daemon:
        return daemon(args)
    backend = engines = None
    if args.local and (users or password) and not args.unconfined:
        # The statements of those who log in read the engines' data only,
        # and write no file of the server: they run with its rights.
        from neurolang.confine import CONFINE_ENV

        os.environ[CONFINE_ENV] = str(args.data_dir.resolve())
        print("The users' statements read the data of "
              f"{args.data_dir.resolve()} only, and write no file "
              "(--unconfined lifts it)", flush=True)
    if args.local:
        from neurolang_apps.utils.tui.local_backend import LocalBackend

        # How large the files the pages upload may be (session.Uploads).
        uploads = {"most_file": int(args.max_upload_mb * (1 << 20)),
                   "most_all": int(args.max_uploads_mb * (1 << 20))}
        args.site = args.site / "local"
        engines = prepare_local_site(
            args.site, args.engines, bool(users), args.default_engine,
            users and engines_path(users.path))
        page = engines.page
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
                return session_identity(users, name, strip)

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
    elif args.pr is not None or args.run_id is not None:
        page = fetch_site(args)
    else:
        page = prepare_site(
            args.site, args.rebuild, args.embeddings, clear=args.clear,
            engines=args.engines, downloads=args.downloads,
        )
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
                         if args.mcp else None)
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
