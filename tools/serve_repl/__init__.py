"""
Serve the REPL in the browser on this machine, with NeuroLang in its Python.

The page (``doc/_static/repl``) is static: this script puts it, with the
logo, in SITE/local, with a ``bundle.json`` telling it to have this server
answer, and serves SITE on this machine, telling the browser not to cache.
The page's worker (``local_worker.js``) sends what it is asked to this
server, which builds the engine from DIR (``neurolang_data`` by default, as
``neurolang-query``), with all of its analyses unless ``--light``, and runs
the REPL (``neurolang_apps.utils.tui.local_backend``).

Usage, from a checkout::

    uv run --extra apps --extra tui --extra llm neurolang-repl-serve
        [--port 8766] [--data-dir DIR] [--resolution MM] [--light]
        [--engine NAME ...] [--no-prepare] [--default-engine NAME]
        [--site SITE] [--no-browser] [--host 0.0.0.0 --server-name NAME ...]

the command of the workspace's root project, or ``python -m serve_repl``
(``--local``, which older configurations and services give, does nothing).
The page offers the engines ``neurosynth_iit`` (Neurosynth with the tracts
of the IIT atlas, which it starts with), ``neurosynth``, ``neurostore`` and
``neurostore_iit`` (NeuroStore with the same tracts; a select at its top, or
``?engine=neurostore``), unless ``--engine`` names the ones to offer. It
opens the page in the browser. The server builds each engine once, in a
process of its own, unless ``--no-prepare``: what it downloads and the
tables it finds are kept in DIR, so that a session starts from them, without
the network. Without ``--users`` it does so before serving; with it, it
serves at once and prepares the engines meanwhile, a session of one not yet
prepared waiting for it. The page starts with ``--default-engine``; the
admin console turns engines off and chooses another
(:class:`EngineChoice`). The page is as fast, and has as much memory, as
this machine. It serves this machine only, unless ``--host``: anyone it
serves can run queries, and save files, in its Python.

Without a password, the server answers only the requests sent to
``localhost``, ``127.0.0.1``, ``::1``, ``--host`` (unless ``0.0.0.0`` or
``::``) and the names of ``--server-name NAME`` (repeated for several): a
page of another site, whose name it made lead to this machine (DNS
rebinding), is refused. Those of the network need ``--server-name`` with the
name or the address they use (``--host 0.0.0.0 --server-name
repl.lab.org``).

HTTPS, with a certificate and its private key in PEM files (the key may be
in the certificate's file; its passphrase, if any, on the first line of
``--key-password-file``, else asked in a terminal)::

    uv run --extra apps --extra tui --extra llm neurolang-repl-serve
        --cert CERT.pem [--key KEY.pem]
        [--key-password-file FILE]

A password, on the first line of FILE (not on the command line; as it is,
but for its line ending, as the passphrase of ``--key-password-file``), that
the browser asks every visitor for (HTTP Basic, any user name; with ``--cert``
unless on this machine only); the key of the AI assistant that those with
the password use, unless their page gives one: the
NAME=VALUE lines of ENV (the variable that the provider's ``api_key_env``
names, in ``~/.config/neurolang/llm.yaml``, e.g. ``ALBERT_API_KEY=...``),
put in the server's environment, so that the key never reaches a browser::

    uv run --extra apps --extra tui --extra llm neurolang-repl-serve
        --cert CERT.pem --key KEY.pem --password-file FILE [--env-file ENV]

The site's main page, ``/``, leads to the REPL (unless the site has its own,
the documentation's).

Users, each with a password, rather than one password: ``--users FILE``, a
YAML file of their password hashes (``--hash-password`` prints one;
``--add-user NAME --groups admin``, ``--set-password``, ``--set-groups``,
``--set-key NAME VARIABLE``, ``--set-group-key GROUP VARIABLE``,
``--remove-user`` and ``--list-users`` change it from the command line)
and, for each user or group, the variables of their sessions (``env``: the
key of their assistant; a user's own over their group's). Each tab of a
user has a session of its own, in a process forked from that of the builder
of its engine, which builds it once
(``neurolang_apps.utils.tui.sessions``), at most ``--max-sessions`` at once,
ended after ``--idle-minutes`` unused. Each user changes their password at
``/account``. The users of the group ``admin``
have the admin console at ``/admin``: the users, their groups and their
assistant's key (whose, never the key), the sessions, and the ratings of
``--feedback-db FILE``, a SQLite database of the ratings of the page, signed
by the user's name and groups. Its *Update and restart* asks whether the
upstream of the checkout's branch (origin/master) moved; if so, it brings
the checkout there (a fast-forward only), the environment to the lock
(``uv sync --frozen --inexact`` with the extras installed) and restarts the
server, which ends the sessions.

As a service of this user, started now and at each login, serving as the
other options say::

    uv run --extra apps --extra tui --extra llm neurolang-repl-serve
        --daemon install [OPTIONS]
    uv run --extra apps --extra tui --extra llm neurolang-repl-serve
        --daemon reinstall [OPTIONS]
    uv run --extra apps --extra tui --extra llm neurolang-repl-serve
        --daemon remove

a unit of systemd's user manager (``~/.config/systemd/user/``; ``loginctl
enable-linger`` keeps it running after logout), or a launchd agent on macOS
(``~/Library/LaunchAgents/``). ``install`` checks first that the Python can
serve; the service runs ``python -m serve_repl`` with the Python of the
environment installing it (``uv run``'s ``.venv/bin/python``), or
``--python PATH`` (a name is looked for in the PATH), and its PATH, with no
browser and the
paths made absolute; the other variables of this shell (API keys...) it
does not get. The service installed before is removed by ``reinstall``
only once the new one's Python is checked to serve; if the
service manager fails, the service is removed and the error told.
``remove`` needs no other option.

A port below 1024 (443) needs a service of the system. As root on Linux,
``--service-user USER`` installs one (``/etc/systemd/system/``), running as
USER rather than root: it may bind the port (``CAP_NET_BIND_SERVICE``) and
gains no other privilege, nor do the sessions it forks, so that a statement
escaping its confinement has USER's rights, not root's::

    sudo -H XDG_RUNTIME_DIR=/run/user/0 .venv/bin/python -m serve_repl \\
        --daemon reinstall --config server.yaml --service-user neurolang

``reinstall`` removes the service of root's user manager too, if there is
one (its ``XDG_RUNTIME_DIR`` lets it stop it). USER must be able to run the
Python of the service, read the server's files (the configuration, the
certificate and its key, the secrets, the users) and write in its folders
(that of the users file, of the databases, the uploads, the data): the
install checks it, as USER, and tells what is lacking. Its *Update and
restart* then runs git and uv as USER, who should own the checkout.

A connection that says nothing for a minute (its TLS handshake, its request)
is closed, and the body of a request to ``/api/`` is a JSON object of 1 MB at
most. A POST is answered only if it is the page's: in JSON
(``Content-Type: application/json``, which a form of another site cannot
send), and from this site if the browser gives its ``Origin``.
"""

# The names of the modules, as those of the package.
import getpass  # noqa: F401
import os  # noqa: F401
import shutil  # noqa: F401
import subprocess  # noqa: F401
import sys  # noqa: F401
import time  # noqa: F401

from . import orcid  # noqa: F401
from .config import (  # noqa: F401
    DOC, BUNDLE_SCRIPT, PAGE, LOGO, DEFAULTS_FILE, DEFAULTS, DEFAULT_SITE,
    ADMIN_PAGE, ACTIVITY_PAGE, CHART_JS, ACTIVITY_PATHS, ACCOUNT_PAGE,
    LOGIN_PAGE, MOST_UPLOAD_BYTES, UPLOAD_TYPE, LOGIN_PATHS, ORCID_COOKIE,
    REQUEST_COOKIE, ORCID_MINUTES, HEALTH_PATH, MCP_PATH, MCP_FILES, MCP_TAB,
    MCP_FILE_TYPES, DASHBOARD_PREFIX, LOGIN_COOKIE, LOGIN_DAYS, GUEST_PREFIX,
    GUEST_GROUP, WELCOME_MAX, BRING_KEY_ENV, ASSISTANT_ENV, OWN_KEY_ENV, PRICES_ENV,
    ASSISTANTS_ENV, CLAUDE_CODE, MULTI_USER_ENV, SHORTEST_PASSWORD,
    DEFAULT_UPLOADS, DEFAULT_MCP_RESULTS, write_json,
    read_file, read_password, NOT_CONFIGURED, read_config, SECRETS,
    read_secrets, read_env_file, endpoints_path, SPARQL_RECORDS, PRESET_FIELDS, SIGN_UP_NOTE,
    CALL_LIMITS)
from .preparation import (  # noqa: F401
    bundle_script, bundle_engines, copy_page, _prepare_engine,
    _prepare_in_child, prepare_engines, Preparation, prepare_local_site,
    engines_path, EngineChoice, feedback_target, AllowedEndpoints)
from .accounts import (  # noqa: F401
    SCRYPT, hash_password, _verify, _checked, _unknown, check_password, _env,
    read_users_file, read_users, Users, _mcp_digest)
from .assistant import (  # noqa: F401
    _read_assistant, _budget_of, _used, _over_budget, _asks, _month_start,
    _assistants, _store_assistants, _label, _change_assistant, _change_budget,
    _check_assistant_effort, _assistant_of, server_key_names, _default_name,
    _providers, _change_env, key_status, users_assistants, default_assistant, _timeout_of, _number, BUDGET_UNITS)
from .sessions import (  # noqa: F401
    guest_identity, session_identity, _fingerprint, sign_login, check_login)
from .service import (  # noqa: F401
    CHECKOUT, WORKSPACE, _run, _git, update_check, UPDATING, STARTS, update,
    installed_extras, _give_back, SERVICE, LAUNCHD_LABEL, service_file,
    interpreter, service_command, service_environment, systemd_quote,
    systemd_unit, launchd_plist, manager, service_manager, SERVICE_IMPORTS,
    LOCAL_IMPORTS, LOCAL_EXTRAS, DASHBOARD_IMPORTS, check_service_python,
    install_service, remove_service, service_status, SYSTEM_UNITS,
    installed_services, service_paths, check_service_files, find_uv)
from .handlers import (  # noqa: F401
    Handler, TooLarge, LocalHandler, Server, tls_context, _tls_reason,
    LOCAL_NAMES, make_server, write_index, local_page, _since, _zone)
from .cli import (  # noqa: F401
    parse_args, daemon, ask_password, ask_password_hash, manage_users, main,
    serve, _interrupt, start_dashboard)
