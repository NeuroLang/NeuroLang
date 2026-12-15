"""Constants, defaults, and the files of the options of the REPL server."""

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import yaml


DOC = Path(__file__).resolve().parents[2] / "doc"


BUNDLE_SCRIPT = DOC / "make_repl_bundle.py"


PAGE = DOC / "_static" / "repl"
#: The page's settings (settings.yaml, sparql) the admin console may change.
SPARQL_RECORDS = ("records", "max_records")
#: The fields of a preset of the endpoint form (settings.yaml, sparql.presets).
PRESET_FIELDS = ("label", "url", "query", "description", "live",
                 "templates")


LOGO = DOC / "_static" / "logo"


# The defaults of the options, the one place they are written.
DEFAULTS_FILE = Path(__file__).with_name("defaults.yaml")


DEFAULTS = yaml.safe_load(DEFAULTS_FILE.read_text(encoding="utf-8"))


DEFAULT_SITE = Path(DEFAULTS["site"]).expanduser()


# The admin console of the users (--users), served at /admin.
ADMIN_PAGE = Path(__file__).with_name("admin.html")


# The page of the activity of the users (--activity-db), and the chart
# library it draws with (Chart.js, MIT, in vendor/ as NiiVue is in the
# REPL's).
ACTIVITY_PAGE = Path(__file__).with_name("activity.html")


CHART_JS = Path(__file__).parent / "vendor" / "chartjs" / "chart.umd.min.js"


ACTIVITY_PATHS = ("/admin/activity", "/admin/vendor/chart.umd.min.js",
                  "/admin/api/activity/report", "/admin/api/activity/inputs",
                  "/admin/api/activity/entry")


# The page of a user's account (--users), served at /account.
ACCOUNT_PAGE = Path(__file__).with_name("account.html")


# The page where a user logs in (--users), served at /login, and the cookie
# of a login, kept so many days.
LOGIN_PAGE = Path(__file__).with_name("login.html")


# The most bytes of a file a page uploads, as a session keeps one
# (neurolang_apps.utils.tui.session.MOST_UPLOAD_BYTES).
MOST_UPLOAD_BYTES = 50 << 20


# Its type: not one a form of another site can send without asking first.
UPLOAD_TYPE = "application/x-neurolang-upload"


LOGIN_PATHS = ("/login", "/login/guest", "/login/options", "/login/orcid",
               "/login/orcid/callback", "/login/request", "/logout")


# The cookies of a sign-in with ORCID on its way (its state and where to go
# then), and of an iD of no user who may ask for an account; minutes.
ORCID_COOKIE = "neurolang_orcid"


REQUEST_COOKIE = "neurolang_request"


ORCID_MINUTES = 15


# Whether the server serves, for a monitor, without a login.
HEALTH_PATH = "/health"


# The MCP endpoint (--mcp): an MCP client's requests, with the user's token
# (Authorization: Bearer), to their own session, the tab MCP_TAB; and the
# files of its answers, for the users logged in.
MCP_PATH = "/mcp"


MCP_FILES = "/mcp/files/"


# The sign-in of an MCP client that asks for one (OAuth 2.1, as the MCP
# specification has it, which claude.ai's connectors need): where it finds
# how, what it asks of the server, the page where the user lets it in, and
# its page.
OAUTH_RESOURCE = "/.well-known/oauth-protected-resource"


OAUTH_SERVER = "/.well-known/oauth-authorization-server"


OAUTH_PATHS = {"register": "/oauth/register", "authorize": "/oauth/authorize",
               "token": "/oauth/token"}


OAUTH_PAGE = Path(__file__).with_name("authorize.html")


# The headers of that page: no other site frames it (the user's click is
# theirs).
OAUTH_PAGE_HEADERS = (("Content-Security-Policy", "frame-ancestors 'none'"),)


# What the client asks without a login: the user's is in the code it gives.
OAUTH_OPEN = (OAUTH_SERVER, OAUTH_PATHS["register"], OAUTH_PATHS["token"])


# How many seconds the code of an authorisation is good for, what it is
# signed for (a login cookie is not one), how many days a client's
# registration is good for, and how many tokens a user may have from their
# clients at once (the oldest goes).
OAUTH_CODE_SECONDS = 60


OAUTH_CODE_KIND = "code"


OAUTH_CLIENT_DAYS = 365


OAUTH_TOKENS = 8


MCP_TAB = "mcp"


MCP_FILE_TYPES = {
    ".html": "text/html; charset=utf-8", ".csv": "text/csv; charset=utf-8",
    ".dl": "text/plain; charset=utf-8", ".nii.gz": "application/gzip",
    ".png": "image/png",
}


# The dashboard (--dashboard), Datasette, for the admins:
# neurolang_apps.utils.tui.dashboard.PREFIX.
DASHBOARD_PREFIX = "/admin/logs/"


LOGIN_COOKIE = "neurolang_login"


LOGIN_DAYS = 7


# A guest (--guests): a name of its own, which no user has (theirs have no
# ':'), in the group guest; they bring their own key, unless an admin gave
# that group an assistant, which they answer with.
GUEST_PREFIX = "guest:"


GUEST_GROUP = "guest"
# What the page shows under the answers to a guest who asked the questions
# allowed (--guest-questions).
SIGN_UP_NOTE = ('<p><a href="/logout">Sign in with ORCID</a> and ask for an '
                "account to go on with your own sessions.</p>")
#: The characters of the welcome message of the login page, at most.
WELCOME_MAX = 2000
#: The limits of an assistant on the calls to its model, by question
#: (``max_calls``) and by month of each of its users (``monthly_calls``).
CALL_LIMITS = ("max_calls", "monthly_calls")


BRING_KEY_ENV = "NEUROLANG_REPL_BRING_KEY"


# The variables of a session's process telling its user's assistant (JSON:
# provider, model, base_url, key) and that they may not give their own key.
ASSISTANT_ENV = "NEUROLANG_REPL_LLM"


OWN_KEY_ENV = "NEUROLANG_REPL_OWN_KEY"


PRICES_ENV = "NEUROLANG_LLM_PRICES"  # that of llm.config


# The assistants a user may choose among (id and label, never a key) and the
# one they have, for the page's chooser.
ASSISTANTS_ENV = "NEUROLANG_REPL_LLMS"


# The provider of an assistant that is Claude Code: no key, the sign-in of
# whoever runs the server, for those whom the admin allows it (claude_code).
CLAUDE_CODE = "claude-code"


# "1" in the sessions of the users: the sign-in to Claude of whoever runs the
# server is not theirs (neurolang_apps.utils.llm.config.MULTI_USER_ENV).
MULTI_USER_ENV = "NEUROLANG_REPL_USERS"


# The shortest password a user gives themselves.
SHORTEST_PASSWORD = 8


DEFAULT_UPLOADS = Path(DEFAULTS["uploads_dir"]).expanduser()


DEFAULT_MCP_RESULTS = Path(DEFAULTS["mcp_results_dir"]).expanduser()


def endpoints_path(users_path: Path) -> Path:
    """The file of the admin console's list of the SPARQL endpoints the
    sessions may ask, next to the users file."""
    users_path = Path(users_path)
    return users_path.with_name(users_path.name + ".endpoints.json")


def write_json(path: Path, data) -> None:
    """Write *data* in the JSON file *path* at once: a reader finds it
    whole, before or after."""
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".write-")
    try:
        with os.fdopen(handle, "w") as file:
            json.dump(data, file)
            file.write("\n")
        os.chmod(temporary, 0o644)  # the page reads bundle.json
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


def read_file(path: Path) -> str:
    """Return the text of the file *path*; stop, telling why, if it cannot
    be read."""
    try:
        return path.read_text()
    except OSError as error:
        sys.exit(f"{path} cannot be read: {error.strerror or error}")


def read_password(path: Path) -> str:
    """Return the password in the first line of the file *path*, as it is
    but for its line ending."""
    password = read_file(path).partition("\n")[0].rstrip("\r")
    if not password:
        sys.exit(f"The password file {path} has no password on its first line")
    return password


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
