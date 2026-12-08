"""The files and constants the server's modules share."""

import sys
from pathlib import Path

import yaml


DOC = Path(__file__).resolve().parents[2] / "doc"
BUNDLE_SCRIPT = DOC / "make_repl_bundle.py"
PAGE = DOC / "_static" / "repl"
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
# ':'), in the group guest; they bring their own key.
GUEST_PREFIX = "guest:"
GUEST_GROUP = "guest"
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
# Where the text embeddings are kept between builds: making them takes
# torch, the abstracts of the studies from PubMed and a while.
DEFAULT_EMBEDDINGS = Path(DEFAULTS["embeddings"]).expanduser()
# What the engines of the bundle download (atlases, templates, studies), a
# directory each, kept for the next build: a source down (OSF, GitHub) then
# stops no rebuild.
DEFAULT_DOWNLOADS = Path(DEFAULTS["downloads"]).expanduser()
DEFAULT_UPLOADS = Path(DEFAULTS["uploads_dir"]).expanduser()
DEFAULT_MCP_RESULTS = Path(DEFAULTS["mcp_results_dir"]).expanduser()
# The repository whose CI uploads the site of each pull request, and the
# artifacts holding it (.github/workflows/docs.yml).
REPOSITORY = "NeuroLang/NeuroLang"
ARTIFACTS = ("repl-pr-", "documentation-html")
# The run whose site a downloaded site is, in that site.
RUN_FILE = ".neurolang-run"
# The checkout the server runs from, which the console's update brings to
# the upstream of its branch (origin/master), and the project whose
# extras installed the update keeps.
CHECKOUT = Path(__file__).resolve().parents[2]
WORKSPACE = "neurolang-workspace"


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
