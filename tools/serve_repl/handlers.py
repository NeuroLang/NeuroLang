"""The HTTP handlers and server of the REPL server, and its TLS."""

import base64
import collections
import getpass
import hashlib
import hmac
import http.server
import json
import os
import queue
import secrets
import socketserver
import ssl
import sys
import threading
import time
import traceback
import urllib.parse
from pathlib import Path

from . import orcid, oauth
from .config import (
    OAUTH_RESOURCE, OAUTH_SERVER, OAUTH_PATHS, OAUTH_OPEN, OAUTH_PAGE,
    OAUTH_PAGE_HEADERS, OAUTH_CODE_SECONDS,
    SIGN_UP_NOTE,
    ADMIN_PAGE, ACTIVITY_PAGE, CHART_JS, ACTIVITY_PATHS,
    ACCOUNT_PAGE, LOGIN_PAGE, MOST_UPLOAD_BYTES, UPLOAD_TYPE, LOGIN_PATHS,
    ORCID_COOKIE, REQUEST_COOKIE, ORCID_MINUTES, HEALTH_PATH, MCP_PATH,
    MCP_FILES, MCP_TAB, MCP_FILE_TYPES, DASHBOARD_PREFIX, LOGIN_COOKIE,
    LOGIN_DAYS, GUEST_PREFIX, GUEST_GROUP, CLAUDE_CODE, SHORTEST_PASSWORD,
    read_password)
from .assistant import (
    _used, _over_budget, _asks, _month_start, _default_name, _providers)
from .sessions import sign_login, check_login
from .service import CHECKOUT, update_check, update


class Handler(http.server.SimpleHTTPRequestHandler):
    """Serves files uncached, the page's scripts as JavaScript modules."""

    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".mjs": "text/javascript",
        ".json": "application/json",
    }

    #: The password every request must give (HTTP Basic, any user name),
    #: as bytes; None: none.
    password = None
    #: Without a password, the names of the host a request may be sent to
    #: (its ``Host``): another one may be a page of another site whose name
    #: now leads here (DNS rebinding).
    names = frozenset()
    #: How long a connection may say nothing (its TLS handshake, its
    #: request, its body), in seconds.
    timeout = 60
    #: The longest body of a request, in bytes.
    MAX_BODY = 1 << 20
    #: Or the users, each with the hash of their password (see
    #: :func:`hash_password`); None: none.
    users = None
    #: The user of the request, once authorised ("" without users).
    user = ""

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format, *args):
        pass  # the downloads of the page are many and of no interest

    def parse_request(self):
        """Read the request, and answer 401 to one without the password,
        or, if there is none, 403 to one sent to a host not of
        ``names``, and 403 to a POST not of this site's page: then it goes
        no further, whatever its method."""
        if not super().parse_request():
            return False
        path = urllib.parse.urlsplit(self.path).path
        if path == HEALTH_PATH:
            return True  # open to all, monitors: it tells nothing of users
        if self.users is not None and path in LOGIN_PATHS:
            return True  # open to all; a POST is checked there
        if self.mcp and path == MCP_PATH:
            # An MCP client: the user's token, no cookie (so no request of
            # another site's page), whatever the method.
            return self._mcp_authorised()
        if self.mcp and (path in OAUTH_OPEN or
                         path.startswith(OAUTH_RESOURCE)):
            return True  # an MCP client signing in; the user's is a code
        if self.password is None and self.users is None:
            try:
                host = urllib.parse.urlsplit(
                    "//" + (self.headers.get("Host") or "")).hostname
            except ValueError:  # an IPv6 address without its ]
                host = None
            if host not in self.names:
                self.send_error(403, "Unknown host", (
                    f"This server does not answer to {host}: if it is its "
                    f"name, serve it with --server-name {host}, or with a "
                    "password"
                ))
                return False
        elif not self._authorised():
            if self.users is not None:
                # The login page for a page the browser opens; for the rest
                # a 401 without a challenge, which would have the browser
                # ask.
                if self.command == "GET" and \
                        "text/html" in self.headers.get("Accept", ""):
                    target = urllib.parse.quote(self.path, safe="/")
                    self._reply(303, b"", "text/plain", [
                        ("Location", f"/login?next={target}")])
                else:
                    self._reply_json({"error": "log in first: /login"}, 401)
                return False
            self.send_response(401)
            self.send_header(
                "WWW-Authenticate",
                'Basic realm="NeuroLang REPL", charset="UTF-8"'
            )
            self.send_header("Content-Length", "0")
            self.end_headers()
            return False
        if self.command == "POST" and not self._same_site():
            self.send_error(403, "A request of this site's page only")
            return False
        return True

    def _mcp_authorised(self) -> bool:
        """Whether the request has a user's MCP token (Authorization:
        Bearer), who is then its user; else answer 401."""
        given = self.headers.get("Authorization") or ""
        scheme, _, token = given.partition(" ")
        user = self.users.mcp_user(token.strip()) \
            if scheme.lower() == "bearer" and token.strip() else None
        if user is None:
            self._reply_json(
                {"error": "an MCP token is needed: create yours on your "
                 "account page (/account)"}, 401,
                [("WWW-Authenticate",
                  'Bearer realm="NeuroLang MCP", resource_metadata='
                  f'"{self._origin()}{OAUTH_RESOURCE}"')])
            return False
        self.user = user
        return True

    def _same_site(self) -> bool:
        """Whether a POST comes from this site's page: in JSON, which
        another site's form cannot send without asking first, and from
        this site, if the browser says where from. The browser would
        otherwise add the login to a form another site sends here. A file
        the page uploads comes as UPLOAD_TYPE, which no form sends either."""
        if self.headers.get_content_type() not in ("application/json",
                                                   UPLOAD_TYPE):
            return False
        origin = self.headers.get("Origin")
        return origin is None or \
            urllib.parse.urlsplit(origin).netloc == self.headers.get("Host")

    #: The sessions of the users (--users), for the console.
    sessions = None
    #: The feedback database, for the console.
    feedback_db = None
    #: The dashboard (--dashboard), for the console.
    dashboard = None
    #: When the server started (time.monotonic), for /health.
    started = 0.0
    #: Whether MCP clients are answered (--mcp), and where the files of
    #: their answers go.
    mcp = False
    mcp_results = None

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        if path == HEALTH_PATH:
            return self._health()
        if self.users is not None and path in LOGIN_PATHS:
            return self._guarded(self._login, path)
        if self._is_oauth(path):
            return self._guarded(self._oauth, path)
        if path == "/admin" or path.startswith("/admin/"):
            return self._admin(path)
        if path == "/account" or path.startswith("/account/"):
            return self._account(path)
        return super().do_GET()

    def do_POST(self):
        path = urllib.parse.urlsplit(self.path).path
        if self.users is not None and path in LOGIN_PATHS:
            return self._guarded(self._login, path)
        if self._is_oauth(path):
            return self._guarded(self._oauth, path)
        if path.startswith("/admin/"):
            return self._admin(path)
        if path.startswith("/account/"):
            return self._account(path)
        self.send_error(404)

    def _account(self, path: str):
        """The page of the user's account, ``/account``: who they are, and
        a new password they give themselves (the current one first)."""
        self._guarded(self._account_answer, path)

    def _origin(self) -> str:
        """The address of this server, as the request has it."""
        return f"{self._scheme()}://{self.headers.get('Host')}"

    def _is_oauth(self, path: str) -> bool:
        return self.mcp and (path in (*OAUTH_OPEN, OAUTH_PATHS["authorize"])
                             or path.startswith(OAUTH_RESOURCE))

    def _oauth(self, path: str):
        """The sign-in of an MCP client that asks for one (see
        :mod:`oauth`): what the server tells of itself, a client's
        registration (its client_id holds its redirect addresses, which are
        checked each time), the page where the user lets it in, the code
        that gives, and the token that code is given back for. An error is
        told by its OAuth code."""
        origin = self._origin()
        if path.startswith(OAUTH_RESOURCE):
            return self._reply_json(oauth.resource_metadata(origin))
        if path == OAUTH_SERVER:
            return self._reply_json(oauth.server_metadata(origin))
        if path == OAUTH_PATHS["register"]:
            uris = self._body().get("redirect_uris")
            if not isinstance(uris, list) or not uris:
                raise ValueError("invalid_redirect_uri")
            uris = [oauth.check_redirect(str(u)) for u in uris]
            return self._reply_json({
                "client_id": oauth.new_client(self.login_secret, uris),
                "redirect_uris": uris,
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none"}, 201)
        if path == OAUTH_PATHS["token"]:
            form = urllib.parse.parse_qs(self._bytes(self.MAX_BODY).decode())
            given = {key: values[0] for key, values in form.items()}
            if given.get("grant_type") != "authorization_code":
                raise ValueError("unsupported_grant_type")
            user = oauth.code_user(
                self.login_secret, given.get("code", ""),
                given.get("redirect_uri", ""),
                given.get("code_verifier", ""), given.get("client_id", ""))
            # a code is good once
            now = time.time()
            for spent, when in list(self.spent_codes.items()):
                if when < now - OAUTH_CODE_SECONDS:  # expired anyway
                    self.spent_codes.pop(spent, None)
            if self.spent_codes.setdefault(given["code"], now) is not now:
                raise ValueError("invalid_grant")
            return self._reply_json({
                "access_token": self.users.new_mcp_token(user, oauth=True),
                "token_type": "Bearer"})
        # the page where the user lets the client in, then their answer
        if self.user.startswith(GUEST_PREFIX):
            raise ValueError("a guest has no account to sign in with")
        if self.command == "GET":
            query = urllib.parse.parse_qs(
                urllib.parse.urlsplit(self.path).query)
            self._authorization({k: v[0] for k, v in query.items()})
            return self._reply(200, OAUTH_PAGE.read_bytes(),
                               "text/html; charset=utf-8", OAUTH_PAGE_HEADERS)
        asked = self._body()
        redirect, challenge, state, client_id = self._authorization(asked)
        answer = {"state": state} if state else {}
        if asked.get("allow"):
            answer["code"] = oauth.new_code(
                self.login_secret, self.user, challenge, redirect, client_id)
        else:
            answer["error"] = "access_denied"
        return self._reply_json({"redirect": redirect + (
            "&" if urllib.parse.urlsplit(redirect).query else "?"
        ) + urllib.parse.urlencode(answer)})

    def _authorization(self, asked: dict) -> tuple:
        """The redirect address, the PKCE challenge, the state and the
        client_id of what a client asks for (a code, S256; the address is
        one the client registered), or a ValueError telling what is
        wrong."""
        if asked.get("response_type", "code") != "code" or \
                asked.get("code_challenge_method", "S256") != "S256" \
                or not asked.get("code_challenge"):
            raise ValueError("invalid_request")
        redirect = oauth.check_redirect(str(asked.get("redirect_uri", "")))
        return (redirect, str(asked["code_challenge"]),
                str(asked.get("state", "")),
                oauth.check_client(self.login_secret,
                                   str(asked.get("client_id", "")), redirect))

    def _guarded(self, answer, path: str):
        """Answer the request to *path* with *answer*; a ValueError is told
        (the request's, or the console's own messages), another error by
        its kind only, its traceback in the log."""
        try:
            return answer(path)
        except ValueError as error:
            return self._reply_json(
                {"error": str(error)},
                413 if isinstance(error, TooLarge) else 400)
        except Exception as error:
            traceback.print_exc()
            return self._reply_json({"error": type(error).__name__}, 500)

    def _account_answer(self, path: str):
        if self.users is None:
            return self._reply_json({"error": "no users"}, 404)
        if path in ("/account", "/account/"):
            return self._reply(200, ACCOUNT_PAGE.read_bytes(),
                               "text/html; charset=utf-8")
        if self.user.startswith(GUEST_PREFIX):  # no account: only who
            if path == "/account/api/me" and self.command == "GET":
                return self._reply_json({
                    "name": "guest", "guest": True, "groups": [GUEST_GROUP],
                    "admin": False, "providers": _providers(),
                    "assistant": self.users.status(self.user),
                })
            return self._reply_json(
                {"error": "A guest has no account: bring your key in the "
                 "page"}, 403)
        if path == "/account/api/me" and self.command == "GET":
            entry = self.users.current().get(self.user, {})
            return self._reply_json({
                "name": self.user, "groups": self.users.groups(self.user),
                "orcid_name": entry.get("orcid_name", ""),
                "orcid": entry.get("orcid", ""),
                "orcid_only": "password" not in entry,
                "orcid_signs_in": self.orcid is not None,
                "admin": self.users.is_admin(self.user),
                "assistant": self.users.status(self.user),
                "providers": _providers(),
                "mcp": bool(self.mcp),
                "mcp_token": self.users.has_mcp_token(self.user),
            })
        if path == "/account/api/mcp-token" and self.command == "POST":
            if not self.mcp:
                return self._reply_json({"error": "no MCP here"}, 404)
            if self._body().get("revoke"):
                self.users.revoke_mcp_token(self.user)
                return self._reply_json({"ok": True})
            return self._reply_json({
                "token": self.users.new_mcp_token(self.user),
                "url": f"{self._origin()}{MCP_PATH}",
            })
        if path == "/account/api/llm" and self.command == "POST":
            if not self.users.own_key(self.user):
                return self._reply_json({"error": "Your assistant's key is "
                                         "the one your admin set"}, 403)
            body = self._body()
            if body.get("provider") == CLAUDE_CODE:
                return self._reply_json({"error": "Claude Code uses the "
                                         "server's sign-in: an admin gives "
                                         "it"}, 403)
            self.users.change(self.user, llm={k: body.get(k) for k in (
                "name", "remove", "provider", "model", "base_url", "key",
                "price", "effort")})
            self._refresh_sessions([self.user])
            return self._reply_json({"ok": True})
        if path == "/account/api/llm-choice" and self.command == "POST":
            self.users.choose(self.user, str(self._body().get("id", "")))
            self._refresh_sessions([self.user])
            return self._reply_json({"ok": True})
        if path == "/account/api/budget" and self.command == "GET":
            return self._reply_json({
                "limit": self.users.budget(self.user),
                "used": _used(getattr(self.sessions, "activity", None),
                              self.user)})
        if path == "/account/api/spend" and self.command == "GET":
            activity = getattr(self.sessions, "activity", None)
            return self._reply_json(activity.spend(
                _month_start(), user=self.user) if activity else [])
        if path == "/account/api/unlink-orcid" and self.command == "POST":
            self._body()
            orcid_id = self.users.unlink_orcid(self.user)
            self._refresh_sessions([self.user])
            return self._reply_json({"ok": True, "orcid": orcid_id})
        if path == "/account/api/merge-into" and self.command == "POST":
            # an ORCID user into an account of theirs, proved by its
            # password: logged in as it then
            body = self._body()
            into = str(body.get("name", ""))
            password = str(body.get("password", "")).encode()
            if not orcid.is_orcid(self.user):
                return self._reply_json({"error": "Your account is not one "
                                         "of ORCID"}, 403)
            if not self.users.check(into, password):
                return self._reply_json(
                    {"error": "That name and password are not a user's"}, 403)
            self.users.merge_orcid(self.user, into)
            if self.sessions:
                self.sessions.end(self.user)
            self._refresh_sessions([into])
            return self._reply_json({"ok": True, "name": into}, 200, [
                ("Set-Cookie", self._cookie(into, LOGIN_DAYS * 86400))])
        if path == "/account/api/password" and self.command == "POST":
            body = self._body()
            current = str(body.get("current", "")).encode()
            new = str(body.get("new", ""))
            if "password" not in self.users.current().get(self.user, {}):
                return self._reply_json(
                    {"error": "You sign in with ORCID: you have no "
                     "password to change"}, 403)
            if not self.users.check(self.user, current):
                return self._reply_json(
                    {"error": "The current password is not that one"}, 403)
            if len(new) < SHORTEST_PASSWORD:
                return self._reply_json({"error": "The new password has at "
                                         f"least {SHORTEST_PASSWORD} "
                                         "characters"}, 400)
            self.users.change(self.user, password=new)
            # The login made with the old password is out: a new one.
            return self._reply_json({"ok": True}, 200, [
                ("Set-Cookie", self._cookie(self.user, LOGIN_DAYS * 86400))])
        return self._reply_json({"error": "not found"}, 404)

    def _reply(self, status: int, body: bytes, mime: str, headers=()):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _reply_json(self, value, status: int = 200, headers=()):
        self._reply(status, json.dumps(value).encode(), "application/json",
                    headers)

    def _health(self):
        """Whether the server serves, for a monitor: 200, or 503 if its
        sessions can no longer start (their builder ended); and for how
        long it has."""
        dead = getattr(self.sessions, "dead", None)
        answer = {"ok": not dead,
                  "uptime_seconds": round(time.monotonic() - self.started)}
        if dead:
            answer["error"] = dead
        self._reply_json(answer, 503 if dead else 200)

    def _admin(self, path: str):
        """The admin console, ``/admin``, and what it asks, for the users
        of the group admin only."""
        if self.users is None or not self.users.is_admin(self.user):
            return self._reply_json({"error": "for the admins only"}, 403)
        self._guarded(self._admin_answer, path)

    def _admin_answer(self, path: str):
        if path == "/admin/logs" or path.startswith(DASHBOARD_PREFIX):
            return self._dashboard(path)
        if self.command == "POST":
            answer = self._admin_change(path, self._body())
            self._reply_json(answer)
            if answer.get("restarting"):  # once the page has its answer
                self.server.restarting = True
                threading.Thread(target=self.server.shutdown,
                                 daemon=True).start()
            return
        if path in ("/admin", "/admin/"):
            return self._reply(200, ADMIN_PAGE.read_bytes(),
                               "text/html; charset=utf-8")
        if path == "/admin/api/state":
            return self._reply_json(self._admin_state())
        if path == "/admin/api/feedback":
            return self._reply_json(self._admin_feedback())
        if path == "/admin/api/update":
            return self._reply_json(update_check())
        activity = getattr(self.sessions, "activity", None)
        if path == "/admin/api/usage":
            return self._reply_json(activity.totals() if activity else [])
        if path == "/admin/api/spend":
            return self._reply_json(activity.spend(_month_start())
                                    if activity else [])
        if path in ACTIVITY_PATHS:
            return self._activity(path, activity)
        if path == "/admin/activity.jsonl" and activity:
            # The log of a user, ?user=NAME, an event a line.
            query = urllib.parse.urlsplit(self.path).query
            user = urllib.parse.parse_qs(query).get("user", [""])[0]
            entries = activity.entries(user)
            if not entries:
                raise ValueError(f"No activity of {user!r}: ?user=NAME")
            text = "".join(json.dumps(e) + "\n" for e in entries)
            name = urllib.parse.quote(user, safe="")
            return self._reply(200, text.encode(), "application/x-ndjson", [
                ("Content-Disposition",
                 f'attachment; filename="activity-{name}.jsonl"')])
        if path == "/admin/feedback.yaml" and self.feedback_db:
            # The examples of the assistant of an engine, ?engine=NAME.
            from neurolang_apps.utils.llm.feedback_server import (
                FeedbackStore, examples_yaml,
            )

            store = FeedbackStore(self.feedback_db)
            query = urllib.parse.urlsplit(self.path).query
            engine = urllib.parse.parse_qs(query).get("engine", [""])[0]
            if engine not in store.engines():
                raise ValueError("No ratings of the engine "
                                 f"{engine!r}: one of ?engine=NAME")
            text = examples_yaml(store, engine)
            return self._reply(200, text.encode(), "application/yaml", [
                ("Content-Disposition",
                 f'attachment; filename="feedback-{engine}.yaml"')])
        return self._reply_json({"error": "not found"}, 404)

    def _dashboard(self, path: str):
        """Pass a GET of the dashboard to Datasette (--dashboard)."""
        if self.dashboard is None:
            return self._reply_json({"error": "no dashboard: start the "
                                     "server with --dashboard"}, 404)
        if self.command != "GET":
            return self._reply_json({"error": "the dashboard is read only"},
                                    405)
        if path == "/admin/logs":
            return self._reply(301, b"", "text/plain",
                               [("Location", DASHBOARD_PREFIX)])
        status, headers, body = self.dashboard.get(self.path)
        mime = dict(headers).pop("Content-Type", "text/plain")
        self._reply(status, body, mime,
                    [h for h in headers if h[0].title() != "Content-Type"])

    def _activity(self, path: str, activity):
        """The page of the activity of the users (--activity-db), its data
        and the chart library it draws with."""
        if path == "/admin/activity":
            return self._reply(200, ACTIVITY_PAGE.read_bytes(),
                               "text/html; charset=utf-8")
        if path == "/admin/vendor/chart.umd.min.js":
            return self._reply(200, CHART_JS.read_bytes(),
                               "text/javascript; charset=utf-8",
                               [("Cache-Control", "max-age=86400")])
        if activity is None:
            return self._reply_json({"error": "no activity log: start the "
                                     "server with --activity-db FILE"}, 404)
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)

        def get(name, default=""):
            return query.get(name, [default])[0]

        since, user, engine = _since(get("days")), get("user"), get("engine")
        group = get("group") or None
        if path == "/admin/api/activity/report":
            return self._reply_json(activity.report(
                since, user or None, engine or None, _zone(get("tz")),
                group=group))
        if path == "/admin/api/activity/inputs":
            try:
                offset = max(0, int(get("offset", "0")))
                limit = min(100, max(1, int(get("limit", "50"))))
            except ValueError:
                raise ValueError("offset and limit are numbers")
            return self._reply_json(activity.inputs(
                since, user or None, engine or None,
                failed=get("failed") == "1", search=get("q")[:200],
                sort=get("sort", "latest"), limit=limit, offset=offset,
                group=group))
        try:
            entry = activity.entry(int(get("id", "0")))
        except ValueError:
            raise ValueError("id is a number")
        if not entry:
            return self._reply_json({"error": "no such input"}, 404)
        return self._reply_json(entry)

    def _prices(self) -> list:
        """The prices of the models by provider, those of the defaults and
        those the admin set (``own``)."""
        try:
            from neurolang_apps.utils.llm.config import DEFAULTS
        except ImportError:  # without the extra llm
            DEFAULTS = {}
        mine = self.users.prices()
        rows = {}
        for own, prices in ((False, DEFAULTS.get("prices") or {}),
                            (True, mine)):
            for provider, named in prices.items():
                for model, price in named.items():
                    rows[provider, model] = {
                        "provider": provider, "model": model, **price,
                        "own": own}
        return [rows[key] for key in sorted(rows)]

    def _admin_state(self) -> dict:
        users = self.users.current()
        groups = self.users.group_envs()
        named = sorted(set(groups) | {g for e in users.values()
                                      for g in e["groups"]})
        activity = getattr(self.sessions, "activity", None)
        return {
            "me": self.user,
            "users": [{"name": name, "groups": entry["groups"],
                       "own_key_set": entry.get("own_key"),
                       "claude_code_set": entry.get("claude_code"),
                       "orcid_name": entry.get("orcid_name", ""),
                       "orcid": entry.get("orcid", ""),
                       "orcid_only": "password" not in entry,
                       **self.users.status(name),
                       **({"used": _used(activity, name)}
                          if self.users.budget(name) else {})}
                      for name, entry in sorted(users.items())],
            "prices": self._prices(),
            "orcid": self.orcid is not None,
            "requests": self.account_requests.list()
            if self.account_requests else [],
            "groups": [{"name": group,
                        "members": sorted(n for n, e in users.items()
                                          if group in e["groups"]),
                        **self.users.group_status(group)}
                       for group in named],
            # the guests: whether they come in, the assistant they answer
            # with (their group's) and the message of the login page
            "guests": {"enabled": self.guests,
                       **self.users.group_status(GUEST_GROUP)},
            # the admin's also have Claude Code (no key; the server's sign-in)
            "providers": [*_providers(), {
                "id": CLAUDE_CODE, "model": "sonnet", "base_url": "",
                "label": "Claude Code (the server's sign-in, no key)"}]
            if _providers() else [],
            "efforts": ["low", "medium", "high", "xhigh", "max"],
            "sessions": self.sessions.info() if self.sessions else None,
            # the memory the sessions share, that of the builder's process
            "builder": getattr(self.sessions, "builder_usage", None),
            # the most queries running at once, and their longest run
            "limits": self.sessions and {
                "running": getattr(self.sessions, "running", None),
                "query_seconds": getattr(self.sessions, "query_seconds",
                                         None),
                "sessions": getattr(self.sessions, "most", None)},
            # the files the pages uploaded, by session (--uploads-dir)
            "uploads": self.sessions.uploads_info()
            if hasattr(self.sessions, "uploads_info") else None,
            "activity": getattr(self.sessions, "activity", None) is not None,
            "dashboard": self.dashboard is not None,
            "feedback": bool(self.feedback_db),
            "feedback_engines": self._feedback_engines(),
            "update": (CHECKOUT / ".git").exists(),
            "engines": self.engines and self.engines.state(),
            "endpoints": self.endpoints and self.endpoints.state(),
        }

    def _feedback_engines(self) -> list:
        if not self.feedback_db:
            return []
        from neurolang_apps.utils.llm.feedback_server import FeedbackStore

        return FeedbackStore(self.feedback_db).engines()

    def _admin_feedback(self) -> list:
        if not self.feedback_db:
            return []
        from neurolang_apps.utils.llm.feedback_server import FeedbackStore

        keep = ("created", "user", "groups", "engine", "question", "query",
                "valid", "error", "status")
        return [{**{key: answer.get(key) for key in keep},
                 "ratings": [{key: rating.get(key) for key in
                              ("created", "user", "verdict", "comment")}
                             for rating in answer["feedback"]]}
                for answer in FeedbackStore(self.feedback_db).answers(
                    limit=200)]

    def _refresh_sessions(self, names) -> None:
        """Give the sessions of the users *names* their user as they are
        now."""
        if self.sessions is not None and hasattr(self.sessions, "refresh"):
            self.sessions.refresh(names)

    def _admin_change(self, path: str, body: dict) -> dict:
        answer = self._admin_changed(path, body)
        name = str(body.get("name", ""))
        if path in ("/admin/api/user", "/admin/api/separate-orcid"):
            self._refresh_sessions([name])
        elif path == "/admin/api/merge-orcid":
            self._refresh_sessions([str(body.get("into", ""))])
        elif path == "/admin/api/price":  # all the users
            self._refresh_sessions(list(self.users.current()))
        elif path == "/admin/api/endpoints":  # all, the guests too
            self._refresh_sessions(None)
        elif path == "/admin/api/group":  # its members
            self._refresh_sessions([n for n, e in self.users.current().items()
                                    if name in e["groups"]])
        elif path == "/admin/api/copy-llm":  # the targets, and their members
            targets = {t[6:] for t in answer["changed"]
                       if t.startswith("group:")}
            self._refresh_sessions([
                n for n, e in self.users.current().items()
                if n in answer["changed"] or targets & set(e["groups"])])
        return answer

    def _admin_changed(self, path: str, body: dict) -> dict:
        name = str(body.get("name", ""))
        if path == "/admin/api/user":
            self.users.change(
                name, password=body.get("password") or None,
                groups=body.get("groups"), env=body.get("env"),
                create=bool(body.get("create")), llm=body.get("llm"),
                own_key=body.get("own_key"),
                claude_code=body.get("claude_code"),
                budget=body.get("budget"),
            )
            choice = body.get("llm_choice")
            if choice == "-":  # the first of theirs answers
                self.users.change(name, llm_choice="")
            elif choice:
                self.users.choose(name, str(choice))
            return {"ok": True}
        if path == "/admin/api/price":
            model = str(body.get("model", ""))
            self.users.set_price(
                str(body.get("provider", "")),
                model, None if body.get("remove") else {
                    "input": body.get("input"),
                    "output": body.get("output")})
            return {"ok": True}
        if path == "/admin/api/copy-llm":
            to = body.get("to") or []
            return {"ok": True, "changed": self.users.copy_assistants(
                str(body.get("from", "")), [to] if isinstance(to, str)
                else [str(t) for t in to], str(body.get("name") or ""),
                bool(body.get("replace")))}
        if path == "/admin/api/group":
            self.users.change_group(name, body.get("env"), body.get("llm"),
                                    body.get("own_key"),
                                    body.get("claude_code"),
                                    body.get("budget"),
                                    _default_name(body.get("llm_default")),
                                    body.get("welcome"))
            return {"ok": True}
        if path == "/admin/api/merge-orcid":
            into = str(body.get("into", ""))
            self.users.merge_orcid(name, into)
            if self.sessions:  # the ORCID user is no more
                self.sessions.end(name)
            return {"ok": True}
        if path == "/admin/api/separate-orcid":
            return {"ok": True, "orcid": self.users.separate_orcid(name)}
        if path in ("/admin/api/approve-request",
                    "/admin/api/decline-request"):
            if self.account_requests is None:
                raise ValueError("No requests: the server has no --orcid")
            asked = self.account_requests.current().get(name)
            if asked is None:
                raise ValueError(f"No request of {name}")
            if path.endswith("approve-request"):
                self.users.change(name, groups=body.get("groups") or [],
                                  create=True,
                                  orcid_name=asked.get("name", ""))
            self.account_requests.remove(name)
            return {"ok": True}
        if path == "/admin/api/remove-user":
            self.users.remove(name)
            if self.sessions:
                self.sessions.end(name, reason="the user was removed")
            return {"ok": True}
        if path == "/admin/api/end-session" and self.sessions:
            tab = body.get("tab")
            return {"ended": self.sessions.end(name, tab and str(tab))}
        if path == "/admin/api/erase-uploads" and hasattr(
            self.sessions, "erase_uploads"
        ):
            start, file = body.get("start"), body.get("name")
            erased = self.sessions.erase_uploads(
                None if start is None else str(start),
                None if file is None else str(file),
            )
            print(f"{self.user} erased {erased} uploaded files"
                  f"{f' of the session {start}' if start else ''}"
                  f"{f': {file}' if file else ''}", flush=True)
            return {"erased": erased}
        if path == "/admin/api/engines":
            if self.engines is None:
                raise ValueError("No engines here: the server runs no REPL "
                                 "of its own")
            self.engines.change(body.get("on"), body.get("default"))
            if getattr(self.backend, "prebuilds", False):
                # Those turned on now: the others are built already.
                self.backend.prebuild(self.engines.to_build())
            print(f"{self.user} set the engines of the page: "
                  f"{', '.join(self.engines.on())}, starting with "
                  f"{self.engines.default}", flush=True)
            return {"ok": True}
        if path == "/admin/api/endpoints":
            if self.endpoints is None:
                raise ValueError("No endpoints here: the server confines no "
                                 "session of its own (--users)")
            self.endpoints.change(body.get("addresses"),
                                  body.get("max_rows"), body.get("presets"))
            print(f"{self.user} set the SPARQL endpoints the sessions may "
                  f"ask: {', '.join(self.endpoints.allowed) or 'none'}, "
                  f"{self.endpoints.max_rows or 'the default'} rows a live "
                  "relation at most", flush=True)
            return {"ok": True}
        if path == "/admin/api/sparql":
            if self.engines is None:
                raise ValueError("No page here: the server runs no REPL of "
                                 "its own")
            self.engines.change_sparql(body.get("records"),
                                       body.get("max_records"))
            print(f"{self.user} set the records of a SPARQL endpoint's "
                  f"load: {self.engines.sparql}", flush=True)
            return {"ok": True}
        if path == "/admin/api/update":  # and restart, if master moved
            check = update()
            return {**check, "restarting": bool(check["new"])}
        raise ValueError("no such change")

    #: The key that signs the login cookies (--users), and whether they
    #: go over HTTPS only.
    login_secret = None
    secure = False
    #: When each user (or guest) logged out last, by name: a login cookie
    #: made before is out (make_server gives each server its own).
    logged_out = {}
    #: The codes of the MCP clients' sign-in that were given back for a
    #: token, when (a code is good once; make_server gives each server its
    #: own).
    spent_codes = {}
    #: Whether a visitor may come in as a guest (--guests).
    guests = False
    #: The engines the page may start, an EngineChoice.
    engines = None
    #: The SPARQL endpoints the confined sessions may ask, an
    #: AllowedEndpoints.
    endpoints = None

    #: The client of the server at ORCID (--orcid), and the requests of an
    #: account of those who sign in with it and are no user.
    orcid = None
    account_requests = None
    notify = None

    def _login(self, path: str):
        """``/login``: its page, and a user's name and password, which give
        a login cookie; ``/logout``, which takes it back; signing in with
        ORCID (``/login/orcid``) and asking for an account."""
        if path == "/login/guest":
            return self._guest()
        if path == "/login/options" and self.command == "GET":
            return self._reply_json({
                "guests": self.guests, "orcid": self.orcid is not None,
                "mcp": bool(self.mcp), "welcome": self.users.welcome(),
                "guest_assistant": bool(self.users.assistant(GUEST_PREFIX))})
        if path.startswith(("/login/orcid", "/login/request")):
            if self.orcid is None:
                return self._reply_json({"error": "no ORCID here"}, 404)
            if path == "/login/orcid":
                return self._orcid_start()
            if path == "/login/orcid/callback":
                return self._orcid_callback()
            return self._account_request()
        if path == "/logout":
            if self._authorised():
                now = time.time()
                for name, when in list(self.logged_out.items()):
                    if when < now - LOGIN_DAYS * 86400:  # expired anyway
                        del self.logged_out[name]
                self.logged_out[self.user] = now
                if self.sessions and self.user.startswith(GUEST_PREFIX):
                    # no one comes back to them
                    self.sessions.end(self.user, reason="logged out")
            return self._reply(303, b"", "text/plain", [
                ("Location", "/login"),
                ("Set-Cookie", self._cookie("", 0))])
        if self.command == "GET":
            return self._reply(200, LOGIN_PAGE.read_bytes(),
                               "text/html; charset=utf-8")
        if not self._same_site():
            return self._reply_json(
                {"error": "A request of this site's page only"}, 403)
        body = self._request_body()
        if body is None:
            return
        name = str(body.get("name", ""))
        password = str(body.get("password", "")).encode()
        if not self.users.check(name, password):
            return self._reply_json(
                {"error": "That name and password are not a user's"}, 403)
        return self._reply_json({"ok": True}, 200, [
            ("Set-Cookie", self._cookie(name, LOGIN_DAYS * 86400))])

    def _guest(self):
        """``/login/guest``: whether guests come in, and a guest's login,
        a name of its own, which brings its own key."""
        if self.command == "GET":
            return self._reply_json({"guests": self.guests})
        if not self.guests:
            return self._reply_json({"error": "no guests here"}, 404)
        if not self._same_site():
            return self._reply_json(
                {"error": "A request of this site's page only"}, 403)
        if self._request_body() is None:
            return
        name = GUEST_PREFIX + secrets.token_hex(6)
        return self._reply_json({"ok": True}, 200, [
            ("Set-Cookie", self._cookie(name, LOGIN_DAYS * 86400))])

    def _signed(self, cookie: str, value: dict, seconds: int) -> str:
        """The cookie *cookie* of *value*, signed, for *seconds* (0: none)."""
        text = ""
        if seconds:
            payload = base64.urlsafe_b64encode(json.dumps(
                {**value, "e": int(time.time()) + seconds}).encode()).decode()
            text = payload + "." + hmac.new(
                self.login_secret, payload.encode(), "sha256").hexdigest()
        return (f"{cookie}={text}; Path=/login; Max-Age={seconds}; "
                "HttpOnly; SameSite=Lax" + ("; Secure" if self.secure else ""))

    def _read_signed(self, cookie: str):
        """The value of the signed cookie *cookie* if it is good and not
        expired, else None."""
        for header in self.headers.get_all("Cookie") or ():
            for part in header.split(";"):
                key, _, text = part.strip().partition("=")
                if key != cookie:
                    continue
                payload, _, signature = text.partition(".")
                good = hmac.new(self.login_secret, payload.encode(),
                                "sha256").hexdigest()
                if not hmac.compare_digest(signature.encode(), good.encode()):
                    continue
                try:
                    value = json.loads(base64.urlsafe_b64decode(payload))
                except ValueError:
                    continue
                if isinstance(value, dict) and value.get("e", 0) > time.time():
                    return value
        return None

    def _scheme(self) -> str:
        """The scheme of the addresses of this server, as browsers see it."""
        return "https" if self.secure else "http"

    def _redirect_uri(self) -> str:
        """Where ORCID sends the visitor back: the client's, else this
        server's ``/login/orcid/callback`` at the address of the request."""
        if self.orcid.redirect_uri:
            return self.orcid.redirect_uri
        return (f"{self._scheme()}://{self.headers.get('Host')}"
                "/login/orcid/callback")

    def _orcid_start(self):
        """``/login/orcid?next=PAGE``: off to ORCID's page, with a state
        that only this browser has, to come back to PAGE."""
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        target = query.get("next", ["/"])[0]
        if not target.startswith("/") or target.startswith("//"):
            target = "/"  # a page of this site only
        started = {"s": secrets.token_urlsafe(24), "n": target}
        if query.get("link"):  # a user's own iD, for them to sign in with
            if not self._authorised() or self.user.startswith(GUEST_PREFIX):
                return self._reply_json({"error": "log in first: /login"},
                                        401)
            started.update(l=self.user, n="/account")
        return self._reply(303, b"", "text/plain", [
            ("Location", self.orcid.authorize_url(self._redirect_uri(),
                                                  started["s"])),
            ("Set-Cookie", self._signed(ORCID_COOKIE, started,
                                        ORCID_MINUTES * 60))])

    def _orcid_callback(self):
        """``/login/orcid/callback?code=&state=``: ORCID tells who signed
        in. A user logs in; an iD of no user may ask for an account."""
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        started = self._read_signed(ORCID_COOKIE)
        forget = ("Set-Cookie", self._signed(ORCID_COOKIE, {}, 0))
        if query.get("error"):  # the visitor said no at ORCID
            return self._reply(303, b"", "text/plain", [forget, (
                "Location", "/login?orcid=cancelled")])
        if started is None or not hmac.compare_digest(
                str(query.get("state", [""])[0]), str(started.get("s"))):
            return self._reply(303, b"", "text/plain", [forget, (
                "Location", "/login?orcid=expired")])
        try:
            orcid_id, name = self.orcid.exchange(
                str(query.get("code", [""])[0]), self._redirect_uri())
        except orcid.OrcidError:
            return self._reply(303, b"", "text/plain", [forget, (
                "Location", "/login?orcid=failed")])
        if started.get("l"):
            return self._orcid_linked(started["l"], orcid_id, name, forget)
        user = self.users.by_orcid(orcid_id)
        if user is not None:
            self.users.seen_orcid(user, name)
            return self._reply(303, b"", "text/plain", [forget, (
                "Set-Cookie", self._cookie(user, LOGIN_DAYS * 86400)), (
                "Location", started.get("n") or "/")])
        return self._reply(303, b"", "text/plain", [forget, (
            "Set-Cookie", self._signed(REQUEST_COOKIE, {
                "o": orcid_id, "m": name}, ORCID_MINUTES * 60)), (
            "Location", "/login?orcid=request")])

    def _orcid_linked(self, user: str, orcid_id: str, name: str, forget):
        """The iD *orcid_id* proved by *user*, still logged in in this
        browser, who asked to sign in with it too: linked to them, or
        the ORCID user of it merged into them. Back to their account,
        ``?orcid=`` telling how it went."""
        if not self._authorised() or self.user != user:
            outcome = "expired"
        else:
            try:
                outcome = self.users.link_orcid(user, orcid_id, name)
                if outcome == "merged" and self.sessions:
                    self.sessions.end(orcid_id)  # that user is no more
                self._refresh_sessions([user])
            except ValueError as error:
                outcome = "taken" if "signs in" in str(error) else "refused"
        return self._reply(303, b"", "text/plain", [forget, (
            "Location", f"/account?orcid={outcome}")])

    def _account_request(self):
        """``/login/request``: who signed in with ORCID and is no user, and
        whether they asked for an account (GET); their request, with a
        message for the admins (POST)."""
        who = self._read_signed(REQUEST_COOKIE)
        if who is None:
            return self._reply_json({"error": "Sign in with ORCID first"},
                                    403)
        orcid_id = str(who.get("o"))
        if self.command == "GET":
            return self._reply_json({
                "orcid": orcid_id, "name": who.get("m", ""),
                "requested": orcid_id in self.account_requests.current()})
        if not self._same_site():
            return self._reply_json(
                {"error": "A request of this site's page only"}, 403)
        body = self._request_body()
        if body is None:
            return
        try:
            entry = self.account_requests.add(
                orcid_id, who.get("m", ""), str(body.get("message", "")),
                str(body.get("email") or ""))
        except ValueError as error:
            return self._reply_json({"error": str(error)}, 400)
        if entry and self.notify:  # told, the request is made anyway
            threading.Thread(target=self._notify, daemon=True, args=(
                orcid_id, entry["name"], entry["message"],
                entry["email"])).start()
        return self._reply_json({"ok": True})

    def _notify(self, orcid_id, *request):
        """Mail the admins the request of *orcid_id*; whether it went is a
        line of the server's log and in the request the console lists."""
        try:
            self.notify(orcid_id, *request)
            outcome = "mailed"
        except Exception as error:
            outcome = f"not mailed ({type(error).__name__}: {error})"
        print(f"Request of an account of {orcid_id}: {outcome}",
              file=sys.stderr, flush=True)
        self.account_requests.note_mail(orcid_id, outcome)  # the console's

    def _request_body(self):
        """Return the JSON object of the request's body, or None once told
        why not (see :meth:`_body`)."""
        try:
            return self._body()
        except ValueError as error:
            self._reply_json({"error": str(error)},
                             413 if isinstance(error, TooLarge) else 400)
            return None

    def _cookie(self, name: str, seconds: int) -> str:
        """The login cookie of *name* for *seconds* (0: none)."""
        value = sign_login(self.login_secret, name, self.users, seconds) \
            if name else ""
        return (f"{LOGIN_COOKIE}={value}; Path=/; Max-Age={seconds}; "
                "HttpOnly; SameSite=Lax" + ("; Secure" if self.secure else ""))

    def _authorised(self) -> bool:
        if self.users is not None:
            # Each login cookie, read by hand: another cookie of the host
            # that the standard library cannot parse does not hide it.
            for header in self.headers.get_all("Cookie") or ():
                for cookie in header.split(";"):
                    key, _, value = cookie.strip().partition("=")
                    name = None if key != LOGIN_COOKIE else check_login(
                        self.login_secret, value, self.users, self.guests,
                        self.logged_out)
                    if name is not None:
                        self.user = name
                        return True
        scheme, _, encoded = (
            self.headers.get("Authorization") or ""
        ).partition(" ")
        if scheme.lower() != "basic":
            return False
        try:
            credentials = base64.b64decode(encoded.strip(), validate=True)
        except ValueError:
            return False
        name, _, given = credentials.partition(b":")
        if self.users is None:
            return hmac.compare_digest(given, self.password)
        try:
            self.user = name.decode()
        except UnicodeDecodeError:
            return False
        return self.users.check(self.user, given)

    def _bytes(self, most: int) -> bytes:
        """Return the bytes of the request's body, b"" if it has none;
        raise ValueError, telling why, if it has none it tells (TooLarge
        if over *most* bytes)."""
        length = self.headers.get("Content-Length")
        if length is None:
            if self.headers.get("Transfer-Encoding"):
                raise ValueError("a body needs a Content-Length")
            return b""
        size = int(length) if length.isascii() and length.isdigit() else -1
        if size < 0:
            raise ValueError(f"Content-Length {length!r} is not a length")
        if size > most:
            raise TooLarge(f"a body of {size} bytes is over {most} bytes")
        try:
            data = self.rfile.read(size)
        except TimeoutError:
            data = b""
        if len(data) < size:
            raise ValueError("the body is shorter than its Content-Length")
        return data

    def _body(self) -> dict:
        """Return the JSON object of the request's body, {} if it has none;
        raise ValueError, telling why, if it is not one (TooLarge if over
        MAX_BODY)."""
        data = self._bytes(self.MAX_BODY)
        try:
            body = json.loads(data or b"{}")  # a ValueError if not JSON
        except RecursionError:
            raise ValueError("the body nests too deep") from None
        if not isinstance(body, dict):
            raise ValueError("the body is not a JSON object")
        return body


class TooLarge(ValueError):
    """The body of a request is over ``Handler.MAX_BODY``."""


class LocalHandler(Handler):
    """
    Serves the page, and answers its worker (``local_worker.js``) with the
    REPL of the server's *backend*, a
    :class:`~neurolang_apps.utils.tui.local_backend.LocalBackend`:
    ``POST /api/ACTION`` with a JSON body, and ``GET /api/events``, the
    messages of the REPL while it works, as server-sent events.
    """

    backend = None
    #: The sessions each guest has at most at once, and all the guests.
    max_guest_sessions = 2
    max_all_guest_sessions = 100
    #: The questions after which a guest is asked to sign in (0: never),
    #: and those each has asked.
    guest_questions = 0
    guest_asked = None
    # How often an idle stream of events tells it is alive, in seconds.
    KEEPALIVE_SECONDS = 15

    def _send(self, status: int, body: bytes, mime: str, headers=()):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value, status: int = 200):
        self._send(status, json.dumps(value).encode(), "application/json")

    def _backend(self):
        """Return the backend of the request: with sessions (``--users``),
        that of the user and of the tab (``?session=ID``) asking."""
        if not hasattr(self.backend, "session"):
            return self.backend
        query = urllib.parse.urlsplit(self.path).query
        tab = urllib.parse.parse_qs(query).get("session", ["default"])[0][:64]
        if self.user.startswith(GUEST_PREFIX):
            guests = {(i["user"], i["tab"]) for i in self.backend.info()
                      if i["user"].startswith(GUEST_PREFIX)
                      and (i["running"] or i["busy"])}  # a stopped one
            # keeps no place, one that starts (it has no process yet) does
            if (self.user, tab) not in guests:
                if sum(user == self.user for user, _ in guests) \
                        >= self.max_guest_sessions:
                    raise RuntimeError(
                        f"A guest has at most {self.max_guest_sessions} "
                        "sessions, one for each tab: use one of them, or "
                        "log out to free them.")
                if len(guests) >= self.max_all_guest_sessions:
                    raise RuntimeError(
                        f"All {self.max_all_guest_sessions} places for "
                        "guests are taken: a place frees when a guest "
                        "logs out or leaves it unused for a while. Come "
                        "back later, or sign in with an account.")
        return self.backend.session(self.user, tab)

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        if self.mcp and path.startswith(MCP_FILES):
            return self._mcp_file(path[len(MCP_FILES):])
        if self.mcp and path == MCP_PATH:  # JSON answers, no event stream
            return self._send(405, b"", "text/plain", [("Allow", "POST")])
        if path != "/api/events":
            return super().do_GET()
        try:
            backend = self._backend()
        except RuntimeError as error:  # too many sessions
            return self._json({"error": str(error)}, 503)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        listener = backend.listen()
        try:
            while True:
                try:
                    text = listener.get(timeout=self.KEEPALIVE_SECONDS)
                    self.wfile.write(f"data: {text}\n\n".encode())
                except queue.Empty:
                    self.wfile.write(b": alive\n\n")
                self.wfile.flush()
        except OSError:  # gone, or reads nothing for Handler.timeout
            pass
        finally:
            backend.forget(listener)

    def do_POST(self):
        path = urllib.parse.urlsplit(self.path).path
        if path.startswith(("/admin/", "/account/")) or \
                path in LOGIN_PATHS or self._is_oauth(path):
            return super().do_POST()
        if self.mcp and path == MCP_PATH:
            return self._mcp_request()
        if not path.startswith("/api/"):
            return self._json({"error": "not found"}, 404)
        action = path[len("/api/"):]
        try:
            # A file the page uploads comes as it is, named in the address
            # (?name=), up to the size of one (--max-upload-mb).
            most = (getattr(self.backend, "uploads", None) or {}).get(
                "most_file", MOST_UPLOAD_BYTES)
            body = {"data": self._bytes(most), "name":
                    urllib.parse.parse_qs(urllib.parse.urlsplit(
                        self.path).query).get("name", [""])[0]} \
                if action == "upload" else self._body()
        except ValueError as error:
            return self._json({"error": str(error)},
                              413 if isinstance(error, TooLarge) else 400)
        try:
            self._answer(action, body)
        except Exception as error:  # told to the page, and in the log
            if type(error).__name__ == "SessionEnded":
                # The page brings the session back (sessions.py).
                return self._json({"error": str(error), "ended": True}, 409)
            traceback.print_exc()
            self._json({"error": f"{type(error).__name__}: {error}"}, 500)

    def _mcp_request(self):
        """
        Answer an MCP client's request with the MCP server of its user's
        own session (MCP_TAB), on the engine of ``?engine=`` (the default
        one by default), in plain text: started, or started again if it
        ended (idle) or has another engine.
        """
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        offered = self.engines.on() if self.engines else []
        engine = query.get("engine", [""])[0] or (
            self.engines.default if self.engines else "")
        if offered and engine not in offered:
            return self._json({"error": f"The engine {engine} is not "
                               f"offered: one of {', '.join(offered)}"}, 404)
        try:
            body = self._bytes(self.MAX_BODY)
        except ValueError as error:
            return self._json({"error": str(error)},
                              413 if isinstance(error, TooLarge) else 400)
        # Neither the token nor a cookie goes to the session.
        headers = {name: value for name, value in self.headers.items()
                   if name.lower() not in ("authorization", "cookie")}
        # The user's answers in a folder of their own, which their
        # list_answers reads.
        mine = hashlib.sha256(self.user.encode()).hexdigest()[:16]
        request = {
            "verb": "POST", "path": MCP_PATH, "headers": headers,
            "body": body, "results_dir": str(Path(self.mcp_results) / mine),
            "base_url": f"{self._scheme()}://{self.headers.get('Host')}"
                        f"{MCP_FILES}{mine}/",
        }
        session = self.backend.session(self.user, MCP_TAB)
        try:
            for attempt in (1, 2):  # once more if it ended meanwhile
                try:
                    if attempt == 2 or session.pid is None or \
                            session.engine != engine:
                        session.start(engine, text=True)
                    status, answer_headers, answer = session.mcp(**request)
                    break
                except Exception as error:
                    if type(error).__name__ != "SessionEnded" or attempt == 2:
                        raise
        except Exception as error:  # told to the client, and in the log
            traceback.print_exc()
            return self._json({"error": f"{type(error).__name__}: {error}"},
                              500)
        kept = [(name, value) for name, value in answer_headers
                if name.lower() not in ("content-length", "content-type")]
        mime = dict((n.lower(), v) for n, v in answer_headers).get(
            "content-type", "application/json")
        self._send(status, answer, mime, kept)

    def _mcp_file(self, relative: str):
        """Serve a file of an MCP answer, to the users logged in: a page (the
        viewer, the graph) sandboxed, away from this site's cookies, the
        others to download."""
        root = Path(self.mcp_results).resolve()
        target = (root / urllib.parse.unquote(relative)).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            return self._json({"error": "not found"}, 404)
        mime = MCP_FILE_TYPES.get(
            "".join(target.suffixes[-2:]) if target.name.endswith(".nii.gz")
            else target.suffix, "application/octet-stream")
        headers = [("X-Content-Type-Options", "nosniff")]
        if mime.startswith("text/html"):
            headers.append(
                ("Content-Security-Policy", "sandbox allow-scripts"))
        else:
            headers.append(("Content-Disposition",
                            f'attachment; filename="{target.name}"'))
        self._send(200, target.read_bytes(), mime, headers)

    def _answer(self, action: str, body: dict):
        try:
            backend = self._backend()
        except RuntimeError as error:  # too many sessions
            return self._json({"error": str(error)}, 503)
        if action == "stop":
            return self._json({"stopped": backend.stop()})
        if action == "start":
            if self.engines and body["engine"] not in self.engines.on():
                return self._json({"error": f"The engine {body['engine']} "
                                   "is not offered: reload the page"}, 403)
            return self._json(backend.start(body["engine"]))
        if action == "submit":
            if self.users and _asks(body["text"]):
                activity = getattr(self.sessions, "activity", None)
                over = _over_budget(self.users.budget(self.user), _used(
                    activity, self.user))
                assistant = self.users.assistant(self.user) or {}
                if not over and assistant.get("monthly_calls") \
                        and not backend.page_key():  # not counted: theirs
                    over = _over_budget(
                        {"calls": assistant["monthly_calls"]},
                        _used(activity, self.user, assistant["id"]),
                        assistant["id"])
                if over:
                    return self._json({
                        "html": f"<pre>{over}</pre>", "failed": True,
                        "viewers": [], "tables": []})
            reply = backend.submit(body["text"])
            if self.guest_questions and self.orcid and _asks(body["text"]) \
                    and not reply.get("failed") \
                    and self.user.startswith(GUEST_PREFIX):
                self.guest_asked[self.user] += 1
                if self.guest_asked[self.user] >= self.guest_questions:
                    reply["notice"] = SIGN_UP_NOTE
            return self._json(reply)
        if action == "llm":
            backend.set_llm(**body)
            return self._json({})
        if action == "rate":
            return self._json(backend.rate(**body))
        if action == "upload":
            try:
                return self._json(backend.upload(**body))
            except (ValueError, RuntimeError) as error:  # its name, size
                return self._json({"error": str(error).splitlines()[-1]},
                                  400)
        if action == "download":
            file = backend.download(**body)
            return self._send(200, file.data, file.mime, [
                ("X-File-Name", urllib.parse.quote(file.name)),
            ])
        return self._json({"error": f"no action {action}"}, 404)


class Server(http.server.ThreadingHTTPServer):
    """An HTTP server that does not look up the host's name, which
    ``HTTPServer`` does when it binds and may take half a minute."""

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address):
        """Log a client that fails its handshake (plain HTTP on the HTTPS
        port), goes or says nothing in one line, others with their
        traceback."""
        error = sys.exc_info()[1]
        if isinstance(error, (ssl.SSLError, ConnectionError, TimeoutError)):
            print(f"{client_address[0]}: {type(error).__name__}: {error}",
                  file=sys.stderr, flush=True)
        else:
            super().handle_error(request, client_address)


def tls_context(cert: Path, key=None, password_file=None,
                ask: bool = True, key_password=None) -> ssl.SSLContext:
    """
    Return the TLS context of a server with the certificate *cert*, a PEM
    file (its chain after it), and its private key, in *key* or else in
    *cert*. A key with a passphrase is opened with *key_password* (that
    of the secrets), or the first line of *password_file*, else the
    passphrase asked in a terminal, if *ask*.
    Stop, telling why, if they cannot serve.
    """
    asked = []  # whether the key asked its passphrase

    def passphrase():
        asked.append(True)
        if key_password:
            return key_password
        if password_file:
            return read_password(Path(password_file))
        if ask and sys.stdin.isatty():
            return getpass.getpass(f"The passphrase of the key of {cert}: ")
        sys.exit(f"The key of {cert} has a passphrase: give it in a file, "
                 "--key-password-file FILE")

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    try:
        context.load_cert_chain(cert, key, password=passphrase)
    except OSError as error:  # ssl.SSLError is one
        sys.exit("HTTPS cannot be served: "
                 + _tls_reason(cert, key, error, bool(asked)))
    return context


def _tls_reason(cert: Path, key, error: OSError, asked: bool) -> str:
    """Say why the certificate *cert* and its *key* cannot serve, the key
    having *asked* its passphrase or not (OpenSSL says "PEM lib" of most
    of these)."""
    text = str(error)
    if not isinstance(error, ssl.SSLError):
        return f"{error.strerror or text}: {error.filename or cert}"
    if "KEY_VALUES_MISMATCH" in text or "key values mismatch" in text:
        return f"the key {key or cert} is not that of the certificate {cert}"
    if asked or "BAD_DECRYPT" in text or "bad decrypt" in text:
        return f"the passphrase of the key {key or cert} is not that one"
    try:
        has_key = "PRIVATE KEY" in Path(cert).read_text(errors="replace")
    except OSError:
        has_key = False
    if key is None and not has_key:
        return (f"{cert} has no private key: give the certificate's key, "
                "--key KEY.pem")
    return (f"{cert}" + (f" or {key}" if key else "") + " is not a PEM "
            f"certificate and its key ({text})")


# The names of this machine, which a server answers to without a password.
LOCAL_NAMES = ("localhost", "127.0.0.1", "::1")


def make_server(site: Path, host: str, port: int, backend=None,
                tls=None, password=None, names=(), users=None,
                feedback_db=None, guests: bool = False,
                max_guest_sessions: int = 2, secure_cookie: bool = False,
                orcid_client=None, dashboard=None, engines=None,
                mcp_results=None, guest_questions: int = 0, notify=None,
                max_all_guest_sessions: int = 100, endpoints=None):
    """Return the HTTP server of *site* on *host*:*port*, answering the
    page with the REPL of *backend* if given, over HTTPS with the TLS
    context *tls* if given, to the requests giving the *password* (a str)
    only, if given, else to those sent to this machine's names, *host*
    or one of *names*. The login cookie goes over HTTPS only with *tls*,
    or *secure_cookie* (behind a proxy of HTTPS). With *orcid_client* (an
    :class:`~serve_repl.orcid.OrcidClient`), the users sign in with ORCID
    too, and an iD of no user may ask for an account, in a file next to the
    users file (:func:`~serve_repl.orcid.requests_path`). *engines*, an
    :class:`EngineChoice`, are those the page may start, which the admin
    console chooses. With *mcp_results*, a folder, MCP clients are
    answered (``/mcp``) with the sessions of *backend*, the files of their
    answers kept there. With *guest_questions*, the answer to a guest's
    question after that many ends asking them to sign in; *notify*, called
    with the iD, the name and the message of each request of an account,
    tells the admins. *endpoints*, an
    :class:`AllowedEndpoints`, are the SPARQL endpoints the confined
    sessions may ask, which the admin console chooses."""
    base = Handler if backend is None else LocalHandler
    names = {*LOCAL_NAMES, *names, host} - {"0.0.0.0", "::", ""}
    handler = type("Handler", (base,), {
        "backend": backend,
        "password": None if password is None else password.encode(),
        "names": frozenset(name.lower().strip("[]") for name in names),
        "users": users,
        "login_secret": os.urandom(32) if users is not None else None,
        "secure": tls is not None or secure_cookie, "logged_out": {},
        "spent_codes": {},
        "guests": guests, "max_guest_sessions": max_guest_sessions,
        "max_all_guest_sessions": max_all_guest_sessions,
        "guest_questions": guest_questions, "notify": None if notify is None
        else staticmethod(notify),
        "guest_asked": collections.Counter(),
        "sessions": backend if hasattr(backend, "info") else None,
        "feedback_db": feedback_db,
        "orcid": orcid_client if users is not None else None,
        "account_requests": orcid.AccountRequests(
            orcid.requests_path(users.path))
        if users is not None and orcid_client is not None else None,
        "dashboard": dashboard, "started": time.monotonic(),
        "engines": engines, "endpoints": endpoints,
        "mcp": mcp_results is not None and hasattr(backend, "session"),
        "mcp_results": mcp_results,
    })
    server = Server(
        (host, port),
        lambda *args, **kwargs: handler(*args, directory=str(site), **kwargs),
    )
    if tls is not None:
        # The handshake is done by the thread of the request, not by the
        # loop accepting them, which a client that says nothing would stop.
        server.socket = tls.wrap_socket(
            server.socket, server_side=True, do_handshake_on_connect=False
        )
    return server


def write_index(site: Path, page: Path) -> None:
    """Write the main page of *site*, a link to the REPL's *page* that the
    browser follows, unless the site has one (the documentation's)."""
    index = site / "index.html"
    if index.exists():
        return
    target = page.relative_to(site).as_posix()
    index.write_text(
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">\n'
        "<title>NeuroLang REPL</title>\n"
        f'<meta http-equiv="refresh" content="0; url={target}">\n'
        f'</head><body><a href="{target}">The NeuroLang REPL</a></body>'
        "</html>\n"
    )


def _since(days: str):
    """The start of the last *days* days (a number, of the page), as an
    aware datetime; None for all (empty)."""
    from datetime import datetime, timedelta, timezone

    if not days:
        return None
    try:
        days = float(days)
    except ValueError:
        raise ValueError("days is a number of days, or empty for all")
    if not 0 < days <= 3660:
        raise ValueError("days is between 0 and 3660")
    return datetime.now(timezone.utc) - timedelta(days=days)


def _zone(name: str):
    """The time zone *name* (IANA, the page's), UTC if none or unknown."""
    from datetime import timezone

    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(name) if name else timezone.utc
    except (ValueError, KeyError, OSError, ImportError):
        return timezone.utc
