"""The user's own account page."""



from . import orcid
from .config import (
    ACCOUNT_PAGE,
    CLAUDE_CODE,
    GUEST_GROUP,
    GUEST_PREFIX,
    LOGIN_DAYS,
    MCP_PATH,
    REQUEST_COOKIE,
    SHORTEST_PASSWORD,
)
from .users import (
    _month_start,
    _providers,
    _used,
)


class AccountMixin:
    """The page of the user's account, and the requests of those who signed in with ORCID and are no user: what :class:`~serve_repl.handler.Handler` answers at ``/account``."""

    def _account(self, path: str):
        """The page of the user's account, ``/account``: who they are, and
        a new password they give themselves (the current one first)."""
        self._guarded(self._account_answer, path)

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
                    "assistant": {"assistant": "none", "own_key": True},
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
                "url": f"{self._scheme()}://{self.headers.get('Host')}"
                       f"{MCP_PATH}",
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
        self.account_requests.add(orcid_id, who.get("m", ""),
                                  str(body.get("message", "")))
        return self._reply_json({"ok": True})
