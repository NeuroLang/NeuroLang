"""The admin console."""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import urllib.parse
from pathlib import Path


from .config import (
    ACTIVITY_PAGE,
    ACTIVITY_PATHS,
    ADMIN_PAGE,
    CHART_JS,
    CHECKOUT,
    CLAUDE_CODE,
    DASHBOARD_PREFIX,
    WORKSPACE,
)
from .users import (
    _default_name,
    _month_start,
    _providers,
    _used,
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


def _zone(name: str):
    """The time zone *name* (IANA, the page's), UTC if none or unknown."""
    from datetime import timezone

    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(name) if name else timezone.utc
    except (ValueError, KeyError, OSError, ImportError):
        return timezone.utc


class AdminMixin:
    """The admin console, its dashboards and its changes: what :class:`~serve_repl.handler.Handler` answers at ``/admin``."""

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
        if path == "/admin/api/activity/report":
            return self._reply_json(activity.report(
                since, user or None, engine or None, _zone(get("tz"))))
        if path == "/admin/api/activity/inputs":
            try:
                offset = max(0, int(get("offset", "0")))
                limit = min(100, max(1, int(get("limit", "50"))))
            except ValueError:
                raise ValueError("offset and limit are numbers")
            return self._reply_json(activity.inputs(
                since, user or None, engine or None,
                failed=get("failed") == "1", search=get("q")[:200],
                sort=get("sort", "latest"), limit=limit, offset=offset))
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
        elif path == "/admin/api/price":  # for all
            self._refresh_sessions(list(self.users.current()))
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
                                    _default_name(body.get("llm_default")))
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
                                 "of its own (--local)")
            self.engines.change(body.get("on"), body.get("default"))
            if getattr(self.backend, "prebuilds", False):
                # Those turned on now: the others are built already.
                self.backend.prebuild(self.engines.to_build())
            print(f"{self.user} set the engines of the page: "
                  f"{', '.join(self.engines.on())}, starting with "
                  f"{self.engines.default}", flush=True)
            return {"ok": True}
        if path == "/admin/api/update":  # and restart, if master moved
            check = update()
            return {**check, "restarting": bool(check["new"])}
        raise ValueError("no such change")
