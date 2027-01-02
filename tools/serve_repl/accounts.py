"""The users of the REPL server: passwords, the users file and its writers."""

import base64
import contextlib
import hashlib
import hmac
import json
import os
import secrets
import sys
import threading
import time
from pathlib import Path

from . import orcid
from .config import (
    ASSISTANT_ENV, OWN_KEY_ENV, PRICES_ENV, ASSISTANTS_ENV, CLAUDE_CODE,
    SHORTEST_PASSWORD, GUEST_PREFIX, GUEST_GROUP, WELCOME_MAX, write_json)
from .assistant import (
    _read_assistant, _assistants, _store_assistants, _label, _change_assistant,
    _change_budget, _change_env, key_status)


# The cost of the scrypt hash of a password (RFC 7914's interactive
# parameters).
SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1}


def hash_password(password: str) -> str:
    """Return the hash of *password* that a users file keeps."""
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, **SCRYPT)
    encode = base64.b64encode
    return (f"scrypt${SCRYPT['n']}${SCRYPT['r']}${SCRYPT['p']}$"
            f"{encode(salt).decode()}${encode(digest).decode()}")


def _verify(stored: str, password: bytes) -> bool:
    try:
        kind, n, r, p, salt, digest = stored.split("$")
        digest = base64.b64decode(digest)
        given = hashlib.scrypt(
            password, salt=base64.b64decode(salt), n=int(n), r=int(r),
            p=int(p), dklen=len(digest),
        )
    except ValueError:
        return False
    return kind == "scrypt" and hmac.compare_digest(given, digest)


# The credentials checked already, by a hash of their own: Basic sends them
# with each request, which a hash of scrypt each would slow down.
_checked = set()


# A hash an unknown user's password is checked against, to take as long as
# a known user's: the time does not tell who is a user.
_unknown = []


def check_password(users: dict, user: str, password: bytes) -> bool:
    """Return whether *password* is that of *user* among *users* (a user
    who signs in with ORCID only has none)."""
    entry = users.get(user)
    if entry is None or "password" not in entry:
        if not _unknown:
            _unknown.append(hash_password(os.urandom(16).hex()))
        _verify(_unknown[0], password)
        return False
    seen = hashlib.sha256(
        b"\0".join([user.encode(), password, entry["password"].encode()])
    ).digest()
    if seen in _checked:
        return True
    if not _verify(entry["password"], password):
        return False
    _checked.add(seen)
    return True


class Attempts:
    """The failed sign-ins of each key (a name, an address) in the last
    *seconds*: a key with *most* of them (0: never) is refused another."""

    def __init__(self, most: int, seconds: float):
        self.most, self.seconds = most, seconds
        self.made = {}
        self.lock = threading.Lock()

    @staticmethod
    def _digest(key: str) -> bytes:
        """What is kept of *key*: a name may be as long as a request."""
        return hashlib.sha256(key.encode("utf-8", "surrogatepass")).digest()

    def take(self, key: str) -> bool:
        """Count an attempt of *key*, before it is checked, so that those
        made at once count too; False if it may make none."""
        if not self.most:
            return True
        key = self._digest(key)
        now = time.monotonic()
        with self.lock:
            for other, times in list(self.made.items()):
                if not times or times[-1] <= now - self.seconds:
                    del self.made[other]
            times = [t for t in self.made.get(key, ())
                     if t > now - self.seconds]
            if len(times) >= self.most:
                return False
            self.made[key] = times + [now]
        return True

    def give_back(self, key: str) -> None:
        """Uncount the last attempt of *key*, which succeeded or was
        not made."""
        key = self._digest(key)
        with self.lock:
            if self.made.get(key):
                self.made[key].pop()


def _env(path, owner, env) -> dict:
    env = env or {}
    if not isinstance(env, dict):
        sys.exit(f"{path}: the env of {owner} is not NAME: VALUE lines")
    return {str(k): str(v) for k, v in env.items()}


def read_users_file(path: Path, new: bool = False) -> tuple:
    """
    Return the users and the groups of the YAML file *path*. The users, by
    name: the ``password`` hash of each (``neurolang-repl-serve
    --add-user`` or ``--hash-password``), their ``groups`` and, if they have
    some, the variables of their sessions, ``env`` (the key of their AI
    assistant); the groups, by name: their ``env``, which their users have
    unless theirs say otherwise::

        users:
          ann:
            password: scrypt$16384$8$1$...
            groups: [admin, lab]
            env:
              ALBERT_API_KEY: ...
          bob:
            password: scrypt$16384$8$1$...
            groups: [lab]
        groups:
          lab:
            env:
              ALBERT_API_KEY: ...

    A file of the users alone, without ``users:``, is read as well; an
    empty one, or one without users, is that of no users if *new* (its first
    is added).
    """
    import yaml

    try:
        data = yaml.safe_load(path.read_text()) or {}
    except (OSError, yaml.YAMLError) as error:
        sys.exit(f"The users file {path} cannot be read: {error}")
    if not isinstance(data, dict):
        sys.exit(f"The users file {path} has no users")
    sections = isinstance(data.get("users"), dict) \
        and set(data) <= {"users", "groups"} \
        and all(isinstance(e, dict) for e in data["users"].values())
    users = data["users"] if sections else data
    groups = (data.get("groups") or {}) if sections else {}
    if not (users or new):
        sys.exit(f"The users file {path} has no users")
    if not isinstance(groups, dict):
        sys.exit(f"{path}: groups is not a mapping of the groups")
    for name, entry in users.items():
        # A user named by an ORCID iD signs in with ORCID: a password is
        # theirs if they like.
        signs_in = orcid.is_orcid(str(name)) and isinstance(entry, dict) \
            and "password" not in entry
        if not isinstance(entry, dict) or not signs_in and \
                not str(entry.get("password", "")).startswith("scrypt$"):
            sys.exit(f"{path}: the user {name} has no password hash "
                     "(neurolang-repl-serve --add-user makes one), nor "
                     "is an ORCID iD")
        if not isinstance(entry.get("orcid_name", ""), str):
            sys.exit(f"{path}: the orcid_name of {name} is a text")
        if "orcid" in entry and not orcid.is_orcid(str(entry["orcid"])):
            sys.exit(f"{path}: the orcid of {name} is not an ORCID iD")
        entry["env"] = _env(path, name, entry.get("env"))
        _read_assistant(path, f"the user {name}", entry)
        member = entry.get("groups") or []
        if isinstance(member, str):
            member = [member]
        if not isinstance(member, list) or \
                not all(isinstance(group, str) for group in member):
            sys.exit(f"{path}: the groups of the user {name} are a list of "
                     "names")
        entry["groups"] = sorted({str(group) for group in member})
    # An iD signs in one user: the one it names, or the one it is merged
    # into (orcid).
    seen = {}
    for name, entry in users.items():
        for orcid_id in {str(name), str(entry.get("orcid", ""))}:
            if orcid.is_orcid(orcid_id):
                if orcid_id in seen:
                    sys.exit(f"{path}: the ORCID iD {orcid_id} signs in "
                             f"both {seen[orcid_id]} and {name}")
                seen[orcid_id] = str(name)
    kept = {}
    for name, entry in groups.items():
        if not isinstance(entry or {}, dict):
            sys.exit(f"{path}: the group {name} is not a mapping (env, llm, "
                     "own_key)")
        entry = dict(entry or {})
        group = {"env": _env(path, f"the group {name}", entry.get("env"))}
        _read_assistant(path, f"the group {name}", entry)
        if not isinstance(entry.get("welcome", ""), str) or \
                len(entry.get("welcome", "")) > WELCOME_MAX:
            sys.exit(f"{path}: the welcome message of the group {name} is "
                     f"a text of at most {WELCOME_MAX} characters")
        group.update({k: entry[k] for k in ("llm", "llms", "own_key",
                                            "claude_code", "budget", "llm_default",
                                            "welcome")
                      if k in entry})
        kept[str(name)] = group
    return {str(name): entry for name, entry in users.items()}, kept


def read_users(path: Path) -> dict:
    """Return the users of the users file *path* (see
    :func:`read_users_file`)."""
    return read_users_file(path)[0]


class Users:
    """
    The users of the users file *path* as it is now: read again when it
    changes (an edit by hand), and written by the admin console, at once
    (a new file in its place), readable by its owner only. Those of the
    group ``admin`` have the console. A change reads the file again and
    writes it holding a lock of the file (``users.yaml.lock``), so that the
    changes of the server and of the command line all stay.
    """

    ADMIN = "admin"

    def __init__(self, path: Path, new: bool = False):
        """*new*: the file may not be there yet, or be empty (its first
        user is added from the command line)."""
        self.path = Path(path)
        self.new = new
        self._lock = threading.RLock()
        self._users, self._groups = {}, {}
        self._seen = None
        self._read()

    def _stamp(self, stat=None):
        """What changes when the file does, even within a tick of its
        file system's clock."""
        try:
            stat = stat or self.path.stat()
        except OSError:
            return None
        return stat.st_ino, stat.st_mtime_ns, stat.st_size

    def _read(self) -> None:
        """Read the file as it is now (stop, telling why, if it cannot)."""
        stamp = self._stamp()  # before: a write meanwhile is read later
        if stamp is None and self.new:
            self._users, self._groups = {}, {}
        else:
            self._users, self._groups = read_users_file(self.path, self.new)
        self._seen = stamp

    @contextlib.contextmanager
    def _changing(self):
        """Hold the lock of the file, with the users read again."""
        import fcntl

        with self._lock, open(f"{self.path}.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                self._read()
            except SystemExit as error:  # an edit by hand to fix first
                raise ValueError(str(error)) from None
            yield

    def current(self) -> dict:
        """Return the users, read again if the file changed."""
        with self._lock:
            stamp = self._stamp()
            if stamp is not None and stamp != self._seen:
                self._seen = stamp
                try:
                    self._users, self._groups = read_users_file(
                        self.path, self.new)
                except SystemExit as error:  # kept as they were
                    print(f"The users file is not read again: {error}",
                          file=sys.stderr, flush=True)
            return self._users

    def check(self, name: str, password: bytes) -> bool:
        return check_password(self.current(), name, password)

    def _entry(self, name: str) -> dict:
        """Return the entry of *name*: a user's, or a guest's, who has no
        account, is of the group ``guest`` and has nothing else."""
        users = self.current()
        if name.startswith(GUEST_PREFIX):
            return {"groups": [GUEST_GROUP], "env": {}}
        return users.get(name, {})

    def groups(self, name: str) -> list:
        return list(self._entry(name).get("groups", []))

    def is_admin(self, name: str) -> bool:
        return self.ADMIN in self.groups(name)

    def group_envs(self) -> dict:
        """Return the variables of the groups, by group."""
        self.current()
        return {name: dict(g["env"]) for name, g in self._groups.items()}

    def env(self, name: str) -> dict:
        """Return the variables of the sessions of *name*: those of their
        groups (of the first, by name, that has one), and their own over
        them."""
        entry = self._entry(name)
        env = {}
        groups = self.group_envs()
        for group in entry.get("groups", []):
            for variable, value in groups.get(group, {}).items():
                env.setdefault(variable, value)
        return {**env, **entry.get("env", {})}

    def assistants(self, name: str) -> list:
        """Return the assistants *name* may use (provider, model, key, price),
        theirs then those of their groups, by name, each with whose it is,
        ``source`` (``own`` or ``group:NAME``), and its ``id``
        (``SOURCE/NAME``)."""
        entry = self._entry(name)
        owners = [("own", entry)] + [
            (f"group:{group}", self._groups.get(group, {}))
            for group in entry.get("groups", [])]
        allowed = self.claude_code(name)
        return [{**llm, "source": source, "id": f"{source}/{llm_name}"}
                for source, owner in owners
                for llm_name, llm in _assistants(owner).items()
                if allowed or llm["provider"] != CLAUDE_CODE]

    def assistant(self, name: str):
        """Return the assistant *name* has: the one they chose
        (``llm_choice``, an id of :meth:`assistants`) if they still may,
        else their first; or None."""
        assistants = self.assistants(name)
        entry = self._entry(name)
        owners = [("own", entry)] + [
            (f"group:{group}", self._groups.get(group, {}))
            for group in entry.get("groups", [])]
        # Their choice, else the default of their groups, else the first.
        wanted = [entry.get("llm_choice")] + [
            f"{source}/{owner['llm_default']}" for source, owner in owners[1:]
            if owner.get("llm_default")]
        return next((a for want in wanted for a in assistants
                     if a["id"] == want),
                    assistants[0] if assistants else None)

    def choose(self, name: str, choice: str) -> None:
        """Have *name* use their assistant *choice*, an id of
        :meth:`assistants`."""
        if choice not in [a["id"] for a in self.assistants(name)]:
            raise ValueError(f"No assistant {choice!r} of yours")
        self.change(name, llm_choice=choice)

    def own_key(self, name: str) -> bool:
        """Whether *name* may give their own key: as they say, else not if
        one of their groups says not, else they may."""
        entry = self._entry(name)
        if "own_key" in entry:
            return entry["own_key"]
        return all(self._groups.get(g, {}).get("own_key", True)
                   for g in entry.get("groups", []))

    def prices(self) -> dict:
        """The prices an admin set, by provider (``"*"``: any) and model:
        ``input`` and ``output``, dollars a million tokens, over those of
        the assistant's defaults (file ``prices.json``, next to the users
        file)."""
        try:
            return json.loads(self.path.with_name("prices.json").read_text())
        except (OSError, ValueError):
            return {}

    def set_price(self, provider: str, model: str, price=None) -> None:
        """Set the *price* of *model* at *provider* (``"*"``: any;
        ``input`` and ``output``), or remove what an admin set of it
        (None)."""
        model = (model or "").strip()
        provider = (provider or "*").strip()
        if not model:
            raise ValueError("A price is of a model")
        prices = self.prices()
        named = prices.setdefault(provider, {})
        if price is None:
            named.pop(model, None)
        else:
            try:
                named[model] = {k: float(price[k])
                                for k in ("input", "output")}
            except (TypeError, KeyError, ValueError):
                raise ValueError("A price is its input and output, in "
                                 "dollars a million tokens") from None
            if any(v < 0 for v in named[model].values()):
                raise ValueError("A price is not negative")
        prices = {name: named for name, named in prices.items() if named}
        with self._changing():
            write_json(self.path.with_name("prices.json"), prices)

    def budget(self, name: str) -> dict:
        """The most *name* may spend a month (``dollars``, ``tokens``,
        ``calls``): as they say, else as the first of their groups, by name,
        that says; none (``{}``) if no one does."""
        entry = self._entry(name)
        if entry.get("budget"):
            return entry["budget"]
        return next((self._groups[g]["budget"]
                     for g in sorted(entry.get("groups", []))
                     if self._groups.get(g, {}).get("budget")), {})

    def claude_code(self, name: str) -> bool:
        """Whether the sessions of *name* may use the Claude Code provider,
        which runs on the sign-in of the user running the server: as they
        say, else if one of their groups says so; never unless an admin said
        so."""
        if name.startswith(GUEST_PREFIX):  # the sign-in of whoever runs it
            return False
        entry = self._entry(name)
        if "claude_code" in entry:
            return entry["claude_code"]
        return any(self._groups.get(g, {}).get("claude_code", False)
                   for g in entry.get("groups", []))

    def identity(self, name: str) -> tuple:
        """Return the variables of the sessions of *name* and their groups,
        as :class:`~neurolang_apps.utils.tui.sessions.Sessions` asks: their
        assistant and whether they may give their own key go there too."""
        entry = self._entry(name)
        env = self.env(name)
        assistant = self.assistant(name)
        if assistant:
            env[ASSISTANT_ENV] = json.dumps(
                {k: v for k, v in assistant.items() if k != "source"})
            env[ASSISTANTS_ENV] = json.dumps({
                "chosen": assistant["id"],
                "assistants": [{"id": a["id"], "label": _label(a)}
                               for a in self.assistants(name)]})
        if not self.own_key(name):
            env[OWN_KEY_ENV] = "0"
        if self.prices():
            env[PRICES_ENV] = json.dumps(self.prices())
        return env, ",".join(entry.get("groups", []))

    def status(self, name: str) -> dict:
        """Return, for the console and the account page, whose assistant
        *name* has (see :func:`key_status`) and whether they may give
        their own key; never a key."""
        entry = self._entry(name)
        allowed = {"own_key": self.own_key(name),
                   "claude_code": self.claude_code(name),
                   "budget": self.budget(name),
                   "own_budget": entry.get("budget", {}),
                   "variables": sorted(entry["env"])}
        assistant = self.assistant(name)
        if not assistant:
            return {**key_status(entry, self.group_envs()), **allowed}
        source = assistant["source"]
        return {**allowed,
                "assistant": "own" if source == "own" else "group",
                **({} if source == "own" else {"group": source[6:]}),
                "provider": _label(assistant), "chosen": assistant["id"],
                "assistants": [{"id": a["id"], "label": _label(a)}
                               for a in self.assistants(name)],
                "variable": ""}

    def welcome(self) -> str:
        """The message the login page shows (the group ``guest``'s)."""
        self.current()
        return self._groups.get(GUEST_GROUP, {}).get("welcome", "")

    def group_status(self, group: str) -> dict:
        """Return a group's assistant and settings, for the console."""
        entry = self._groups.get(group, {})
        return {"variables": sorted(entry.get("env", {})),
                "llm": ", ".join(
                    ("" if name == "default" and not entry.get("llm_default")
                     else f"{name}" + (" (default)" if name
                                       == entry.get("llm_default") else "")
                     + ": ") + _label(llm)
                    for name, llm in _assistants(entry).items()),
                "own_key": entry.get("own_key", True),
                "claude_code": entry.get("claude_code", False),
                "budget": entry.get("budget", {}),
                "default": entry.get("llm_default", ""),
                "welcome": entry.get("welcome", "")}

    def change_group(self, group: str, env=None, llm=None,
                     own_key=None, claude_code=None, budget=None,
                     llm_default=None, welcome=None) -> None:
        """Change the variables *env* of *group* (a None value removes
        one), its assistant *llm* and whether its users may give their own
        key, *own_key* (see :meth:`change`), whether they may use the
        Claude Code provider, *claude_code*, the most its users may spend
        a month, *budget*, its default assistant, *llm_default* (see
        :func:`_change_assistant`), and the message of the login page,
        *welcome* (the group ``guest``'s; empty removes it); a group left
        with nothing is forgotten."""
        with self._changing():
            if not group or not group.strip():
                raise ValueError("A group's name is not empty")
            groups = {n: {**g, "env": dict(g["env"])}
                      for n, g in self._groups.items()}
            entry = groups.setdefault(group, {"env": {}})
            _change_env(entry["env"], env)
            _change_assistant(entry, llm, own_key, claude_code, llm_default)
            _change_budget(entry, budget)
            if welcome is not None:
                text = str(welcome).strip()
                if len(text) > WELCOME_MAX:
                    raise ValueError(f"The welcome message has at most "
                                     f"{WELCOME_MAX} characters")
                if text:
                    entry["welcome"] = text
                else:
                    entry.pop("welcome", None)
            if not entry["env"] and set(entry) == {"env"}:
                del groups[group]
            self._write(self._users, groups)

    def copy_assistants(self, source: str, targets, name: str = "",
                        replace: bool = False) -> list:
        """Copy the assistant *name* (all, if none) of *source* to each of
        *targets*, with its model, key, effort, price, limits and
        timeout; each one is a
        user's name or ``group:NAME`` (a new group is made, as
        :meth:`change_group` does). One that a target has already by that
        name is kept, unless *replace*. Return the targets that changed."""
        targets = [targets] if isinstance(targets, str) else list(targets)
        if not targets:
            raise ValueError("Copy to whom? Give a user or a group")
        with self._changing():
            users = {n: dict(e, env=dict(e["env"]))
                     for n, e in self._users.items()}
            groups = {n: {**g, "env": dict(g["env"])}
                      for n, g in self._groups.items()}

            def owner(who: str) -> dict:
                kind, _, label = who.rpartition(":") if ":" in who \
                    else ("", "", who)
                if kind == "group":  # as change_group, a new one is made
                    return groups.setdefault(label, {"env": {}})
                if kind or label not in users:
                    raise ValueError(f"No user {who!r} (a group is "
                                     "group:NAME)")
                return users[label]

            given = _assistants(owner(source))
            if name:
                if name not in given:
                    raise ValueError(f"{source} has no assistant {name!r}")
                given = {name: given[name]}
            if not given:
                raise ValueError(f"{source} has no assistant to copy")
            changed = []
            for target in dict.fromkeys(targets):
                if target == source:
                    continue
                entry = owner(target)
                have = _assistants(entry)
                put = {n: dict(a) for n, a in given.items()
                       if replace or n not in have}
                if put:
                    _store_assistants(entry, {**have, **put})
                    changed.append(target)
            if changed:
                self._write(users, groups)
            return changed

    def change(self, name: str, password=None, groups=None, env=None,
               create: bool = False, llm=None, own_key=None,
               orcid_name=None, claude_code=None, llm_choice=None,
               budget=None) -> None:
        """Add the user *name* (*create*) or change theirs: the *password*,
        the *groups*, the variables *env* (a None value removes one), their
        assistant *llm* (see :func:`_change_assistant`), whether they may
        give their own key, *own_key* (``"inherit"``: as their groups say),
        whether they may use the Claude Code provider, *claude_code* (the
        same), the assistant they chose, *llm_choice* (see
        :meth:`choose`), the most they may spend a month, *budget* (see
        :func:`_change_budget`), and the name ORCID gives a user named by
        their iD, *orcid_name*.
        A new user has a password, or an ORCID iD as their name.
        """
        if password and len(password) < SHORTEST_PASSWORD:
            raise ValueError(f"A password has at least {SHORTEST_PASSWORD} "
                             "characters")
        hashed = password and hash_password(password)  # slow: not locked
        with self._changing():
            users = {n: dict(e, env=dict(e["env"]))
                     for n, e in self._users.items()}
            if create == (name in users):
                raise ValueError(f"The user {name} "
                                 + ("exists" if create else "does not exist"))
            if not name or not name.strip() or ":" in name:
                raise ValueError("A user's name is not empty and has no ':'")
            entry = users.setdefault(name, {"env": {}, "groups": []})
            if create and not password and not orcid.is_orcid(name):
                raise ValueError("A new user needs a password, or an ORCID "
                                 "iD as their name (they sign in with "
                                 "ORCID)")
            if orcid_name is not None:
                entry["orcid_name"] = str(orcid_name)
            if llm_choice is not None:
                entry["llm_choice"] = str(llm_choice)
            if hashed:
                entry["password"] = hashed
            if groups is not None:
                entry["groups"] = sorted({str(g).strip() for g in groups
                                          if str(g).strip()})
            _change_env(entry["env"], env)
            _change_assistant(entry, llm, own_key, claude_code,
                              users_assistant=True)
            _change_budget(entry, budget)
            self._keep_an_admin(users)
            self._write(users)

    def mcp_user(self, token: str):
        """Return the user whose MCP token is *token*, or None: its hash is
        kept (mcp_token), compared in constant time."""
        digest = _mcp_digest(token)
        found = None
        for name, entry in self.current().items():
            if hmac.compare_digest(str(entry.get("mcp_token", "")), digest):
                found = name
        return found

    def has_mcp_token(self, name: str) -> bool:
        return bool(self.current().get(name, {}).get("mcp_token"))

    def new_mcp_token(self, name: str) -> str:
        """Give *name* a new MCP token, in place of theirs if any, and
        return it: only its hash is kept."""
        token = "nlmcp_" + secrets.token_urlsafe(32)
        self._set_mcp_token(name, _mcp_digest(token))
        return token

    def revoke_mcp_token(self, name: str) -> None:
        self._set_mcp_token(name, None)

    def _set_mcp_token(self, name: str, digest) -> None:
        with self._changing():
            users = {n: dict(e, env=dict(e["env"]))
                     for n, e in self._users.items()}
            if name not in users:
                raise ValueError(f"The user {name} does not exist")
            if digest:
                users[name]["mcp_token"] = digest
            else:
                users[name].pop("mcp_token", None)
            self._write(users)

    def by_orcid(self, orcid_id: str):
        """Return the user who signs in with the ORCID iD *orcid_id*: the
        one it names, or the one it was merged into (``orcid``); None."""
        users = self.current()
        if orcid_id in users:
            return orcid_id
        return next((name for name, entry in users.items()
                     if entry.get("orcid") == orcid_id), None)

    def seen_orcid(self, user: str, name: str) -> None:
        """Keep the name ORCID gives the *user* who signed in with it, if
        it changed."""
        entry = self.current().get(user, {})
        if name and entry.get("orcid_name") != name:
            self.change(user, orcid_name=name)

    def merge_orcid(self, orcid_id: str, into: str) -> None:
        """
        Merge the user named by the ORCID iD *orcid_id* into the user
        *into*, who then signs in with it too (their ``orcid``): their
        groups together; *into*'s own assistant, variables and own key
        kept, the ORCID user's taken where *into* has none. The ORCID user
        is no more.
        """
        with self._changing():
            users = {n: dict(e, env=dict(e["env"]))
                     for n, e in self._users.items()}
            source, target = users.get(orcid_id), users.get(into)
            if source is None or not orcid.is_orcid(orcid_id):
                raise ValueError(f"No user named by the ORCID iD {orcid_id}")
            if target is None or orcid.is_orcid(into):
                raise ValueError(f"{into} is not a user with a name of their "
                                 "own")
            if target.get("orcid"):
                raise ValueError(f"{into} signs in with the ORCID iD "
                                 f"{target['orcid']} already: separate it "
                                 "first")
            target["orcid"] = orcid_id
            if source.get("orcid_name"):
                target["orcid_name"] = source["orcid_name"]
            target["groups"] = sorted(set(target["groups"])
                                      | set(source["groups"]))
            for key in ("llm", "own_key", "claude_code", "llm_choice",
                        "budget"):
                if key in source and key not in target:
                    target[key] = source[key]
            if source.get("llms"):
                target["llms"] = {**source["llms"], **target.get("llms", {})}
            for variable, value in source["env"].items():
                target["env"].setdefault(variable, value)
            del users[orcid_id]
            self._write(users)

    def link_orcid(self, user: str, orcid_id: str, orcid_name: str = "") \
            -> str:
        """
        Let *user*, of a name of their own, sign in with the ORCID iD
        *orcid_id* too, which they proved theirs by signing in with it:
        ``"linked"``; if the iD names an ORCID user, merge them into
        *user* (:meth:`merge_orcid`): ``"merged"``. ValueError if the iD
        signs in another user, or *user* has one already.
        """
        owner = self.by_orcid(orcid_id)
        if owner == orcid_id:
            self.merge_orcid(orcid_id, user)
            return "merged"
        if owner is not None:
            raise ValueError(f"The ORCID iD {orcid_id} signs in "
                             f"{'you' if owner == user else owner} already")
        with self._changing():
            users = {n: dict(e, env=dict(e["env"]))
                     for n, e in self._users.items()}
            entry = users.get(user)
            if entry is None or orcid.is_orcid(user):
                raise ValueError(f"{user} is not a user with a name of "
                                 "their own")
            if entry.get("orcid"):
                raise ValueError(f"You sign in with the ORCID iD "
                                 f"{entry['orcid']} already")
            entry["orcid"] = orcid_id
            if orcid_name:
                entry["orcid_name"] = orcid_name
            self._write(users)
        return "linked"

    def unlink_orcid(self, user: str) -> str:
        """Let *user* sign in with their password only, no more with their
        ORCID iD; return it. ValueError if they have none, or no
        password."""
        with self._changing():
            users = {n: dict(e, env=dict(e["env"]))
                     for n, e in self._users.items()}
            entry = users.get(user) or {}
            if not entry.get("orcid"):
                raise ValueError("You have no ORCID iD to unlink")
            if "password" not in entry:
                raise ValueError("Without a password you would not log in")
            orcid_id = entry.pop("orcid")
            entry.pop("orcid_name", None)
            self._write(users)
            return orcid_id

    def separate_orcid(self, name: str) -> str:
        """
        Separate the ORCID iD of the user *name* from them: a user of its
        own again, named by it, in the groups of *name* but ``admin``
        (which an admin gives again, if it is theirs); return the iD.
        """
        with self._changing():
            users = {n: dict(e, env=dict(e["env"]))
                     for n, e in self._users.items()}
            entry = users.get(name)
            if entry is None or not entry.get("orcid"):
                raise ValueError(f"{name} has no ORCID iD to separate")
            orcid_id = entry.pop("orcid")
            separated = {"env": {}, "groups": [
                g for g in entry["groups"] if g != self.ADMIN]}
            if entry.get("orcid_name"):
                separated["orcid_name"] = entry.pop("orcid_name")
            users[orcid_id] = separated
            self._write(users)
            return orcid_id

    def remove(self, name: str) -> None:
        with self._changing():
            users = dict(self._users)
            if users.pop(name, None) is None:
                raise ValueError(f"The user {name} does not exist")
            if not users:
                raise ValueError("The users file keeps a user")
            self._keep_an_admin(users)
            self._write(users)

    def _keep_an_admin(self, users: dict) -> None:
        if any(self.ADMIN in e["groups"] for e in self._users.values()) \
                and not any(self.ADMIN in e["groups"] for e in users.values()):
            raise ValueError("The users keep an admin")

    def _write(self, users: dict, groups=None) -> None:
        import tempfile

        import yaml

        groups = self._groups if groups is None else groups
        kept = {"users": {name: {key: value for key, value in entry.items()
                                 if value or key in ("password", "own_key",
                                                    "claude_code")}
                          for name, entry in users.items()}}
        if groups:
            kept["groups"] = groups
        handle, temporary = tempfile.mkstemp(dir=self.path.parent,
                                             prefix=".users-")
        try:
            with os.fdopen(handle, "w") as file:  # mkstemp's mode: 600
                yaml.safe_dump(kept, file, sort_keys=True,
                               allow_unicode=True)
            try:  # a file the server reads, or nothing
                written = read_users_file(Path(temporary))
            except SystemExit as error:
                raise ValueError(str(error)) from None
            stamp = self._stamp(os.stat(temporary))  # a rename keeps it
            os.replace(temporary, self.path)
        except BaseException:
            os.unlink(temporary)
            raise
        self._users, self._groups = written
        self._seen = stamp


def _mcp_digest(token: str) -> str:
    """The hash of an MCP token kept in the users file."""
    return hashlib.sha256(str(token).encode()).hexdigest()
