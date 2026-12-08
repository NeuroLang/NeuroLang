"""The users of the server: their file, their passwords, assistants and budgets."""

import base64
import contextlib
import getpass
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
    ASSISTANTS_ENV,
    ASSISTANT_ENV,
    BRING_KEY_ENV,
    CLAUDE_CODE,
    GUEST_GROUP,
    GUEST_PREFIX,
    MULTI_USER_ENV,
    OWN_KEY_ENV,
    PRICES_ENV,
    SHORTEST_PASSWORD,
)
from .site import (
    write_json,
)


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
        group.update({k: entry[k] for k in ("llm", "llms", "own_key",
                                            "claude_code", "budget", "llm_default")
                      if k in entry})
        kept[str(name)] = group
    return {str(name): entry for name, entry in users.items()}, kept


def _read_assistant(path, owner: str, entry: dict) -> None:
    """Check the assistants of *entry*: ``llm``, its ``provider``,
    ``model``, ``base_url``, ``key`` and ``price`` (its ``input`` and
    ``output``, in dollars a million tokens) and ``effort``, and ``llms``,
    more of them by
    name (``llm`` is the one named ``default``), ``llm_default``, the name
    of the one its users have unless they choose; ``own_key``, whether its
    users may give their own key, and ``claude_code``, whether the sessions
    may use the Claude Code provider, which runs on the sign-in of the
    server's user."""
    def checked(llm, what):
        if not isinstance(llm, dict) or not llm.get("provider"):
            sys.exit(f"{path}: the {what} of {owner} has no provider")
        kept = {k: str(llm[k]) for k in
                ("provider", "model", "base_url", "key", "effort")
                if llm.get(k)}
        if kept.get("effort"):
            try:
                _check_assistant_effort(kept["provider"], kept["effort"])
            except ValueError as error:
                sys.exit(f"{path}: the {what} of {owner}: {error}")
        try:
            if llm.get("price") is not None:
                kept["price"] = {k: float(llm["price"][k])
                                 for k in ("input", "output")}
        except (TypeError, KeyError, ValueError):
            sys.exit(f"{path}: the price of the {what} of {owner} is its "
                     "input and output, in dollars a million tokens")
        return kept

    if entry.get("llm") is not None:
        entry["llm"] = checked(entry["llm"], "llm")
    if entry.get("llms") is not None:
        if not isinstance(entry["llms"], dict):
            sys.exit(f"{path}: the llms of {owner} are a mapping by name")
        entry["llms"] = {str(name): checked(llm, f"llm {name}")
                         for name, llm in entry["llms"].items()}
    for policy in ("own_key", "claude_code"):
        if policy in entry and not isinstance(entry[policy], bool):
            sys.exit(f"{path}: {policy} of {owner} is true or false")
    if "llm_default" in entry and owner.startswith("the user"):
        sys.exit(f"{path}: {owner} has no llm_default: a user's is the "
                 "assistant they chose (llm_choice)")
    if "llm_default" in entry and str(entry["llm_default"]) not in \
            _assistants(entry):
        sys.exit(f"{path}: the llm_default of {owner} is not one of its "
                 "assistants")
    if "llm_default" in entry:
        entry["llm_default"] = str(entry["llm_default"])
    if entry.get("budget") is not None:
        try:
            entry["budget"] = _budget_of(entry["budget"])
        except ValueError as error:
            sys.exit(f"{path}: the budget of {owner}: {error}")


def _budget_of(budget) -> dict:
    """Return the monthly *budget* a user or group may spend, its
    ``dollars`` and its ``tokens`` (sent and received), each if given."""
    if not isinstance(budget, dict) or set(budget) - {"dollars", "tokens"}:
        raise ValueError("is its dollars and its tokens a month")
    try:
        kept = {k: (float if k == "dollars" else int)(budget[k])
                for k in ("dollars", "tokens") if budget.get(k) is not None}
    except (TypeError, ValueError):
        raise ValueError("is numbers: dollars and tokens") from None
    if any(v < 0 for v in kept.values()):
        raise ValueError("is not negative")
    return kept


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

    def groups(self, name: str) -> list:
        return list(self.current().get(name, {}).get("groups", []))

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
        entry = self.current().get(name, {})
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
        entry = self.current().get(name, {})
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
        entry = self.current().get(name, {})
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
        entry = self.current().get(name, {})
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
        """The most *name* may spend a month (``dollars``, ``tokens``): as
        they say, else as the first of their groups, by name, that says;
        none (``{}``) if no one does."""
        entry = self.current().get(name, {})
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
        entry = self.current().get(name, {})
        if "claude_code" in entry:
            return entry["claude_code"]
        return any(self._groups.get(g, {}).get("claude_code", False)
                   for g in entry.get("groups", []))

    def identity(self, name: str) -> tuple:
        """Return the variables of the sessions of *name* and their groups,
        as :class:`~neurolang_apps.utils.tui.sessions.Sessions` asks: their
        assistant and whether they may give their own key go there too."""
        entry = self.current().get(name, {})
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
        entry = self.current()[name]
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
                "default": entry.get("llm_default", "")}

    def change_group(self, group: str, env=None, llm=None,
                     own_key=None, claude_code=None, budget=None,
                     llm_default=None) -> None:
        """Change the variables *env* of *group* (a None value removes
        one), its assistant *llm* and whether its users may give their own
        key, *own_key* (see :meth:`change`), whether they may use the
        Claude Code provider, *claude_code*, the most its users may spend
        a month, *budget*, and its default assistant, *llm_default* (see
        :func:`_change_assistant`); a group left with nothing is
        forgotten."""
        with self._changing():
            if not group or not group.strip():
                raise ValueError("A group's name is not empty")
            groups = {n: {**g, "env": dict(g["env"])}
                      for n, g in self._groups.items()}
            entry = groups.setdefault(group, {"env": {}})
            _change_env(entry["env"], env)
            _change_assistant(entry, llm, own_key, claude_code, llm_default)
            _change_budget(entry, budget)
            if not entry["env"] and set(entry) == {"env"}:
                del groups[group]
            self._write(self._users, groups)

    def copy_assistants(self, source: str, targets, name: str = "",
                        replace: bool = False) -> list:
        """Copy the assistant *name* (all, if none) of *source* to each of
        *targets*, with its model, key, effort and price; each one is a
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


def _used(activity, user: str) -> dict:
    """What *user* spent this month on a key but their own in the page:
    ``tokens`` and ``dollars`` (those of the answers that have them)."""
    rows = [r for r in (activity.spend(_month_start(), user=user)
                        if activity else []) if r["key"] != "page"]
    return {"tokens": sum((r["tokens_in"] or 0) + (r["tokens_out"] or 0)
                          for r in rows),
            "dollars": round(sum(r["cost"] or 0 for r in rows), 4)}


def _over_budget(budget: dict, used: dict) -> str:
    """Say what is over of the monthly *budget* by what is *used*, or
    nothing."""
    for key, unit in (("dollars", "$"), ("tokens", " tokens")):
        if key in budget and used[key] >= budget[key]:
            return (f"Your budget of the month is spent: {used[key]:g}"
                    f"{unit} of {budget[key]:g}{unit}. Ask an admin for "
                    "more, or give your own key in the AI assistant panel.")
    return ""


def _asks(text: str) -> bool:
    """Whether the input *text* asks the AI assistant (``.ask``, ``.llm``
    and a question), which costs."""
    from neurolang_apps.utils.tui.assistant import LLM_SETTINGS

    words = text.split()
    return words[:1] == [".ask"] or (
        words[:1] == [".llm"] and len(words) > 1
        and words[1] not in LLM_SETTINGS)


def _month_start():
    """The start of this month, UTC: from when the spend is shown."""
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).replace(
        day=1, hour=0, minute=0, second=0, microsecond=0)


def _assistants(entry: dict) -> dict:
    """Return the assistants of a user's or group's *entry*, by name:
    ``llm``, named ``default``, then ``llms``."""
    return {**({"default": entry["llm"]} if entry.get("llm") else {}),
            **entry.get("llms", {})}


def _store_assistants(entry: dict, named: dict) -> None:
    """Keep the assistants *named* in a user's or group's *entry* (see
    :func:`_assistants`)."""
    entry.pop("llm", None)
    entry.pop("llms", None)
    named = dict(named)
    if "default" in named:
        entry["llm"] = named.pop("default")
    if named:
        entry["llms"] = named


def _label(llm: dict) -> str:
    effort = f", {llm['effort']} effort" if llm.get("effort") else ""
    return f"{llm['provider']} ({llm.get('model') or 'its model'}{effort})"


def _change_assistant(entry: dict, llm, own_key, claude_code=None,
                      llm_default=None, users_assistant=False) -> None:
    """Change an assistant of a user's or group's *entry*: *llm*, a
    provider of the page's form with its ``model``, ``base_url`` (that of
    ``custom``), ``key`` (the key it had kept if none is given, for the
    same provider and address only) and ``price`` (``input`` and
    ``output``, dollars a million tokens; the one it had if not given),
    named ``name`` (``default``, the ``llm``, if none), or with
    ``remove`` to remove it, or False to remove the default, None to
    leave it; *own_key* and *claude_code* (whether the sessions may use the
    Claude Code provider) True, False, ``"inherit"`` or None; *llm_default*,
    the name of the assistant its users have unless they choose (``""``:
    the first), or ``default`` true in *llm*, which makes *llm* it; not for
    a user's (*users_assistant*), who has the assistant they chose
    (``llm_choice``)."""
    if llm is not None:
        name = str((llm or {}).get("name") or "default").strip()
        named = _assistants(entry)
        if llm is False or llm.get("remove"):
            named.pop(name, None)
        else:
            named[name] = _assistant_of(llm, named.get(name) or {})
        _store_assistants(entry, named)
        if llm and not llm.get("remove") and llm.get("default") \
                and not users_assistant:
            llm_default = name
    if llm_default is not None:
        if llm_default and llm_default not in _assistants(entry):
            raise ValueError(f"No assistant named {llm_default!r} to make "
                             "the default")
        if llm_default:
            entry["llm_default"] = str(llm_default)
        else:
            entry.pop("llm_default", None)
    if entry.get("llm_default") not in _assistants(entry):
        entry.pop("llm_default", None)  # removed with its assistant
    for policy, choice in (("own_key", own_key), ("claude_code", claude_code)):
        if choice == "inherit":
            entry.pop(policy, None)
        elif choice is not None:
            entry[policy] = bool(choice)


def _change_budget(entry: dict, budget) -> None:
    """Change the monthly budget of a user's or group's *entry*:
    *budget*'s ``dollars`` and ``tokens`` (one left out or empty is
    removed), or False to remove it, None to leave it."""
    if budget is None:
        return
    entry.pop("budget", None)
    if budget:
        kept = _budget_of({k: (v if v != "" else None)
                           for k, v in budget.items()})
        if kept:
            entry["budget"] = kept


def _check_assistant_effort(provider: str, effort: str) -> None:
    """Raise ValueError unless *effort* is a level of the API of *provider*
    (``claude-code`` or one of the page's)."""
    try:
        from neurolang_apps.utils.llm.browser import PROVIDERS
        from neurolang_apps.utils.llm.config import (
            LLMConfigError, check_effort)
    except ImportError:  # without the extra llm: not checked
        return
    api = CLAUDE_CODE if provider == CLAUDE_CODE \
        else PROVIDERS.get(provider, {}).get("api", "openai")
    try:
        check_effort(api, effort, f"the assistant of {provider}")
    except LLMConfigError as error:
        raise ValueError(str(error)) from error


def _assistant_of(llm: dict, old: dict) -> dict:
    """Return the assistant *llm* of the page's form says, in place of
    *old* (see :func:`_change_assistant`)."""
    provider = str(llm.get("provider", ""))
    try:
        from neurolang_apps.utils.llm.browser import PROVIDERS
    except ImportError:  # without the extra llm: not checked
        PROVIDERS = None
    claude = provider == CLAUDE_CODE
    if not provider or PROVIDERS is not None and not claude \
            and provider not in PROVIDERS:
        raise ValueError(f"No provider {provider!r}: one of "
                         f"{', '.join([*(PROVIDERS or []), CLAUDE_CODE])}")
    base_url = "" if claude else llm.get("base_url") or ""
    if PROVIDERS and not claude and not PROVIDERS[provider]["base_url"] \
            and not base_url:
        raise ValueError(f"The assistant of {provider} needs its address, "
                         "base_url")
    same = (old.get("provider"), old.get("base_url") or "") == \
        (provider, base_url)
    # Claude Code uses the sign-in of whoever runs the server: no key.
    key = "" if claude else llm.get("key") or (
        old.get("key") if same else "")
    if not key and not claude:
        raise ValueError(f"The assistant of {provider} needs its key")
    effort = str(llm["effort"] if llm.get("effort") is not None
                 else old.get("effort") or "")
    if effort in ("default", "none"):
        effort = ""
    if effort:
        _check_assistant_effort(provider, effort)
    kept = {k: str(v) for k, v in {
        "provider": provider,
        "model": llm.get("model") or ("sonnet" if claude else None),
        "base_url": base_url, "key": key, "effort": effort}.items() if v}
    price = llm.get("price") or old.get("price")
    if price:
        try:
            kept["price"] = {k: float(price[k]) for k in ("input", "output")}
        except (TypeError, KeyError, ValueError):
            raise ValueError("A price is its input and output, in dollars a "
                             "million tokens")
    return kept


def guest_identity(strip=()) -> tuple:
    """Return the variables and the group of a guest's sessions: no key of
    the server (the variables *strip* taken out of their process), theirs
    from the page."""
    return {**{name: None for name in strip}, BRING_KEY_ENV: "1"}, \
        GUEST_GROUP


def session_identity(users: "Users", name: str, strip=()) -> tuple:
    """Return the variables and the groups of the sessions of *name*, a user
    of *users* or a guest: those of :func:`guest_identity`, or the server's
    keys *strip* names under the user's and their groups'; and, in all, that
    the server is shared, so that no one uses the sign-in to Claude of whoever
    runs it, unless an admin allows it to a user or a group (``claude_code``)."""
    if name.startswith(GUEST_PREFIX):
        env, groups = guest_identity(strip)
    else:
        env, groups = users.identity(name)
        # The server's keys, under the user's and their groups'.
        env = {**{n: os.environ[n] for n in strip if n in os.environ}, **env}
    if not name.startswith(GUEST_PREFIX) and users.claude_code(name):
        return env, groups  # an admin allowed them the sign-in
    return {**env, MULTI_USER_ENV: "1"}, groups


def server_key_names(env_file_names=()) -> list:
    """Return the variables holding keys of the server: those of
    ``--env-file`` and those the providers of its configuration read."""
    names = set(env_file_names)
    try:
        from neurolang_apps.utils.llm.config import load_config

        names |= {p.api_key_env for p in load_config().providers.values()
                  if p.api_key_env}
    except Exception:
        pass
    return sorted(names)


def _default_name(value):
    """Return the default assistant a console form says: None if it says
    nothing, ``""`` (the first) for ``none``, else its name."""
    value = str(value or "").strip()
    return None if not value else "" if value == "none" else value


def _providers() -> list:
    """Return the providers of the page's form, or none without the extra
    llm."""
    try:
        from neurolang_apps.utils.llm.browser import providers_for_form
    except ImportError:
        return []
    return providers_for_form()


def _change_env(env: dict, changes) -> None:
    """Change the variables *env* as *changes* say (None removes one)."""
    for variable, value in (changes or {}).items():
        if not str(variable).isidentifier():
            raise ValueError(f"{variable} is not a variable's name")
        if value is None:
            env.pop(variable, None)
        else:
            env[variable] = str(value)


def key_status(entry: dict, groups=None) -> dict:
    """Return, for the admin console, the variables a user (or a group)
    has (their names) and whose key their assistant answers with: ``own``,
    that of one of their *groups* (``group``, with its name in ``group``),
    the server's (``server``), ``none`` (the user gives it in the page) or
    ``unneeded``; never a key."""
    from neurolang_apps.utils.llm.config import load_config

    env = entry.get("env", {})
    status = {"variables": sorted(env)}
    from_group = {}
    for group in entry.get("groups", []):
        for variable, value in (groups or {}).get(group, {}).items():
            from_group.setdefault(variable, (group, value))
    config = env.get("NEUROLANG_LLM_CONFIG") or \
        from_group.get("NEUROLANG_LLM_CONFIG", ("", None))[1]
    try:
        provider = load_config(config).provider()
    except Exception as error:
        return {**status, "assistant": "unknown",
                "detail": type(error).__name__}
    variable = provider.api_key_env
    status.update(provider=f"{provider.name} ({provider.model})",
                  variable=variable or "")
    if not variable:
        return {**status, "assistant": "unneeded"}
    if env.get(variable):
        return {**status, "assistant": "own"}
    if variable in from_group:
        return {**status, "assistant": "group",
                "group": from_group[variable][0]}
    if os.environ.get(variable):
        return {**status, "assistant": "server"}
    return {**status, "assistant": "none"}


def users_assistants(users: "Users") -> dict:
    """Return, by user of *users*, the provider and model their assistant
    answers with by default (their ``llm``, their groups', else the
    server's configuration with their variables and their groups'), or
    None if it has no key (they give theirs in the page); warn if the
    variables of a user give no key."""
    assistants = {}
    for name in users.current():
        assistant = users.assistant(name)
        if assistant:
            assistants[name] = (f"{assistant['provider']} "
                                f"({assistant.get('model') or 'its model'})")
            continue
        env = users.env(name)
        saved = dict(os.environ)
        os.environ.update(env)
        try:
            assistants[name] = default_assistant(quiet=True)
        except SystemExit as error:
            if env:
                print(f"The variables of {name} give their assistant no "
                      f"key: {error}", file=sys.stderr, flush=True)
            assistants[name] = None
        finally:
            os.environ.clear()
            os.environ.update(saved)
    return assistants


def _fingerprint(entry: dict) -> str:
    """What changes when a user's password does: a login made before is
    then out (that of ORCID, without a password, stays)."""
    return hashlib.sha256(
        entry.get("password", "orcid").encode()).hexdigest()[:16]


def sign_login(secret: bytes, name: str, users, seconds: int) -> str:
    """Return the value of the login cookie of *name* (a user, or a guest),
    good for *seconds*, signed with *secret*."""
    login = {"u": name, "e": int(time.time()) + seconds, "i": time.time()}
    if name.startswith(GUEST_PREFIX):
        login["g"] = 1
    else:
        login["p"] = _fingerprint(users.current()[name])
    payload = base64.urlsafe_b64encode(json.dumps(login).encode()).decode()
    signature = hmac.new(secret, payload.encode(), "sha256").hexdigest()
    return f"{payload}.{signature}"


def check_login(secret: bytes, value: str, users, guests: bool = False,
                logged_out=None):
    """Return the user of the login cookie *value* if it is good: signed
    with *secret*, not expired, made after its user last logged out (as
    *logged_out* says, by name), of a user who is still there with the same
    password, or of a guest if *guests* are let in; else None."""
    payload, _, signature = value.partition(".")
    good = hmac.new(secret, payload.encode(), "sha256").hexdigest()
    if not hmac.compare_digest(signature.encode(), good.encode()):
        return None
    try:
        login = json.loads(base64.urlsafe_b64decode(payload.encode()))
    except ValueError:
        return None
    if not isinstance(login, dict) or login.get("e", 0) < time.time():
        return None
    name = str(login.get("u", ""))
    if login.get("i", 0) <= (logged_out or {}).get(name, -1):
        return None
    if login.get("g"):
        return name if guests and name.startswith(GUEST_PREFIX) else None
    entry = users.current().get(name)
    if entry is None or login.get("p") != _fingerprint(entry):
        return None
    return name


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


def default_assistant(quiet: bool = False) -> str:
    """Return the provider and the model the assistant answers with by
    default, with the keys of the environment; stop, telling why, if it
    cannot (its key is not there)."""
    from neurolang_apps.utils.llm.config import load_config

    try:
        provider = load_config().provider()
        provider.api_key()
    except Exception as error:
        sys.exit(f"{error}" if quiet else
                 f"The assistant cannot answer with --env-file: {error}")
    return f"{provider.name} ({provider.model})"


# The service running the server, of this user: a unit of systemd's user
