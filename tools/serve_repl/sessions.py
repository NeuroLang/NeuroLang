"""The identities of the sessions of the REPL server and their signed logins."""

import base64
import hashlib
import hmac
import json
import os
import time

from .config import GUEST_PREFIX, GUEST_GROUP, BRING_KEY_ENV, MULTI_USER_ENV


def guest_identity(strip=()) -> tuple:
    """Return the variables and the group of a guest's sessions: no key of
    the server (the variables *strip* taken out of their process), theirs
    from the page."""
    return {**{name: None for name in strip}, BRING_KEY_ENV: "1"}, \
        GUEST_GROUP


def session_identity(users: "Users", name: str, strip=(),
                     endpoints=None) -> tuple:
    """Return the variables and the groups of the sessions of *name*, a user
    of *users* or a guest: those of :func:`guest_identity`, or the server's
    keys *strip* names under the user's and their groups'; and, in all, that
    the server is shared, so that no one uses the sign-in to Claude of whoever
    runs it, unless an admin allows it to a user or a group (``claude_code``);
    and that the sessions of the admins fetch any address
    (``neurolang.confine.ANY_ADDRESS_ENV``); and, if *endpoints* (an
    :class:`AllowedEndpoints`) is given, the endpoints they may ask
    (``neurolang.confine.ENDPOINTS_ENV``) and the ``templates`` of their
    presets (``sparql_endpoint.TEMPLATES_ENV``), which ``use_identity``
    updates in the running sessions."""
    if name.startswith(GUEST_PREFIX):
        env, groups = guest_identity(strip)
        if users.assistant(name):  # the guests' own, set by an admin
            env, groups = users.identity(name)
            # not the server's keys: those of the group ``guest`` only
            env = {**{n: None for n in strip}, **env}
    else:
        env, groups = users.identity(name)
        # The server's keys, under the user's and their groups'.
        env = {**{n: os.environ[n] for n in strip if n in os.environ}, **env}
    if users.is_admin(name):  # an admin fetches any address, no file more
        from neurolang.confine import ANY_ADDRESS_ENV

        env = {**env, ANY_ADDRESS_ENV: "1"}
    if endpoints is not None:
        from neurolang.confine import ENDPOINTS_ENV

        env = {**env, ENDPOINTS_ENV: "\n".join(endpoints.allowed)}
        from neurolang_apps.utils.sparql_endpoint import TEMPLATES_ENV

        # the templates of the presets: the endpoints' trusted relations
        env = {**env, TEMPLATES_ENV: json.dumps({
            preset["url"]: preset["templates"]
            for preset in endpoints.presets if preset.get("templates")
        })}
        if endpoints.max_rows:
            from neurolang_apps.utils.sparql_endpoint import MAX_ROWS_ENV

            env = {**env, MAX_ROWS_ENV: str(endpoints.max_rows)}
    if not name.startswith(GUEST_PREFIX) and users.claude_code(name):
        return env, groups  # an admin allowed them the sign-in
    return {**env, MULTI_USER_ENV: "1"}, groups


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
    return sign(secret, login)


def sign(secret: bytes, value: dict) -> str:
    """Return *value* as text signed with *secret*."""
    payload = base64.urlsafe_b64encode(json.dumps(value).encode()).decode()
    signature = hmac.new(secret, payload.encode(), "sha256").hexdigest()
    return f"{payload}.{signature}"


def unsign(secret: bytes, text: str):
    """Return the value that :func:`sign` made *text* of, if it is signed
    with *secret* and not expired (its ``e``, a time); else None."""
    payload, _, signature = text.partition(".")
    good = hmac.new(secret, payload.encode(), "sha256").hexdigest()
    if not hmac.compare_digest(signature.encode(), good.encode()):
        return None
    try:
        value = json.loads(base64.urlsafe_b64decode(payload.encode()))
    except ValueError:
        return None
    if not isinstance(value, dict) or value.get("e", 0) < time.time():
        return None
    return value


def check_login(secret: bytes, value: str, users, guests: bool = False,
                logged_out=None):
    """Return the user of the login cookie *value* if it is good: signed
    with *secret*, not expired, made after its user last logged out (as
    *logged_out* says, by name), of a user who is still there with the same
    password, or of a guest if *guests* are let in; else None."""
    login = unsign(secret, value)
    if login is None:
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
