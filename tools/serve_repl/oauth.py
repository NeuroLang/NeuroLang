"""The sign-in of the MCP clients that ask for one (OAuth 2.1 with PKCE, as
the MCP specification has it): what the server tells of itself, and the
codes it gives."""

import base64
import hashlib
import hmac
import ipaddress
import time
import urllib.parse

from .config import (OAUTH_PATHS, OAUTH_CODE_SECONDS, OAUTH_CODE_KIND,
                     OAUTH_CLIENT_DAYS, MCP_PATH)
from .sessions import sign, unsign


def resource_metadata(origin: str) -> dict:
    """What the MCP endpoint at *origin* tells of itself (RFC 9728): who
    signs its clients in."""
    return {"resource": origin + MCP_PATH, "authorization_servers": [origin]}


def server_metadata(origin: str) -> dict:
    """What the server at *origin* tells of how its clients sign in
    (RFC 8414): registering, asking for a code with a PKCE challenge, and
    giving it back for a token."""
    return {
        "issuer": origin,
        "registration_endpoint": origin + OAUTH_PATHS["register"],
        "authorization_endpoint": origin + OAUTH_PATHS["authorize"],
        "token_endpoint": origin + OAUTH_PATHS["token"],
        "response_types_supported": ["code"],
        "grant_types_supported": ["authorization_code"],
        "code_challenge_methods_supported": ["S256"],
        "token_endpoint_auth_methods_supported": ["none"],
    }


def challenge(verifier: str) -> str:
    """The PKCE challenge (S256) of *verifier*."""
    return base64.urlsafe_b64encode(
        hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()


def check_redirect(uri: str) -> str:
    """Return *uri*, where a client takes the code, if it may: HTTPS, or
    the client's own machine; else raise ValueError, telling why."""
    parts = urllib.parse.urlsplit(uri)
    try:
        local = parts.hostname == "localhost" or \
            ipaddress.ip_address(parts.hostname or "").is_loopback
    except ValueError:
        local = False
    if parts.fragment or not (parts.scheme == "https" and parts.hostname
                              or parts.scheme == "http" and local):
        raise ValueError("invalid_redirect_uri")
    return uri


def new_client(secret: bytes, redirects: list) -> str:
    """The client_id of a client that registered the addresses *redirects*:
    they are in it, signed, so the server keeps nothing."""
    return sign(secret, {"r": redirects, "e": int(
        time.time()) + OAUTH_CLIENT_DAYS * 86400})


def check_client(secret: bytes, client_id: str, redirect: str) -> str:
    """Return *client_id* if it is one :func:`new_client` made, of a client
    that registered *redirect*; else raise ValueError, telling why."""
    registered = unsign(secret, client_id)
    if registered is None or redirect not in registered.get("r", ()):
        raise ValueError("invalid_client")
    return client_id


def new_code(secret: bytes, user: str, challenge_: str, redirect: str,
             client_id: str) -> str:
    """The code that lets the client *client_id*, at *redirect*, ask for a
    token of *user*, with the verifier of *challenge_*, for a few seconds."""
    return sign(secret, {"k": OAUTH_CODE_KIND, "u": user, "c": challenge_,
                         "r": redirect, "a": client_id,
                         "e": int(time.time()) + OAUTH_CODE_SECONDS})


def code_user(secret: bytes, code: str, redirect: str, verifier: str,
              client_id: str) -> str:
    """Return the user a good *code* was given to, for the client
    *client_id* at *redirect* that has *verifier*; else raise ValueError."""
    given = unsign(secret, code)
    if given is None or given.get("k") != OAUTH_CODE_KIND \
            or given.get("r") != redirect or given.get("a") != client_id \
            or not hmac.compare_digest(
                str(given.get("c", "")).encode(),
                challenge(verifier).encode()):
        raise ValueError("invalid_grant")
    return str(given["u"])
