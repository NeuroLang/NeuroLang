"""The assistants of the users of the REPL server, their keys, their budgets
and what they used."""

import math
import os
import sys

from .config import CALL_LIMITS, CLAUDE_CODE


def _read_assistant(path, owner: str, entry: dict) -> None:
    """Check the assistants of *entry*: ``llm``, its ``provider``,
    ``model``, ``base_url``, ``key`` and ``price`` (its ``input`` and
    ``output``, in dollars a million tokens), ``effort`` and ``timeout``
    (seconds a request to the model may take), ``max_calls`` (the most
    requests to the model a question makes) and ``monthly_calls`` (the
    most a user makes a month through it), and ``llms``,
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
        if llm.get("timeout") is not None:
            try:
                kept["timeout"] = _timeout_of(llm["timeout"])
            except ValueError as error:
                sys.exit(f"{path}: the timeout of the {what} of {owner} "
                         f"{error}")
        from neurolang_apps.utils.llm.config import calls_of

        for limit in CALL_LIMITS:
            if llm.get(limit) is not None:
                try:
                    kept[limit] = calls_of(_number(llm[limit]))
                except ValueError as error:
                    sys.exit(f"{path}: the {limit} of the {what} of {owner} "
                             f"{error}")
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


def _timeout_of(timeout) -> float:
    """Return the *timeout* of the requests to a model, its seconds."""
    try:
        seconds = float(timeout)
    except (TypeError, ValueError):
        seconds = 0.0
    if isinstance(timeout, bool) or not 0 < seconds < math.inf:
        raise ValueError("is its seconds a request, above 0")
    return seconds


def _number(text):
    """Return *text*, a number of a form, as a number if it is one."""
    try:
        return float(text) if isinstance(text, str) else text
    except ValueError:
        return text


#: What a monthly budget caps, with its unit as the refusal says it.
BUDGET_UNITS = {"dollars": "$", "tokens": " tokens", "calls": " LLM calls"}


def _budget_of(budget) -> dict:
    """Return the monthly *budget* a user or group may spend, its
    ``dollars``, its ``tokens`` (sent and received) and its ``calls`` to
    the model, each if given."""
    if not isinstance(budget, dict) or set(budget) - set(BUDGET_UNITS):
        raise ValueError("is its dollars, its tokens and its calls a month")
    try:
        kept = {k: (float if k == "dollars" else int)(budget[k])
                for k in BUDGET_UNITS if budget.get(k) is not None}
    except (TypeError, ValueError):
        raise ValueError("is numbers: dollars, tokens and calls") from None
    if any(v < 0 for v in kept.values()):
        raise ValueError("is not negative")
    return kept


def _used(activity, user: str, assistant: str = "") -> dict:
    """What *user* spent this month on a key but their own in the page, or
    on the *assistant* (its id) if given: ``calls``, ``tokens`` and
    ``dollars`` (those of the answers that have them)."""
    rows = [r for r in (activity.spend(_month_start(), user=user)
                        if activity else [])
            if r["key"] == assistant or not assistant and r["key"] != "page"]
    return {"calls": sum(r["calls"] or 0 for r in rows),
            "tokens": sum((r["tokens_in"] or 0) + (r["tokens_out"] or 0)
                          for r in rows),
            "dollars": round(sum(r["cost"] or 0 for r in rows), 4)}


def _over_budget(budget: dict, used: dict, assistant: str = "") -> str:
    """Say what is over of the monthly *budget* by what is *used*, or
    nothing; *assistant* (its id) says the limit is the assistant's."""
    for key, unit in BUDGET_UNITS.items():
        if key in budget and used[key] >= budget[key]:
            if assistant:
                return (f"The assistant {assistant} is at its limit of "
                        f"the month for you: {used[key]:g} of "
                        f"{budget[key]:g}{unit}. Ask an admin to raise it "
                        "or to choose another assistant for you.")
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
    ``max_calls`` and ``monthly_calls`` (see :func:`_read_assistant`; the
    ones it had if not given, 0 removes them),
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
    *budget*'s ``dollars``, ``tokens`` and ``calls`` (one left out or empty is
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
    timeout = llm.get("timeout") or old.get("timeout")  # not on the form
    if timeout:
        try:
            kept["timeout"] = _timeout_of(timeout)
        except ValueError as error:
            raise ValueError(f"A timeout {error}") from None
    for limit in CALL_LIMITS:  # 0 removes it, none keeps the old one
        calls = old.get(limit) if llm.get(limit) in (None, "") \
            else llm[limit]
        if calls and calls not in ("0", "0.0", 0):
            from neurolang_apps.utils.llm.config import calls_of

            try:
                kept[limit] = calls_of(_number(calls))
            except ValueError as error:
                raise ValueError(f"The {limit} {error}") from None
    price = llm.get("price") or old.get("price")
    if price:
        try:
            kept["price"] = {k: float(price[k]) for k in ("input", "output")}
        except (TypeError, KeyError, ValueError):
            raise ValueError("A price is its input and output, in dollars a "
                             "million tokens")
    return kept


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
