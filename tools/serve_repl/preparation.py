"""The site, the bundle and the engines the REPL server serves, and the
artifacts it downloads."""

import importlib.util
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import yaml

from .config import (
    BUNDLE_SCRIPT, PAGE, LOGO, DEFAULT_DOWNLOADS, REPOSITORY, ARTIFACTS,
    RUN_FILE, SPARQL_RECORDS, PRESET_FIELDS, write_json)


def bundle_script():
    """Return the module of the bundle script."""
    spec = importlib.util.spec_from_file_location(
        "make_repl_bundle", BUNDLE_SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bundle_engines() -> tuple:
    """Return the engines the bundle script builds by default."""
    return bundle_script().ENGINES


def built_engines(repl: Path) -> set:
    """Return the engines of the bundle in *repl* (none if it is not there)."""
    try:
        bundle = json.loads((repl / "bundle.json").read_text())
    except (OSError, ValueError):
        return set()
    return set(bundle.get("engines") or ["neurosynth"])


def build_bundle(
    repl: Path, embeddings, engines=None, downloads=DEFAULT_DOWNLOADS,
) -> None:
    """Build the page's bundle in *repl*, with the text embeddings of the
    data directory *embeddings* if given, and the data of the *engines*
    (by default all those of the page), what they download kept in
    *downloads* (none if None)."""
    command = [sys.executable, str(BUNDLE_SCRIPT), str(repl)]
    if embeddings:
        command.append(str(embeddings))
    if downloads is not None:
        command += ["--downloads", str(downloads)]
    for engine in engines or ():
        command += ["--engine", engine]
    subprocess.check_call(command)


def prepare_site(
    site: Path, rebuild: bool = False, embeddings=None, clear: bool = False,
    engines=None, downloads=DEFAULT_DOWNLOADS,
) -> Path:
    """
    Put the page and the logo in *site*, build the bundle if it is not
    there, lacks one of the *engines* (by default all of the page's) or
    *rebuild*, and return the path of the page.

    The page is copied each time, so that it is that of the checkout.
    *clear* removes the page and the bundle built before (wheels, data of
    the engine and its kept tables, embeddings files), then builds it
    again; the text embeddings kept in *embeddings* stay.
    """
    repl = site / "_static" / "repl"
    if clear:
        shutil.rmtree(repl, ignore_errors=True)
        rebuild = True
    repl.mkdir(parents=True, exist_ok=True)
    wanted = set(engines or bundle_engines())
    if rebuild or not wanted <= built_engines(repl):
        if downloads == DEFAULT_DOWNLOADS:
            build_bundle(repl, embeddings, engines)
        else:
            build_bundle(repl, embeddings, engines, downloads=downloads)
    return copy_page(site)


def copy_page(site: Path) -> Path:
    """Copy the page of the checkout and the logo into *site*; return the
    path of the page."""
    repl = site / "_static" / "repl"
    repl.mkdir(parents=True, exist_ok=True)
    shutil.copytree(LOGO, site / "_static" / "logo", dirs_exist_ok=True)
    for path in PAGE.iterdir():
        if path.is_file():
            shutil.copy(path, repl / path.name)
    return repl / "index.html"


def _prepare_engine(data_dir, name, resolution, light, embeddings) -> None:
    """Build the engine *name* on *data_dir*, as a session does, telling its
    steps: what it downloads, and the tables it finds, are kept there (and,
    with *embeddings*, its text embeddings and their model)."""
    from neurolang_apps.utils.tui.local_backend import LocalBackend

    backend = LocalBackend(data_dir, resolution=resolution, light=light,
                           preload_embeddings=embeddings)
    backend.build(
        name, lambda step: print(f"  {name}: {step}", flush=True)
    )


def _prepare_in_child(data_dir, resolution, light, embeddings):
    """Return the function building an engine in a process of its own,
    which tells whether it could: the memory of the engine is not kept by
    the server's process."""
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    children = []

    def run(name) -> bool:
        child = context.Process(
            target=_prepare_engine,
            args=(data_dir, name, resolution, light, embeddings),
        )
        children[:] = [child]
        child.start()
        child.join()
        return child.exitcode == 0

    def stop() -> None:
        """Kill the engine being built, if one is."""
        for child in children:
            if child.is_alive():
                child.kill()

    run.stop = stop
    return run


def prepare_engines(
    data_dir: Path, engines, resolution: float = 2.0, light: bool = False,
    run=None, embeddings: bool = False,
) -> list:
    """
    Build each of the *engines* once on *data_dir*, before the server
    serves: what they download (atlases, templates, studies) and the
    tables they take long to find are kept there, so that a session starts
    from them, without the network (with *embeddings*, their text
    embeddings and the model of these too). Tell how each went; return the
    names
    of those that could not be built, whose sessions download what they
    lack, if they can. *run*(name) builds one and tells whether it could
    (by default in a process of its own).
    """
    run = run or _prepare_in_child(data_dir, resolution, light, embeddings)
    failed = []
    for name in engines:
        print(f"Preparing the engine {name} in {data_dir}…", flush=True)
        start = time.monotonic()
        if run(name):
            print(f"The engine {name} is ready "
                  f"({time.monotonic() - start:.0f} s)", flush=True)
        else:
            failed.append(name)
            print(f"The engine {name} could not be prepared (see above): "
                  "its sessions download what it lacks, if they can",
                  flush=True)
    return failed


class Preparation:
    """
    The engines the server prepares (:func:`prepare_engines`) while it
    serves, in a thread of its own, in the order of *engines*: a session
    of an engine not yet prepared waits for it (:meth:`wait`), rather
    than build it too, as the server's builders would. *ready*, if
    given, is called with the name of each engine as it is prepared (or
    could not be), in that thread.
    """

    def __init__(self, data_dir: Path, engines, resolution: float = 2.0,
                 light: bool = False, embeddings: bool = False, run=None,
                 ready=None):
        self.data_dir, self.engines = data_dir, list(engines)
        self.resolution, self.light = resolution, light
        self.embeddings = embeddings
        self._pending = {name: threading.Event() for name in self.engines}
        self._run = run or _prepare_in_child(
            data_dir, resolution, light, embeddings
        )
        self._ready = ready
        self.thread = None

    def start(self) -> "Preparation":
        """Prepare the engines, from now on, in a thread."""
        self.thread = threading.Thread(
            target=self._prepare, name="neurolang-repl-prepare", daemon=True
        )
        self.thread.start()
        return self

    def _prepare(self) -> None:
        def run(name) -> bool:
            try:
                return self._run(name)
            finally:
                self._pending[name].set()
                if self._ready is not None:
                    self._ready(name)

        prepare_engines(
            self.data_dir, self.engines, self.resolution, self.light,
            run=run, embeddings=self.embeddings,
        )

    def wait(self, engine: str, timeout: float) -> bool:
        """Wait at most *timeout* seconds for *engine* to be prepared;
        return whether it is (an engine not to be prepared is)."""
        pending = self._pending.get(engine)
        return pending is None or pending.wait(timeout)

    def close(self) -> None:
        """Stop preparing: kill the engine being built."""
        stop = getattr(self._run, "stop", None)
        if stop is not None:
            stop()


def prepare_local_site(site: Path, engines=None, users=False, default=None,
                       saved=None):
    """
    Put the page in *site* with a ``bundle.json`` telling it to have this
    machine's Python answer it (``"backend": "local"``), offering the
    *engines* (by default all of the page's), starting with *default* (by
    default the bundle's), and that it has *users* (whose account page it
    links); return the engines it offers, an :class:`EngineChoice` (its
    ``page`` the path of the page), which the admin console changes, its
    choice kept in the file *saved* if given.
    """
    page = copy_page(site)
    choice = EngineChoice(page, engines or bundle_engines(), default, users,
                          saved)
    bundle_script().write_highlight_words(page.parent)
    return choice


def engines_path(users_path: Path) -> Path:
    """The file of the admin console's choice of the engines, next to the
    users file."""
    users_path = Path(users_path)
    return users_path.with_name(users_path.name + ".engines.json")


class EngineChoice:
    """
    The engines the page offers, in its ``bundle.json``, which it reads when
    it opens: of the *engines* the server prepared, those the admin console
    did not turn off, and the one it starts with, *default* (the bundle's if
    None) unless the console chose another; and the records a load from a
    SPARQL endpoint asks by default and at most (``sparql``), which the
    console may change from those of the page's ``settings.yaml``. The console's choice is kept in
    the file *saved* if given (:func:`engines_path`), which a restart reads
    again; the engines it does not name (added to ``--engine`` since) are
    offered. The server starts no session on an engine turned off.
    """

    def __init__(self, page: Path, engines, default=None, users=False,
                 saved=None):
        script = bundle_script()
        self.page, self.users = page, users
        self.saved = saved and Path(saved)
        self.entries = {
            name: {"label": script.LABELS.get(name, name),
                   # what the page's credits list (credits.html)
                   "acknowledgements": script.acknowledgements(name)}
            for name in engines
        }
        default = default or getattr(script, "DEFAULT_ENGINE", None)
        self.default = default if default in self.entries else engines[0]
        self.off = set()
        #: The presets of the endpoint form the server offers
        #: (:class:`AllowedEndpoints`), None for those of settings.yaml.
        self.presets = None
        self.lock = threading.Lock()
        try:
            kept = json.loads(self.saved.read_text()) if self.saved else {}
        except (OSError, ValueError):
            kept = {}
        if not isinstance(kept, dict) or not isinstance(
                kept.get("off", []), list):
            kept = {}  # not one the console wrote
        configured = self.default
        off = {str(name) for name in kept.get("off", [])} & set(self.entries)
        if off != set(self.entries):  # one at least stays
            self.off = off
        #: The records of a SPARQL endpoint's load: the console's, over the
        #: page's settings.yaml.
        self.sparql = {key: yaml.safe_load(
            (PAGE / "settings.yaml").read_text())["sparql"][key]
            for key in SPARQL_RECORDS}
        if isinstance(kept.get("sparql"), dict):
            self.sparql.update({key: kept["sparql"][key]
                                for key in SPARQL_RECORDS
                                if key in kept["sparql"]})
        if kept.get("default") in self.on():
            self.default = kept["default"]
        elif self.default in self.off:
            self.default = self.on()[0]
        #: Whether the console's choice is not the configuration's.
        self.overrides = bool(self.off) or self.default != configured
        self._write_bundle()

    def on(self) -> list:
        """The engines the page offers."""
        return [name for name in self.entries if name not in self.off]

    def to_build(self) -> list:
        """The engines the page offers, its default first: those the
        builder builds before their sessions (``--no-prebuild``)."""
        return [self.default] + [name for name in self.on()
                                 if name != self.default]

    def state(self) -> dict:
        """The engines, whether each is offered, and the default, for the
        admin console."""
        return {"engines": [{"name": name, "label": entry["label"],
                             "on": name not in self.off}
                            for name, entry in self.entries.items()],
                "default": self.default, "sparql": self.sparql,
                "saved": self.saved and str(self.saved)}

    def change(self, on, default) -> None:
        """Offer the engines *on* only, starting with *default*, one of
        them; keep the choice in the file ``saved``."""
        on = [str(name) for name in on or ()]
        unknown = set(on) - set(self.entries)
        if unknown:
            raise ValueError(f"No engine {', '.join(sorted(unknown))}: "
                             f"those of the server are "
                             f"{', '.join(self.entries)}")
        if not on:
            raise ValueError("The page offers one engine at least")
        if default not in on:
            raise ValueError("The default engine is one of those offered")
        with self.lock:
            self.off, self.default = set(self.entries) - set(on), default
            self._save()

    def change_sparql(self, records, max_records) -> None:
        """Have a load from a SPARQL endpoint ask *records* by default, and
        at most *max_records*; keep it in the file ``saved``."""
        try:
            records, max_records = int(records), int(max_records)
        except (TypeError, ValueError):
            raise ValueError("The records are whole numbers") from None
        if not 0 < records <= max_records:
            raise ValueError("The default records are at least 1, and at "
                             "most the maximum")
        with self.lock:
            self.sparql = {"records": records, "max_records": max_records}
            self._save()

    def set_presets(self, presets) -> None:
        """Offer the presets *presets* in the endpoint form of the pages
        opened from now on (the page reads them in its ``bundle.json``)."""
        with self.lock:
            self.presets = presets
            self._write_bundle()

    def _save(self) -> None:
        if self.saved:
            write_json(self.saved, {"off": sorted(self.off),
                                    "default": self.default,
                                    "sparql": self.sparql})
        self._write_bundle()

    def _write_bundle(self) -> None:
        write_json(self.page.parent / "bundle.json", {
            "backend": "local",
            "engines": {name: self.entries[name] for name in self.on()},
            "default": self.default,
            "sparql": self.sparql,
            **({"presets": self.presets} if self.presets is not None else {}),
            **({"users": True} if self.users else {}),
        })


class AllowedEndpoints:
    """
    The SPARQL endpoints the sessions of a confined server may ask, which
    the admin console lists, adds and removes, and the rows a live relation
    asks at most (*max_rows*, None for the default of
    ``sparql_endpoint.yaml``), kept in the file *saved*
    (:func:`endpoints_path`) for the next start, and in the identity of the
    sessions (:func:`session_identity`), which the running ones take at
    once.

    The endpoints are the *presets* of the page's endpoint form (a label, the
    address, the CONSTRUCT query, a description for the assistant, whether
    the load is live: ``sparql.presets`` of the page's ``settings.yaml``,
    which the server starts with: Bgee, Uberon and MeSH), and other
    *addresses* only allowed. The address of a preset is allowed
    (:attr:`allowed`). The presets are given to the page by *publish*, a
    function of the list, when they change, and at the start (None: the page
    keeps those of its ``settings.yaml``).
    """

    def __init__(self, saved: Path, publish=None):
        self.saved = Path(saved)
        self.publish = publish
        self.lock = threading.Lock()
        try:
            kept = json.loads(self.saved.read_text())
        except (OSError, ValueError):
            kept = []
        if isinstance(kept, list):  # the addresses only, as first kept
            kept = {"addresses": kept}
        self.addresses, self.max_rows = [], None
        self.presets = self.default_presets()
        if isinstance(kept, dict):
            try:
                self.addresses = self._clean(kept.get("addresses", []))
            except ValueError:
                pass
            try:
                self.max_rows = self._rows(kept.get("max_rows"))
            except ValueError:
                pass  # the default, the addresses are valid
            if "presets" in kept:  # even none: the console emptied them
                try:
                    self.presets = self._presets(kept["presets"])
                except ValueError:
                    pass  # those of the settings, the others are valid

    @staticmethod
    def default_presets() -> list:
        """The presets of the page's ``settings.yaml``."""
        settings = yaml.safe_load((PAGE / "settings.yaml").read_text())
        presets = settings.get("sparql", {}).get("presets") or {}
        return AllowedEndpoints._presets(presets.values())

    @property
    def allowed(self) -> list:
        """The addresses the sessions may ask: those of the presets, then
        the others."""
        return list(dict.fromkeys(
            [preset["url"] for preset in self.presets] + self.addresses))

    @staticmethod
    def _clean(addresses) -> list:
        """The addresses *addresses* once, in order, each an address of a
        host (``https://example.org/sparql``)."""
        from neurolang.confine import is_web_address

        kept = dict.fromkeys(
            str(a).strip() for a in addresses if str(a).strip()
        )
        for address in kept:
            if not is_web_address(address) or len(address.split()) != 1 or \
                    not urllib.parse.urlsplit(address).netloc:
                raise ValueError(f"{address} is not the address of an "
                                 "endpoint (https://example.org/sparql)")
        return list(kept)

    @staticmethod
    def _presets(presets) -> list:
        """The presets *presets*, each with the fields of
        :data:`PRESET_FIELDS`: a label (one each), the address of an
        endpoint, a ``CONSTRUCT`` query, a description of at most
        ``ontology.description_chars`` characters, whether it is live, and
        optionally the ``templates`` of the relations the endpoint is
        trusted to define (those of an entry,
        :func:`~neurolang_apps.utils.sparql_endpoint.template_relations`);
        the label and the query have ``ontology.label_chars`` and
        ``ontology.query_chars`` characters at most."""
        from neurolang_apps.utils.llm.config import DEFAULTS
        from neurolang_apps.utils.sparql_endpoint import template_relations

        limits = DEFAULTS["ontology"]
        most = limits["description_chars"]
        kept = []
        for preset in presets or ():
            if not isinstance(preset, dict):
                raise ValueError("A preset gives its "
                                 + ", ".join(PRESET_FIELDS))
            label = str(preset.get("label", "")).strip()
            query = str(preset.get("query", "")).strip()
            description = str(preset.get("description", "")).strip()
            if not label or not query:
                raise ValueError("A preset has a label and a query")
            for name, text in (("label", label), ("query", query)):
                if len(text) > limits[f"{name}_chars"]:
                    raise ValueError(
                        f"The {name} of {label} has {len(text)} "
                        f"characters, {limits[f'{name}_chars']} at most")
            if not re.match(
                    r"(?:\s*(?:PREFIX\s+[^\s<]*\s*|BASE\s*)<[^>]*>)*"
                    r"\s*CONSTRUCT\b", query, re.IGNORECASE):
                raise ValueError(f"The query of {label} is not a CONSTRUCT "
                                 "query")
            if any(label == other["label"] for other in kept):
                raise ValueError(f"Two presets are named {label}")
            if len(description) > most:
                raise ValueError(f"The description of {label} has "
                                 f"{len(description)} characters, {most} "
                                 "at most")
            urls = AllowedEndpoints._clean([preset.get("url", "")])
            if not urls:
                raise ValueError(f"{label} has no address")
            templates = preset.get("templates") or {}
            template_relations({"templates": templates})  # as an entry's
            kept.append({"label": label, "url": urls[0], "query": query,
                         "description": description,
                         "live": bool(preset.get("live")),
                         **({"templates": templates} if templates else {})})
        return kept

    @staticmethod
    def _rows(max_rows):
        """*max_rows* as a whole number of 1 at least, or None."""
        if max_rows in (None, ""):
            return None
        if isinstance(max_rows, bool) or not str(max_rows).isdigit() or \
                int(max_rows) < 1:
            raise ValueError("The rows of a live relation are a whole "
                             "number, 1 at least")
        return int(max_rows)

    def state(self) -> dict:
        """The presets, the other addresses, the rows of a live relation
        (None when not set) and the default, and the file keeping them, for
        the admin console."""
        from neurolang_apps.utils.llm.config import DEFAULTS as LLM
        from neurolang_apps.utils.sparql_endpoint import DEFAULTS

        return {"addresses": self.addresses,
                "presets": self.presets,
                "description_chars": LLM["ontology"]["description_chars"],
                "max_rows": self.max_rows,
                "default_max_rows": DEFAULTS["max_rows"],
                "saved": str(self.saved)}

    def change(self, addresses, max_rows=None, presets=None) -> None:
        """Allow the endpoints of the presets *presets* (those kept if
        None) and the addresses *addresses* only, a live relation asking
        *max_rows* rows at most; keep them in the file."""
        addresses = self._clean(addresses or ())
        max_rows = self._rows(max_rows)
        if presets is None:
            presets = self.presets
        presets = self._presets(presets)
        with self.lock:
            self.addresses, self.max_rows = addresses, max_rows
            self.presets = presets
            write_json(self.saved, {"addresses": addresses,
                                    "max_rows": max_rows,
                                    "presets": presets})
            self.offer()

    def offer(self) -> None:
        """Give the presets to the page."""
        if self.publish is not None:
            self.publish(self.presets)


def feedback_target() -> tuple:
    """Return where the page's rated answers go (its ``feedback.json``),
    or None."""
    try:
        target = json.loads((PAGE / "feedback.json").read_text())
    except (OSError, ValueError):
        return None
    if not target.get("url"):
        return None
    return target["url"], target.get("doc", "")


def gh(*args) -> str:
    """Return the output of the GitHub CLI run with *args*; stop, telling
    why, if it is not installed or fails."""
    if shutil.which("gh") is None:
        sys.exit("--pr and --run-id need the GitHub CLI, gh "
                 "(https://cli.github.com), logged in: gh auth login")
    result = subprocess.run(["gh", *args], capture_output=True, text=True)
    if result.returncode:
        sys.exit(f"gh {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def latest_run(pr: int, repository: str = REPOSITORY):
    """Return the run and the commit of the latest site uploaded for the
    pull request *pr* that has not expired."""
    found = gh(
        "api", f"repos/{repository}/actions/artifacts"
        f"?name={ARTIFACTS[0]}{pr}&per_page=100",
        "--jq", "[.artifacts[] | select(.expired | not)] | sort_by("
        ".created_at) | last | values | "
        "\"\\(.workflow_run.id) \\(.workflow_run.head_sha)\"",
    )
    if not found:
        sys.exit(
            f"No site of pull request {pr} in {repository}: its "
            "documentation's run has not finished, or its artifact expired "
            f"(see https://github.com/{repository}/pull/{pr}/checks)."
        )
    run, commit = found.split()
    return int(run), commit


def run_artifact(run: int, repository: str = REPOSITORY) -> str:
    """Return the name of the artifact holding the site of the run *run*."""
    names = gh(
        "api", f"repos/{repository}/actions/runs/{run}/artifacts",
        "--jq", ".artifacts[] | select(.expired | not) | .name",
    ).split()
    name = next((n for n in names if n.startswith(ARTIFACTS)), None)
    if name is None:
        sys.exit(f"The run {run} of {repository} has no site: "
                 f"{', '.join(names) or 'no artifacts'}.")
    return name


def download_site(
    site: Path, run: int, name: str, repository: str = REPOSITORY
) -> Path:
    """Download the artifact *name* of the run *run* into *site*, unless it
    is there already, and return the path of the page."""
    if not (site / RUN_FILE).is_file() or \
            (site / RUN_FILE).read_text() != f"{run}":
        shutil.rmtree(site, ignore_errors=True)
        print(f"Downloading the artifact {name} of the run {run} into {site}",
              flush=True)
        gh("run", "download", str(run), "-R", repository, "-n", name,
           "-D", str(site))
        (site / RUN_FILE).write_text(f"{run}")
    page = site / "_static" / "repl" / "index.html"
    if not (site / "_static" / "repl" / "bundle.json").is_file():
        print(f"The run {run} built no bundle for the REPL: its page will "
              "say that it cannot start.", flush=True)
    return page


def fetch_site(args) -> Path:
    """Download the site of the pull request or the run of *args* into a
    directory of its own in the site directory, which becomes
    ``args.site``; return the page."""
    run, name = args.run_id, None
    if run is None:
        run, commit = latest_run(args.pr, args.repo)
        name = f"{ARTIFACTS[0]}{args.pr}"
        print(f"The REPL of pull request {args.pr}, built from {commit} "
              f"(https://github.com/{args.repo}/actions/runs/{run})",
              flush=True)
    else:
        name = run_artifact(run, args.repo)
    args.site = args.site / (
        f"pr-{args.pr}" if args.run_id is None else f"run-{run}"
    )
    return download_site(args.site, run, name, args.repo)
