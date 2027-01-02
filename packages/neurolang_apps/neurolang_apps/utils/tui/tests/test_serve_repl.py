"""Tests for the script serving the REPL in the browser on this machine."""

import base64
import importlib.util
import hashlib
import json
import os
import re
import plistlib
import queue
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
import types
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[6]
SCRIPT = ROOT / "tools" / "serve_repl" / "__init__.py"


@pytest.fixture(autouse=True)
def unconfined():
    """The server confines the statements of the process it runs in
    (NEUROLANG_CONFINE): keep that out of the tests that follow."""
    before = os.environ.pop("NEUROLANG_CONFINE", None)
    yield
    os.environ.pop("NEUROLANG_CONFINE", None)
    if before is not None:
        os.environ["NEUROLANG_CONFINE"] = before


@pytest.fixture(autouse=True)
def not_root(monkeypatch):
    """The server refuses to serve as root, as which the tests may run (in
    a container): those that need root patch this again."""
    monkeypatch.setattr(os, "geteuid", lambda: 1000, raising=False)


def _forget_serve_repl():
    for name in [n for n in sys.modules
                 if n == "serve_repl" or n.startswith("serve_repl.")]:
        del sys.modules[name]


@pytest.fixture
def serve():
    _forget_serve_repl()  # each test has the modules of the package anew
    spec = importlib.util.spec_from_file_location(
        "serve_repl", SCRIPT,
        submodule_search_locations=[str(SCRIPT.parent)])
    module = importlib.util.module_from_spec(spec)
    sys.modules["serve_repl"] = module
    spec.loader.exec_module(module)
    yield module
    _forget_serve_repl()


def test_the_site_has_the_page_and_the_logo(serve, tmp_path):
    page = serve.copy_page(tmp_path)
    assert page == tmp_path / "_static" / "repl" / "index.html"
    assert (tmp_path / "_static" / "repl" / "local_worker.js").is_file()
    assert not (tmp_path / "_static" / "repl" / "worker.js").exists()
    assert any((tmp_path / "_static" / "logo").rglob("*.svg"))


def test_the_local_engines_are_prepared_before_serving(serve, capsys):
    """Each engine is built once, its downloads and tables kept in the
    data directory; one that fails is told, and the others are built."""
    built = []

    def run(name):
        built.append(name)
        return name != "neurostore"

    failed = serve.prepare_engines(
        Path("data"), ["neurosynth", "neurostore", "neurosynth_iit"], run=run,
    )
    assert built == ["neurosynth", "neurostore", "neurosynth_iit"]
    assert failed == ["neurostore"]
    out = capsys.readouterr().out
    assert "neurosynth is ready" in out
    assert "neurostore could not be prepared" in out
    assert serve.parse_args(["--local"]).prepare
    assert not serve.parse_args(["--local", "--no-prepare"]).prepare


def test_the_engines_are_prepared_while_a_session_waits_for_its_own(serve):
    """Preparation prepares in a thread, in order: wait returns once an
    engine is, at once for one it does not prepare; ready is told each;
    close stops the build."""
    import threading

    release = threading.Event()
    told, stopped = [], []

    def run(name):
        if name == "neurostore":
            release.wait(30)
        return name != "broken"

    run.stop = lambda: stopped.append(1)
    preparation = serve.Preparation(
        Path("data"), ["neurosynth", "neurostore", "broken"], run=run,
        ready=told.append,
    ).start()
    assert preparation.wait("neurosynth", 30)
    assert not preparation.wait("neurostore", 0.1)  # still building
    assert preparation.wait("somewhere", 0)  # not one it prepares
    release.set()
    assert preparation.wait("neurostore", 30)
    assert preparation.wait("broken", 30)  # failed: its sessions try
    preparation.thread.join(30)
    assert told == ["neurosynth", "neurostore", "broken"]
    preparation.close()
    assert stopped == [1]


def test_the_engines_of_the_page_are_those_of_the_bundle_script(serve):
    assert serve.bundle_engines()[0] == "neurosynth"
    assert "neurostore" in serve.bundle_engines()
    assert serve.parse_args(["--engine", "neurostore"]).engines == [
        "neurostore"
    ]


def test_files_are_served_uncached(serve, tmp_path):
    (tmp_path / "bundle.json").write_text(json.dumps({"engines": {}}))
    server = serve.make_server(tmp_path, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/bundle.json"
        ) as response:
            assert response.headers["Cache-Control"] == "no-store"
            assert json.load(response) == {"engines": {}}
    finally:
        server.shutdown()
        server.server_close()


def test_scripts_are_served_as_javascript(serve):
    handler = serve.Handler
    assert handler.extensions_map[".js"] == "text/javascript"
    assert handler.extensions_map[".mjs"] == "text/javascript"


class _FakeBackend:
    """A backend of the page that records what it is asked."""

    def __init__(self):
        import queue

        self.listener = queue.Queue()
        self.asked = []

    def listen(self):
        return self.listener

    def forget(self, listener):
        self.asked.append(("forget",))

    def stop(self):
        return False

    def page_key(self):
        return False

    def start(self, engine):
        self.listener.put(json.dumps({"type": "status", "message": "built"}))
        return {"banner": f"<b>{engine}</b>"}

    def submit(self, text):
        if text == "boom":
            raise ValueError("it broke")
        if text == "gone":
            from neurolang_apps.utils.tui.sessions import SessionEnded

            raise SessionEnded("This session ended")
        return {"html": text, "failed": False, "tables": []}

    def set_llm(self, **options):
        self.asked.append(("llm", options))

    def rate(self, verdict, comment=""):
        return {"ok": True, "message": verdict}

    def upload(self, name, data):
        if not name.endswith(".csv"):
            raise ValueError(f"{name!r} is not a CSV")
        self.asked.append(("upload", name, data))
        return {"name": name, "statement": f".load {name}"}

    def download(self, block, kind, value=""):
        from neurolang_apps.utils.tui.web import Download

        return Download("résultat 1.csv", "text/csv", b"a,b\n")


def _post(port, action, body):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/{action}",
        data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(request)


def test_the_local_site_has_the_page_answered_by_this_machine(
    serve, tmp_path
):
    page = serve.prepare_local_site(tmp_path, ["neurosynth"]).page
    bundle = json.loads((page.parent / "bundle.json").read_text())
    assert bundle == {
        "backend": "local", "default": "neurosynth",
        "engines": {"neurosynth": {
            "label": "Neurosynth", "acknowledgements":
            serve.bundle_script().acknowledgements("neurosynth")}},
        # the records of a SPARQL endpoint's load: those of settings.yaml
        "sparql": {key: yaml.safe_load(
            (serve.PAGE / "settings.yaml").read_text())["sparql"][key]
            for key in serve.SPARQL_RECORDS},
    }
    # the page's credits (credits.html) read them
    assert any("Neurosynth: Yarkoni" in text for text in
               bundle["engines"]["neurosynth"]["acknowledgements"])
    assert (page.parent / "local_worker.js").is_file()
    page = serve.prepare_local_site(
        tmp_path, ["neurosynth", "neurosynth_iit"]).page
    bundle = json.loads((page.parent / "bundle.json").read_text())
    assert bundle["default"] == getattr(
        serve.bundle_script(), "DEFAULT_ENGINE", "neurosynth"
    )
    assert (page.parent / "highlight.json").is_file()
    assert serve.parse_args(["--local"]).local  # kept, and does nothing
    # kept too, for the units installed before: accepted, and ignored
    serve.parse_args(["--embeddings", "e", "--downloads", "d"])
    with pytest.raises(SystemExit):
        serve.parse_args(["--res", "2"])  # no abbreviation
    for removed in (["--rebuild"], ["--clear"], ["--run-id", "1"],
                    ["--repo", "a/b"], ["--pr", "7"]):
        with pytest.raises(SystemExit):
            serve.parse_args(removed)


def test_the_local_server_answers_the_worker(serve, tmp_path, monkeypatch):
    backend = _FakeBackend()
    server = serve.make_server(tmp_path, "127.0.0.1", 0, backend)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        events = urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/events"
        )
        with _post(port, "start", {"engine": "neurosynth"}) as response:
            assert json.load(response) == {"banner": "<b>neurosynth</b>"}
        assert events.readline() == (
            b'data: {"type": "status", "message": "built"}\n'
        )
        with _post(port, "submit", {"text": "ans(x) :- r(x)"}) as response:
            assert json.load(response)["html"] == "ans(x) :- r(x)"
        with pytest.raises(urllib.error.HTTPError) as error:
            _post(port, "submit", {"text": "boom"})
        with error.value:  # closed, not left to the collector to warn
            assert error.value.code == 500
            assert json.load(error.value) == {"error": "ValueError: it broke"}
        with pytest.raises(urllib.error.HTTPError) as error:
            _post(port, "submit", {"text": "gone"})
        with error.value:  # the page brings its session back
            assert error.value.code == 409
            assert json.load(error.value) == {"error": "This session ended",
                                              "ended": True}
        with _post(port, "download", {"block": 0, "kind": "csv"}) as response:
            assert response.read() == b"a,b\n"
            assert response.headers["Content-Type"] == "text/csv"
            assert urllib.parse.unquote(
                response.headers["X-File-Name"]
            ) == "résultat 1.csv"
        with _post(port, "llm", {"provider": "anthropic", "key": "k"}):
            pass
        assert ("llm", {"provider": "anthropic", "key": "k"}) in backend.asked
        # An uploaded file comes as it is, of a type no form sends
        def upload(name, data, kind=serve.UPLOAD_TYPE):
            return urllib.request.urlopen(urllib.request.Request(
                f"http://127.0.0.1:{port}/api/upload?name="
                + urllib.parse.quote(name), data=data, method="POST",
                headers={"Content-Type": kind}))

        with upload("my data.csv", b"a\n1\n") as response:
            assert json.load(response)["statement"] == ".load my data.csv"
        assert ("upload", "my data.csv", b"a\n1\n") in backend.asked
        for name, data, kind, code in (
            ("x.txt", b"a", serve.UPLOAD_TYPE, 400),
            ("y.csv", b"a", "text/plain", 403),  # another site's form
            ("z.csv", b"a" * 5, serve.UPLOAD_TYPE, 413),
        ):
            monkeypatch.setattr(serve.handlers, "MOST_UPLOAD_BYTES", 4)
            with pytest.raises(urllib.error.HTTPError) as error:
                upload(name, data, kind)
            with error.value:
                assert error.value.code == code, name
        # The size the server is given (--max-upload-mb) is the one kept.
        backend.uploads = {"most_file": 2}
        with pytest.raises(urllib.error.HTTPError) as error:
            upload("w.csv", b"abc")
        with error.value:
            assert error.value.code == 413
        events.close()
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def certificate(tmp_path):
    """A self-signed certificate of localhost and its key, made by openssl."""
    if shutil.which("openssl") is None:
        pytest.skip("needs openssl")
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
         "-keyout", str(key), "-out", str(cert), "-days", "1",
         "-subj", "/CN=localhost"],
        check=True, capture_output=True,
    )
    return cert, key


def test_https_serves_with_the_certificate_even_with_a_silent_client(
    serve, tmp_path, certificate
):
    cert, key = certificate
    (tmp_path / "bundle.json").write_text(json.dumps({"engines": {}}))
    server = serve.make_server(
        tmp_path, "127.0.0.1", 0, tls=serve.tls_context(cert, key)
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    # A client that connects and says nothing does not stop the others.
    silent = socket.create_connection(("127.0.0.1", port))
    try:
        context = ssl.create_default_context(cafile=str(cert))
        context.check_hostname = False
        with urllib.request.urlopen(
            f"https://127.0.0.1:{port}/bundle.json", context=context,
            timeout=10,
        ) as response:
            assert json.load(response) == {"engines": {}}
    finally:
        silent.close()
        server.shutdown()
        server.server_close()


def test_a_key_in_the_certificate_file_serves(serve, tmp_path, certificate):
    cert, key = certificate
    both = tmp_path / "both.pem"
    both.write_text(cert.read_text() + key.read_text())
    assert serve.tls_context(both)


def _locked(key, path, passphrase="secret"):
    """The key *key* with a passphrase, in *path*."""
    subprocess.run(
        ["openssl", "pkey", "-in", str(key), "-out", str(path), "-aes256",
         "-passout", f"pass:{passphrase}"],
        check=True, capture_output=True,
    )
    return path


def test_a_key_with_a_passphrase_serves_with_it(
    serve, tmp_path, certificate, monkeypatch
):
    cert, key = certificate
    locked = _locked(key, tmp_path / "locked.pem")
    secret = tmp_path / "passphrase"
    secret.write_text("secret\n")
    assert serve.tls_context(cert, locked, secret)
    # that of the secrets (key_password)
    assert serve.tls_context(cert, locked, key_password="secret")
    secret.write_text("wrong\n")
    with pytest.raises(SystemExit, match="passphrase .* is not that one"):
        serve.tls_context(cert, locked, secret)
    # Without a file, a terminal is asked; a service has none.
    monkeypatch.setattr(serve.sys.stdin, "isatty", lambda: False)
    with pytest.raises(SystemExit, match="key-password-file"):
        serve.tls_context(cert, locked)


def test_a_certificate_that_cannot_serve_says_why(
    serve, tmp_path, certificate
):
    cert, key = certificate
    with pytest.raises(SystemExit, match="has no private key.*--key"):
        serve.tls_context(cert)
    other = tmp_path / "other.pem"
    subprocess.run(["openssl", "genrsa", "-out", str(other), "2048"],
                   check=True, capture_output=True)
    with pytest.raises(SystemExit, match="is not that of the certificate"):
        serve.tls_context(cert, other)
    with pytest.raises(SystemExit, match="No such file"):
        serve.tls_context(tmp_path / "none.pem", key)


def test_the_options_of_the_guests_and_the_mail(serve, tmp_path):
    for options in (["--guest-questions", "-1"],
                    ["--notify-email", "admin@example.org"]):
        with pytest.raises(SystemExit):
            serve.parse_args(options)
    args = serve.parse_args([
        "--users", str(tmp_path / "u.yaml"), "--local", "--guests",
        "--guest-questions", "5", "--orcid", str(tmp_path / "o.yaml"),
        "--notify-email", "admin@example.org", "--smtp-host", "smtp.example"])
    command = serve.service_command(args)
    after = dict(zip(command, command[1:]))
    assert after["--guest-questions"] == "5"
    assert after["--notify-email"] == "admin@example.org"
    assert after["--smtp-host"] == "smtp.example"
    assert after["--smtp-port"] == "25"


def test_key_needs_cert(serve):
    with pytest.raises(SystemExit):
        serve.parse_args(["--key", "key.pem"])


def _daemon_args(serve, tmp_path, *more):
    return serve.parse_args([
        "--site", str(tmp_path / "site"), "--port", "8443",
        "--cert", "cert.pem", "--engine", "neurosynth", *more,
    ])


def test_the_service_serves_as_asked_with_absolute_paths(
    serve, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    command = serve.service_command(_daemon_args(
        serve, tmp_path, "--local", "--data-dir", "data",
    ))
    assert command[1:4] == ["-m", "serve_repl", "--no-browser"]
    assert "--daemon" not in command
    after = dict(zip(command, command[1:]))
    assert after["--port"] == "8443"
    assert after["--cert"] == str(tmp_path / "cert.pem")
    assert after["--data-dir"] == str(tmp_path / "data")
    assert after["--engine"] == "neurosynth"
    assert not {"--local", "--downloads", "--embeddings"} & set(command)
    assert "--no-prepare" not in command
    assert "--no-preload-embeddings" not in command
    command = serve.service_command(_daemon_args(
        serve, tmp_path, "--local", "--no-prepare", "--no-preload-embeddings",
    ))
    assert "--no-prepare" in command and "--no-preload-embeddings" in command


def test_the_service_runs_the_python_of_the_virtual_environment(
    serve, tmp_path, monkeypatch
):
    venv = tmp_path / ".venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").touch()
    # The Python the virtual environment links to, without its packages.
    monkeypatch.setattr(serve.sys, "executable", "/usr/bin/python3.12")
    monkeypatch.setattr(serve.sys, "prefix", str(venv))
    monkeypatch.setattr(serve.sys, "base_prefix", "/usr")
    command = serve.service_command(_daemon_args(serve, tmp_path))
    assert command[0] == str(venv / "bin" / "python")


def test_the_service_runs_the_python_asked_for(serve, tmp_path):
    command = serve.service_command(_daemon_args(
        serve, tmp_path, "--daemon", "install",
        "--python", "/opt/py/bin/python",
    ))
    assert command[0] == "/opt/py/bin/python"
    assert "--python" not in command


def test_python_is_that_of_the_service(serve):
    with pytest.raises(SystemExit):
        serve.parse_args(["--python", "/opt/py/bin/python"])


def test_the_service_has_the_path_and_the_virtual_environment(
    serve, tmp_path, monkeypatch
):
    venv = tmp_path / ".venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").touch()
    monkeypatch.setattr(serve.service, "find_uv", lambda: None)
    monkeypatch.setenv("PATH", "/opt/gh/bin:/usr/bin")
    python = str(venv / "bin" / "python")
    unit = serve.systemd_unit([python, "-m", "serve_repl"], tmp_path)
    assert 'Environment="PATH=/opt/gh/bin:/usr/bin"\n' in unit
    assert f'Environment="VIRTUAL_ENV={venv}"\n' in unit
    agent = plistlib.loads(serve.launchd_plist([python], tmp_path))
    assert agent["EnvironmentVariables"] == {
        "PATH": "/opt/gh/bin:/usr/bin", "VIRTUAL_ENV": str(venv),
    }


def test_the_systemd_unit_runs_the_command(serve, tmp_path):
    unit = serve.systemd_unit(["/py", "-m", "serve_repl", "--site",
                               "/a b/100%"], tmp_path)
    assert 'ExecStart="/py" "-m" "serve_repl" "--site" "/a b/100%%"\n' in unit
    assert f"WorkingDirectory={tmp_path}\n" in unit
    assert "WantedBy=default.target" in unit
    # Restarted after a failure, not as fast as systemd stops restarting.
    assert "Restart=on-failure\nRestartSec=5\nOOMPolicy=continue\n" in unit


def test_the_systemd_unit_runs_any_path_as_it_is(serve, tmp_path, monkeypatch):
    """systemd expands $ and % and unescapes \\ in ExecStart, reads quotes
    only around a whole word, and expands % in WorkingDirectory."""
    monkeypatch.setattr(serve.service, "find_uv", lambda: None)
    monkeypatch.setenv("PATH", "/it's/$bin")
    unit = serve.systemd_unit(
        ["/it's/py", "-m", "serve_repl", "--site", 'a "$HOME" \\n %i'],
        tmp_path / "50%",
    )
    assert ('ExecStart="/it\'s/py" "-m" "serve_repl" "--site" '
            '"a \\"$$HOME\\" \\\\n %%i"\n') in unit
    assert f"WorkingDirectory={tmp_path}/50%%\n" in unit
    assert 'Environment="PATH=/it\'s/$bin"\n' in unit


def test_the_launchd_agent_runs_the_command(serve, tmp_path):
    agent = plistlib.loads(serve.launchd_plist(["/py", "-m", "x"], tmp_path))
    assert agent["Label"] == serve.LAUNCHD_LABEL
    assert agent["ProgramArguments"] == ["/py", "-m", "x"]
    assert agent["RunAtLoad"] and agent["WorkingDirectory"] == str(tmp_path)


@pytest.fixture(params=["linux", "darwin"])
def manager(serve, tmp_path, monkeypatch, request):
    """The service manager of a platform, in a HOME of the test, recording
    the verbs it runs (``managed``) and the checks of the service's Python
    (``checked``, failing if ``python``); the verbs of ``fails`` fail as
    many times as they say."""
    state = SimpleNamespace(
        platform=request.param, managed=[], checked=[], fails={}, python=0,
        slept=[], files=[], lacking="", users=[],
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(serve.service, "SYSTEM_UNITS", tmp_path / "system")
    monkeypatch.setattr(serve.sys, "platform", request.param)
    monkeypatch.setattr(serve.shutil, "which", lambda name: name)
    monkeypatch.setattr(serve.time, "sleep", state.slept.append)

    def run(command, check=True, **kwargs):
        if command[1] == "-I":  # the check of the service user's files
            state.files.append((json.loads(command[-1]), kwargs))
            return subprocess.CompletedProcess(command, 0, state.lacking, "")
        if command[1] == "-c":  # the check of the service's Python
            state.checked.append(command[2])
            state.users.append(kwargs.get("user"))
            return subprocess.CompletedProcess(
                command, state.python, "", "ModuleNotFoundError: no rich")
        verb = command[2] if command[1] == "--user" else command[1]
        state.managed.append(verb)
        if state.fails.get(verb) and check:
            state.fails[verb] -= 1
            raise subprocess.CalledProcessError(5, command)

    monkeypatch.setattr(serve.subprocess, "run", run)
    monkeypatch.setattr(serve.cli, "tls_context", lambda *args, **kw: object())
    return state


def test_the_service_is_installed_reinstalled_and_removed(
    serve, tmp_path, manager
):
    path = serve.service_file()
    assert str(path).startswith(str(tmp_path))

    serve.main(["--daemon", "install", "--site", str(tmp_path / "site"),
                "--cert", "cert.pem"])
    assert path.is_file()
    assert "--cert" in path.read_bytes().decode()
    with pytest.raises(SystemExit, match="reinstall"):
        serve.main(["--daemon", "install"])
    serve.main(["--daemon", "reinstall", "--site", str(tmp_path / "site")])
    assert path.is_file()
    assert "--cert" not in path.read_bytes().decode()
    serve.main(["--daemon", "remove"])
    assert not path.exists()
    serve.main(["--daemon", "remove"])  # nothing installed: nothing done
    assert manager.checked == [
        "import serve_repl, neurolang_apps.utils.tui.local_backend"] * 2
    if manager.platform == "linux":
        assert manager.managed == [
            "daemon-reload", "enable", "disable", "daemon-reload",
            "daemon-reload", "enable", "disable", "daemon-reload"]
    else:
        assert manager.managed == [
            "bootstrap", "bootout", "bootstrap", "bootout"]


@pytest.mark.parametrize("how", [
    [], ["--daemon", "install"],
])
def test_it_does_not_serve_as_root(serve, tmp_path, monkeypatch, how):
    monkeypatch.setattr(serve.os, "geteuid", lambda: 0, raising=False)
    with pytest.raises(SystemExit, match="does not serve as root"):
        serve.main([*how, "--site", str(tmp_path / "site")])


def test_the_options_of_a_server_of_root_are_refused(serve, tmp_path,
                                                     monkeypatch):
    """Those the updated server's start reads (``STARTS``) too; what serves
    nothing is not refused."""
    monkeypatch.setattr(serve.os, "geteuid", lambda: 0, raising=False)
    for argv in ([], ["--daemon", "install"], ["--daemon", "reinstall"]):
        with pytest.raises(SystemExit, match="does not serve as root"):
            serve.parse_args(argv)
    users = ["--users", str(tmp_path / "users.yaml")]
    for argv in (["--allow-root"], ["--hash-password"],
                 ["--daemon", "remove"], ["--daemon", "status"],
                 [*users, "--list-users"], [*users, "--add-user", "ann"]):
        serve.parse_args(argv)
    if sys.platform != "darwin":
        serve.parse_args(["--daemon", "install", "--service-user", "repl"])


def test_a_service_of_root_allowed_to_be_keeps_saying_so(serve, tmp_path):
    config = tmp_path / "server.yaml"
    config.write_text("port: 8000\n")
    for options in ([], ["--config", str(config)]):
        command = serve.service_command(serve.parse_args(
            ["--daemon", "install", "--allow-root", *options]))
        assert "--allow-root" in command


def _fake_user(monkeypatch, home, uid=1000):
    """Make every user name that of one of home *home*."""
    pwd = pytest.importorskip("pwd")
    monkeypatch.setattr(pwd, "getpwnam", lambda name: SimpleNamespace(
        pw_name=name, pw_uid=uid, pw_gid=1001, pw_dir=str(home)))
    monkeypatch.setattr(
        os, "getgrouplist", lambda name, gid: [gid, 1002], raising=False)


def test_a_service_of_the_system_runs_as_its_user(
    serve, tmp_path, manager, monkeypatch
):
    """As root, ``--service-user`` installs a unit of the system running as
    that user, who may bind 443 and nothing more; a reinstall replaces
    root's own service of its user manager."""
    if manager.platform != "linux":
        with pytest.raises(SystemExit):
            serve.main(["--daemon", "install", "--service-user", "repl"])
        return
    monkeypatch.setattr(serve.os, "geteuid", lambda: 0)
    _fake_user(monkeypatch, tmp_path)
    serve.main(["--daemon", "install", "--allow-root",
                "--site", str(tmp_path / "site")])
    users = tmp_path / "users.yaml"
    users.write_text(f"ann: {{password: '{serve.hash_password('a')}'}}\n")
    serve.main(["--daemon", "reinstall", "--local", "--users", str(users),
                "--port", "443", "--service-user", "repl"])
    assert not serve.service_file().exists()  # root's own: removed
    unit = serve.service_file(system=True).read_text()
    for line in ("User=repl", "AmbientCapabilities=CAP_NET_BIND_SERVICE",
                 "CapabilityBoundingSet=CAP_NET_BIND_SERVICE",
                 "NoNewPrivileges=yes", "WantedBy=multi-user.target"):
        assert line + "\n" in unit
    assert manager.users[-1] == "repl"  # its Python, run as the user
    [(paths, options)] = manager.files
    assert options["user"] == "repl"
    assert options["group"] == 1001
    assert options["extra_groups"] == [1001, 1002]
    assert [str(Path.cwd()), "r"] in paths
    # the default site is the user's, not the installer's
    assert str(tmp_path / ".cache/neurolang/repl-site") in unit
    assert [str(users), "r"] in paths
    assert [str(tmp_path), "w"] in paths  # the users file is rewritten
    assert manager.managed[-2:] == ["daemon-reload", "enable"]
    # neither replaced by a service of root's, nor removed by another
    with pytest.raises(SystemExit, match="--service-user"):
        serve.main(["--daemon", "reinstall"])
    monkeypatch.setattr(serve.os, "geteuid", lambda: 1000)
    for action in ("remove", "reinstall"):
        with pytest.raises(SystemExit, match="as root"):
            serve.main(["--daemon", action])
    assert serve.service_file(system=True).read_text() == unit
    monkeypatch.setattr(serve.os, "geteuid", lambda: 0)
    serve.main(["--daemon", "remove"])
    assert not serve.service_file(system=True).exists()


def test_a_service_user_lacking_a_file_is_told(
    serve, tmp_path, manager, monkeypatch
):
    if manager.platform != "linux":
        return
    monkeypatch.setattr(serve.os, "geteuid", lambda: 0)
    _fake_user(monkeypatch, tmp_path)
    manager.lacking = "/etc/key.pem (read)\n"
    with pytest.raises(SystemExit, match="repl cannot: /etc/key.pem"):
        serve.main(["--daemon", "install", "--service-user", "repl"])
    assert not serve.service_file(system=True).exists()


def test_the_service_user_is_not_root(
    serve, tmp_path, manager, monkeypatch
):
    if manager.platform != "linux":
        return
    monkeypatch.setattr(serve.os, "geteuid", lambda: 0)
    _fake_user(monkeypatch, tmp_path, uid=0)
    with pytest.raises(SystemExit, match="is root"):
        serve.main(["--daemon", "install", "--service-user", "toor"])
    assert not serve.service_file(system=True).exists()


def test_an_existing_database_is_written_by_the_service_user(
    serve, tmp_path
):
    db = tmp_path / "feedback.db"
    args = serve.parse_args(["--feedback-db", str(db)])
    assert (db, "w") not in serve.service_paths(args)
    db.touch()
    assert (db, "w") in serve.service_paths(args)


def test_the_service_user_is_that_of_an_install_as_root(
    serve, manager, monkeypatch
):
    with pytest.raises(SystemExit):
        serve.parse_args(["--service-user", "repl"])
    with pytest.raises(SystemExit):
        serve.parse_args(["--daemon", "remove", "--service-user", "repl"])
    if manager.platform == "linux":
        monkeypatch.setattr(serve.os, "geteuid", lambda: 1000)
        with pytest.raises(SystemExit, match="as root"):
            serve.main(["--daemon", "install", "--service-user", "repl"])


def test_a_reinstall_that_cannot_serve_keeps_the_service_installed(
    serve, tmp_path, manager
):
    serve.main(["--daemon", "install", "--site", str(tmp_path / "site")])
    path, managed = serve.service_file(), list(manager.managed)
    installed = path.read_bytes()
    manager.python = 1  # the Python of the service cannot serve
    with pytest.raises(SystemExit, match="cannot serve"):
        serve.main(["--daemon", "reinstall", "--local"])
    manager.python = 0
    assert path.read_bytes() == installed
    assert manager.managed == managed  # not stopped


def test_a_failing_service_manager_leaves_no_service(serve, manager):
    manager.fails = {"bootstrap": 99, "enable": 99}
    with pytest.raises(SystemExit, match="failed .*not installed"):
        serve.main(["--daemon", "install", "--local"])
    assert not serve.service_file().exists()
    if manager.platform == "linux":
        assert manager.managed == [
            "daemon-reload", "enable", "disable", "daemon-reload"]
    else:  # tried for 5 seconds
        assert manager.managed == ["bootstrap"] * 10 + ["bootout"]
        assert sum(manager.slept) == pytest.approx(4.5)
    manager.fails = {}
    serve.main(["--daemon", "install", "--local"])  # it can be installed


def test_a_bootstrap_waits_for_the_bootout_of_a_reinstall(serve, manager):
    manager.fails = {"bootstrap": 2}
    serve.main(["--daemon", "install", "--local"])
    assert serve.service_file().is_file()
    if manager.platform == "darwin":
        assert manager.managed == ["bootstrap"] * 3
        assert manager.slept == [0.5, 0.5]


def test_a_machine_without_service_manager_is_told_before_anything(
    serve, manager, monkeypatch
):
    monkeypatch.setattr(serve.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="this machine lacks"):
        serve.main(["--daemon", "install", "--local"])
    assert not serve.service_file().exists()
    assert manager.checked == manager.managed == []


def test_remove_needs_no_other_option(serve, manager, monkeypatch, tmp_path):
    serve.main(["--daemon", "install", "--local"])
    monkeypatch.setattr(serve.cli, "tls_context", pytest.fail)
    serve.main(["--daemon", "remove", "--cert", "none.pem",
                "--password-file", str(tmp_path / "none")])
    assert not serve.service_file().exists()


def test_a_service_python_lacking_the_extras_is_told(
    serve, tmp_path, monkeypatch
):
    monkeypatch.setattr(serve.subprocess, "run", lambda command, **kw: (
        subprocess.CompletedProcess(
            command, 1, "", "ModuleNotFoundError: No module named 'rich'")))
    with pytest.raises(SystemExit, match="--extra tui") as stop:
        serve.check_service_python(["/venv/bin/python", "-m", "x"])
    assert "No module named 'rich'" in str(stop.value)


def _basic(password, user="anyone"):
    token = base64.b64encode(f"{user}:{password}".encode()).decode()
    return {"Authorization": f"Basic {token}"}


def _status(port, path, headers=None, method="GET", body=None):
    headers = dict(headers or {})
    if body is not None:  # as the page posts
        headers.setdefault("Content-Type", "application/json")
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", method=method,
        headers={"Content-Type": "application/json", **(headers or {})},
        data=None if body is None else json.dumps(body).encode(),
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            if path == "/api/events":  # a stream: its first event will do
                response.readline()
            else:
                response.read()
            return response.status
    except urllib.error.HTTPError as error:
        with error:
            return error.code


@pytest.mark.parametrize("password", ["s3cret", "mot de passe é"])
def test_every_request_needs_the_password(serve, tmp_path, password):
    (tmp_path / "bundle.json").write_text("{}")
    backend = _FakeBackend()
    backend.listener.put(json.dumps({"type": "status", "message": "hi"}))
    server = serve.make_server(tmp_path, "127.0.0.1", 0, backend,
                               password=password)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    requests = [
        ("/bundle.json", "GET", None), ("/bundle.json", "HEAD", None),
        ("/api/start", "POST", {"engine": "neurosynth"}),
        ("/api/events", "GET", None),
    ]
    try:
        for path, method, body in requests:
            for wrong in ({}, _basic("wrong"), {"Authorization": "Basic !!"},
                          {"Authorization": "Bearer x"}):
                assert _status(port, path, wrong, method, body) == 401, path
            assert _status(port, path, _basic(password), method, body) == 200
    finally:
        server.shutdown()
        server.server_close()


def test_the_main_page_leads_to_the_repl_unless_the_site_has_one(
    serve, tmp_path
):
    page = serve.prepare_local_site(tmp_path, ["neurosynth"]).page
    serve.write_index(tmp_path, page)
    assert 'url=_static/repl/index.html"' in (
        tmp_path / "index.html").read_text()
    (tmp_path / "index.html").write_text("the documentation")
    serve.write_index(tmp_path, page)
    assert (tmp_path / "index.html").read_text() == "the documentation"


def test_a_password_in_clear_and_a_key_for_all_are_refused(serve):
    with pytest.raises(SystemExit):  # over the network without TLS
        serve.parse_args(["--host", "0.0.0.0", "--password-file", "p"])
    assert serve.parse_args(["--password-file", "p"]).password_file
    with pytest.raises(SystemExit):  # a key without a password
        serve.parse_args(["--local", "--env-file", "e"])
    assert serve.parse_args(["--password-file", "p", "--env-file", "e"])


def test_the_env_file_gives_the_assistant_its_key(
    serve, tmp_path, monkeypatch
):
    config = tmp_path / "llm.yaml"
    config.write_text(
        "default_provider: test\nproviders:\n  test:\n    api: openai\n"
        "    base_url: http://localhost\n    api_key_env: TEST_LLM_KEY\n"
        "    model: m\n"
    )
    env = tmp_path / "env"
    env.write_text(f"# the key\nexport TEST_LLM_KEY='k-1'\n"
                   f"NEUROLANG_LLM_CONFIG={config}\n")
    monkeypatch.delenv("TEST_LLM_KEY", raising=False)
    monkeypatch.delenv("NEUROLANG_LLM_CONFIG", raising=False)
    assert serve.read_env_file(env) == {
        "TEST_LLM_KEY": "k-1", "NEUROLANG_LLM_CONFIG": str(config),
    }
    monkeypatch.setattr(serve.os, "environ", {
        **serve.os.environ, **serve.read_env_file(env)})
    assert serve.default_assistant() == "test (m)"
    monkeypatch.setattr(serve.os, "environ", {
        "NEUROLANG_LLM_CONFIG": str(config)})
    with pytest.raises(SystemExit, match="TEST_LLM_KEY"):
        serve.default_assistant()


def test_the_secrets_stay_in_their_files(serve, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "password").write_text("s3cret\n")
    (tmp_path / "env").write_text("TEST_LLM_KEY=k-1\n")
    command = serve.service_command(serve.parse_args([
        "--local", "--password-file", "password", "--env-file", "env",
        "--daemon", "install",
    ]))
    after = dict(zip(command, command[1:]))
    assert after["--password-file"] == str(tmp_path / "password")
    assert after["--env-file"] == str(tmp_path / "env")
    unit = serve.systemd_unit(command, tmp_path)
    assert "s3cret" not in unit and "k-1" not in unit


@contextmanager
def _serving(server):
    """The port of *server*, serving in a thread until the end."""
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


def _raw(port, request: bytes) -> tuple:
    """Send *request* as it is; return the status and the body answered."""
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(request)
        answer = b""
        while chunk := sock.recv(65536):
            answer += chunk
    head, _, body = answer.partition(b"\r\n\r\n")
    return int(head.split()[1]), body


def test_a_silent_connection_is_closed(serve, tmp_path, monkeypatch):
    monkeypatch.setattr(serve.Handler, "timeout", 0.5)
    with _serving(serve.make_server(tmp_path, "127.0.0.1", 0)) as port:
        with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            assert s.recv(1) == b""  # closed by the server


def test_a_silent_or_plain_http_client_of_https_is_closed_and_logged(
    serve, tmp_path, certificate, monkeypatch, capsys
):
    monkeypatch.setattr(serve.Handler, "timeout", 0.5)
    tls = serve.tls_context(*certificate)
    with _serving(serve.make_server(tmp_path, "127.0.0.1", 0, tls=tls)) \
            as port:
        with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            assert s.recv(1) == b""  # its handshake timed out
        with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            s.sendall(b"GET / HTTP/1.0\r\nHost: localhost\r\n\r\n")
            try:
                s.recv(1024)
            except ConnectionError:  # reset by the server
                pass
        time.sleep(0.2)
    err = capsys.readouterr().err
    assert "SSLError" in err and "Traceback" not in err


def test_the_stream_of_events_outlives_the_timeout(
    serve, tmp_path, monkeypatch
):
    monkeypatch.setattr(serve.Handler, "timeout", 0.3)
    monkeypatch.setattr(serve.LocalHandler, "KEEPALIVE_SECONDS", 0.1)
    server = serve.make_server(tmp_path, "127.0.0.1", 0, _FakeBackend())
    with _serving(server) as port:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/events", timeout=10
        ) as events:
            start = time.monotonic()
            while time.monotonic() - start < 1.0:
                assert events.readline() in (b": alive\n", b"\n")


@pytest.mark.parametrize("headers, body, status, error", [
    ("Content-Length: abc", b"", 400, "is not a length"),
    ("Content-Length: -1", b"", 400, "is not a length"),
    ("Content-Length: 2000000", b"", 413, "over 1048576 bytes"),
    ("Content-Length: 10", b"{}", 400, "shorter than its Content-Length"),
    ("Content-Length: 3", b"[1]", 400, "not a JSON object"),
    ("Content-Length: 4", b"{bad", 400, "Expecting property name"),
    ("Transfer-Encoding: chunked", b"0\r\n\r\n", 400, "Content-Length"),
    ("Content-Length: 1000000", b"[" * 500000 + b"]" * 500000, 400,
     "nests too deep"),
])
def test_a_body_that_is_not_a_json_object_is_refused(
    serve, tmp_path, monkeypatch, capsys, headers, body, status, error
):
    monkeypatch.setattr(serve.Handler, "timeout", 0.5)
    server = serve.make_server(tmp_path, "127.0.0.1", 0, _FakeBackend())
    with _serving(server) as port:
        answered, text = _raw(port, (
            "POST /api/submit HTTP/1.1\r\nHost: localhost\r\n"
            "Content-Type: application/json\r\n"
            f"Connection: close\r\n{headers}\r\n\r\n"
        ).encode() + body)
        assert answered == status
        assert error in json.loads(text)["error"]
        # A request without a body has an empty one.
        assert _raw(port, b"POST /api/stop HTTP/1.0\r\nHost: localhost\r\n"
                    b"Content-Type: application/json\r\n\r\n"
                    ) == (200, b'{"stopped": false}')
    assert "Traceback" not in capsys.readouterr().err


def test_without_password_only_the_names_of_the_server_are_answered(
    serve, tmp_path
):
    """A page of another site, whose name it made lead to 127.0.0.1 (DNS
    rebinding), sends its own name as the host."""
    (tmp_path / "bundle.json").write_text("{}")
    server = serve.make_server(tmp_path, "127.0.0.1", 0, _FakeBackend(),
                               names=["Repl.Lab.org"])
    with _serving(server) as port:
        for host in ("localhost", f"localhost:{port}", f"127.0.0.1:{port}",
                     f"[::1]:{port}", "repl.lab.org"):
            assert _raw(port, f"GET /bundle.json HTTP/1.0\r\nHost: {host}"
                        "\r\n\r\n".encode())[0] == 200, host
        for host in ("evil.example", "evil.example:80", "[::1", ""):
            status, body = _raw(port, (
                "POST /api/submit HTTP/1.0\r\nContent-Length: 2\r\n"
                f"Host: {host}\r\n\r\n{{}}").encode())
            assert status == 403, host
        assert b"--server-name evil.example" in _raw(
            port, b"GET / HTTP/1.0\r\nHost: evil.example\r\n\r\n")[1]
        assert _raw(port, b"GET /bundle.json HTTP/1.0\r\n\r\n")[0] == 403
    # With a password, the host is not looked at.
    server = serve.make_server(tmp_path, "127.0.0.1", 0, password="pw")
    with _serving(server) as port:
        token = base64.b64encode(b"a:pw").decode()
        assert _raw(port, (
            "GET /bundle.json HTTP/1.0\r\nHost: evil.example\r\n"
            f"Authorization: Basic {token}\r\n\r\n").encode())[0] == 200


def test_the_service_answers_the_server_names(serve, tmp_path):
    command = serve.service_command(_daemon_args(
        serve, tmp_path, "--host", "0.0.0.0", "--server-name", "a.org",
        "--server-name", "b.org",
    ))
    assert " ".join(command).count("--server-name") == 2
    assert command[command.index("--server-name") + 1] == "a.org"


def test_a_passphrase_with_spaces_is_kept_as_it_is(
    serve, tmp_path, certificate
):
    cert, key = certificate
    locked = _locked(key, tmp_path / "locked.pem", " sec ret ")
    secret = tmp_path / "passphrase"
    secret.write_text(" sec ret \r\nnext line\n")
    assert serve.read_password(secret) == " sec ret "
    assert serve.tls_context(cert, locked, secret)


def test_a_missing_file_is_told(serve, tmp_path, certificate):
    missing = tmp_path / "none"
    with pytest.raises(SystemExit, match="none cannot be read: No such file"):
        serve.read_password(missing)
    with pytest.raises(SystemExit, match="none cannot be read"):
        serve.read_env_file(missing)
    cert, key = certificate
    with pytest.raises(SystemExit, match="none cannot be read"):
        serve.tls_context(cert, _locked(key, tmp_path / "locked.pem"),
                          missing)


def test_a_comment_after_a_value_is_left_out(serve, tmp_path):
    env = tmp_path / "env"
    env.write_text("A=1 # the first\nB='x # y' # z\nC=a#b\nD=\"q\"\n")
    assert serve.read_env_file(env) == {
        "A": "1", "B": "x # y", "C": "a#b", "D": "q",
    }


def test_the_python_of_the_service_may_be_a_name_in_the_path(
    serve, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(serve.shutil, "which", lambda name: f"/opt/{name}")
    command = serve.service_command(_daemon_args(
        serve, tmp_path, "--daemon", "install", "--python", "python3"))
    assert command[0] == "/opt/python3"
    command = serve.service_command(_daemon_args(
        serve, tmp_path, "--daemon", "install", "--python", "./bin/py"))
    assert command[0] == str(tmp_path / "bin" / "py")
    monkeypatch.setattr(serve.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="python3: no such program"):
        serve.service_command(_daemon_args(
            serve, tmp_path, "--daemon", "install", "--python", "python3"))


@pytest.mark.parametrize("password", [None, "pw"])
def test_a_post_of_another_site_is_refused(serve, tmp_path, password):
    """A form of another site can POST text/plain whose body is JSON; a
    script of another site sends its Origin."""
    backend = _FakeBackend()
    server = serve.make_server(tmp_path, "127.0.0.1", 0, backend,
                               password=password)
    login = _basic(password) if password else {}
    form = b'{"text":"evil","x":"="}'
    with _serving(server) as port:
        page = f"http://127.0.0.1:{port}"
        for headers in (
            {"Content-Type": "text/plain"},
            {"Content-Type": "application/x-www-form-urlencoded"},
            {"Content-Type": "multipart/form-data; boundary=x"},
            {"Origin": "https://evil.example"},
            {"Origin": "null"},
        ):
            request = urllib.request.Request(
                f"{page}/api/submit", data=form, method="POST",
                headers={"Content-Type": "application/json", **login,
                         **headers},
            )
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(request, timeout=10)
            error.value.close()
            assert error.value.code == 403, headers
        assert backend.asked == []
        # The page's own requests: JSON, from its origin or none said.
        for origin in ({}, {"Origin": page}):
            request = urllib.request.Request(
                f"{page}/api/submit", data=b'{"text":"ok"}', method="POST",
                headers={"Content-Type": "application/json; charset=utf-8",
                         **login, **origin},
            )
            with urllib.request.urlopen(request, timeout=10) as response:
                assert json.load(response)["html"] == "ok"


def test_a_password_hash_checks_its_password_only(serve):
    stored = serve.hash_password("s3cret é")
    assert stored.startswith("scrypt$") and "s3cret" not in stored
    users = {"ann": {"password": stored}}
    assert serve.check_password(users, "ann", "s3cret é".encode())
    assert serve.check_password(users, "ann", "s3cret é".encode())  # cached
    assert not serve.check_password(users, "ann", b"wrong")
    assert not serve.check_password(users, "bob", "s3cret é".encode())
    assert not serve._verify("scrypt$bad", b"x")


def test_the_users_file_is_read_and_checked(serve, tmp_path):
    path = tmp_path / "users.yaml"
    path.write_text(
        f"ann:\n  password: {serve.hash_password('a')}\n"
        "  env:\n    TEST_LLM_KEY: k-1\n"
        f"bob:\n  password: {serve.hash_password('b')}\n"
    )
    users = serve.read_users(path)
    assert users["ann"]["env"] == {"TEST_LLM_KEY": "k-1"}
    assert users["bob"]["env"] == {}
    path.write_text("ann:\n  password: a\n")  # not a hash
    with pytest.raises(SystemExit, match="add-user"):
        serve.read_users(path)


def _users(serve, tmp_path, **users):
    """The users file of *users*, name=(password, groups), as the server
    reads it."""
    path = tmp_path / "users.yaml"
    path.write_text("".join(
        f"{name}:\n  password: {serve.hash_password(password)}\n"
        f"  groups: [{', '.join(groups)}]\n"
        for name, (password, groups) in users.items()
    ))
    return serve.Users(path)


class _FakeSessions:
    """Sessions that record the user and the tab of each request."""

    def __init__(self):
        self.asked = []
        self.prebuilds, self.built = True, []

    def prebuild(self, engines):
        self.built.append(list(engines))

    def session(self, user, tab):
        self.asked.append((user, tab))
        return _FakeBackend()


def test_each_user_and_tab_has_its_session(serve, tmp_path):
    (tmp_path / "bundle.json").write_text("{}")
    sessions = _FakeSessions()
    users = _users(serve, tmp_path, ann=("annannann", []),
                   bob=("bobbobbob", []))
    server = serve.make_server(tmp_path, "127.0.0.1", 0, sessions,
                               users=users)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        start = ("/api/start?session=t1", "POST", {"engine": "neurosynth"})
        assert _status(port, *start[:1], _basic("ann", "ann"), *start[1:]) \
            == 401
        assert _status(port, start[0], _basic("annannann", "ann"),
                       *start[1:]) == 200
        assert _status(port, "/api/submit?session=t2", _basic("bobbobbob",
                       "bob"), "POST", {"text": "x"}) == 200
        assert _status(port, "/api/submit", _basic("bobbobbob", "bob"),
                       "POST", {"text": "x"}) == 200
        assert _status(port, "/bundle.json", _basic("annannann", "bob")) \
            == 401
    finally:
        server.shutdown()
        server.server_close()
    assert sessions.asked == [("ann", "t1"), ("bob", "t2"),
                              ("bob", "default")]


def test_users_options(serve, tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        serve.parse_args(["--users", "u", "--password-file", "p"])
    with pytest.raises(SystemExit):  # in clear over the network
        serve.parse_args(["--users", "u", "--host", "0.0.0.0"])
    assert serve.parse_args(["--local", "--users", "u", "--env-file", "e"])
    monkeypatch.chdir(tmp_path)
    command = serve.service_command(serve.parse_args([
        "--local", "--users", "users.yaml", "--max-sessions", "3",
        "--idle-minutes", "30", "--max-running", "2", "--daemon", "install",
    ]))
    after = dict(zip(command, command[1:]))
    assert (after["--max-running"], after["--query-minutes"]) == ("2",
                                                                  "60.0")
    assert after["--users"] == str(tmp_path / "users.yaml")
    assert (after["--max-sessions"], after["--idle-minutes"]) == ("3", "30.0")


def test_hash_password_prints_a_hash(serve, monkeypatch, capsys):
    monkeypatch.setattr(serve.getpass, "getpass", lambda prompt: "s3cret")
    serve.main(["--hash-password"])
    stored = capsys.readouterr().out.strip()
    assert serve._verify(stored, b"s3cret")


def test_an_unknown_user_is_checked_as_long_as_a_user(serve, monkeypatch):
    users = {"ann": {"password": serve.hash_password("a")}}
    verified = []
    verify = serve._verify
    monkeypatch.setattr(serve.accounts, "_verify", lambda stored, password: (
        verified.append(stored), verify(stored, password))[1])
    assert not serve.check_password(users, "nobody", b"a")
    assert not serve.check_password(users, "nobody", b"a")
    assert len(verified) == 2 and verified[0].startswith("scrypt$")
    assert verified[0] != users["ann"]["password"]


def test_the_sessions_options_are_checked(serve):
    for options in (["--max-sessions", "0"], ["--idle-minutes", "0"],
                    ["--idle-minutes", "-1"], ["--max-running", "0"],
                    ["--query-minutes", "-1"], ["--max-guest-sessions", "0"],
                    ["--max-all-guest-sessions", "0"]):
        with pytest.raises(SystemExit):
            serve.parse_args(["--local", "--users", "u", *options])


def test_a_user_whose_variables_give_no_key_is_told(
    serve, tmp_path, monkeypatch, capsys
):
    config = tmp_path / "llm.yaml"
    config.write_text(
        "default_provider: test\nproviders:\n  test:\n    api: openai\n"
        "    base_url: http://localhost\n    api_key_env: TEST_LLM_KEY\n"
        "    model: m\n"
    )
    monkeypatch.setenv("NEUROLANG_LLM_CONFIG", str(config))
    monkeypatch.delenv("TEST_LLM_KEY", raising=False)
    users = _users(serve, tmp_path, ann=("a", ["admin"]), bob=("b", []),
                   carl=("c", []))
    users.change("ann", env={"TEST_LLM_KEY": "k"})
    users.change("bob", env={"MY_VAR": "x"})
    assistants = serve.users_assistants(users)
    assert assistants == {"ann": "test (m)", "bob": None, "carl": None}
    assert "The variables of bob" in capsys.readouterr().err


@pytest.fixture
def console(serve, tmp_path):
    """A server whose users are the admin ann and bob, with the console."""
    (tmp_path / "bundle.json").write_text("{}")
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]),
                   bob=("bob-pw", ["lab"]))
    server = serve.make_server(tmp_path, "127.0.0.1", 0, users=users)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], users
    server.shutdown()
    server.server_close()


def _json_of(port, path, user, password, body=None):
    headers = _basic(password, user)
    if body is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", headers=headers,
        data=None if body is None else json.dumps(body).encode(),
        method="GET" if body is None else "POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def test_the_console_is_the_admins(console):
    port, _ = console
    for path in ("/admin", "/admin/api/state"):
        assert _status(port, path) == 401
        assert _status(port, path, _basic("bob-pw", "bob")) == 403
        assert _status(port, path, _basic("ann-pw", "ann")) == 200
    assert _status(port, "/admin/api/user", _basic("bob-pw", "bob"), "POST",
                   {"name": "eve", "password": "x", "create": True}) == 403
    state = _json_of(port, "/admin/api/state", "ann", "ann-pw")
    assert state["me"] == "ann"
    assert [(u["name"], u["groups"]) for u in state["users"]] == [
        ("ann", ["admin"]), ("bob", ["lab"])]
    assert "password" not in json.dumps(state)


def test_the_console_shows_and_erases_the_uploads(serve, tmp_path):
    """The uploads of the sessions (--uploads-dir) in the admin console:
    the state lists them, and an admin erases them."""
    (tmp_path / "bundle.json").write_text("{}")
    sessions = _FakeSessions()
    sessions.info = lambda: []
    sessions.uploads_info = lambda: {"directory": "/up", "folders": []}
    erased = []
    sessions.erase_uploads = lambda start=None, name=None: (
        erased.append((start, name)) or 2)
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]),
                   bob=("bob-pw", ["lab"]))
    server = serve.make_server(tmp_path, "127.0.0.1", 0, sessions,
                               users=users)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        state = _json_of(port, "/admin/api/state", "ann", "ann-pw")
        assert state["uploads"] == {"directory": "/up", "folders": []}
        body = {"start": "4", "name": "a.csv"}
        assert _status(port, "/admin/api/erase-uploads",
                       _basic("bob-pw", "bob"), "POST", body) == 403
        assert _json_of(port, "/admin/api/erase-uploads", "ann", "ann-pw",
                        body) == {"erased": 2}
        _json_of(port, "/admin/api/erase-uploads", "ann", "ann-pw", {})
        assert erased == [("4", "a.csv"), (None, None)]
    finally:
        server.shutdown()
        server.server_close()


def test_another_sites_post_is_refused(console):
    port, _ = console
    form = {**_basic("ann-pw", "ann"), "Content-Type": "text/plain"}
    body = {"name": "eve", "password": "eve-password", "create": True}
    assert _status(port, "/admin/api/user", form, "POST", body) == 403
    elsewhere = {**_basic("ann-pw", "ann"), "Origin": "https://evil.test"}
    assert _status(port, "/admin/api/user", elsewhere, "POST", body) == 403
    here = {**_basic("ann-pw", "ann"), "Origin": f"http://127.0.0.1:{port}"}
    assert _status(port, "/admin/api/user", here, "POST", body) == 200


def test_the_console_adds_changes_and_removes_users(console):
    port, users = console
    _json_of(port, "/admin/api/user", "ann", "ann-pw",
             {"name": "eve", "password": "eve-password", "groups": ["lab"],
              "create": True})
    assert _status(port, "/bundle.json", _basic("eve-password", "eve")) == 200
    assert oct(users.path.stat().st_mode & 0o777) == "0o600"
    _json_of(port, "/admin/api/user", "ann", "ann-pw",
             {"name": "eve", "env": {"TEST_LLM_KEY": "k-9"}})
    assert users.identity("eve") == ({"TEST_LLM_KEY": "k-9"}, "lab")
    state = _json_of(port, "/admin/api/state", "ann", "ann-pw")
    eve = next(u for u in state["users"] if u["name"] == "eve")
    assert eve["variables"] == ["TEST_LLM_KEY"]
    assert "k-9" not in json.dumps(state)
    _json_of(port, "/admin/api/remove-user", "ann", "ann-pw",
             {"name": "eve"})
    assert _status(port, "/bundle.json", _basic("eve-password", "eve")) == 401


def test_the_users_keep_an_admin(serve, tmp_path):
    users = _users(serve, tmp_path, ann=("a", ["admin"]), bob=("b", []))
    with pytest.raises(ValueError, match="admin"):
        users.remove("ann")
    with pytest.raises(ValueError, match="admin"):
        users.change("ann", groups=["lab"])
    users.change("bob", groups=["admin"])
    users.remove("ann")
    assert users.is_admin("bob") and not users.check("ann", b"a")


def _commit(repo, name):
    (repo / name).write_text(name)
    for command in (["add", name], ["commit", "-qm", name]):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t",
                        *command], cwd=repo, check=True)


@pytest.fixture
def checkout(serve, tmp_path, monkeypatch):
    """A checkout on master, of an origin, the server's. Of the update, the
    syncs of uv and the checks of the server's start do not run: *steps*
    tells them, and whether the checkout had the commit two; the step in
    *fail* fails once the checkout has it."""
    origin, clone = tmp_path / "origin", tmp_path / "clone"
    subprocess.run(["git", "init", "-q", origin], check=True)
    subprocess.run(["git", "symbolic-ref", "HEAD", "refs/heads/master"],
                   cwd=origin, check=True)
    _commit(origin, "one")
    subprocess.run(["git", "clone", "-q", origin, clone], check=True)
    monkeypatch.setattr(serve.service, "CHECKOUT", clone)
    monkeypatch.setattr(serve.handlers, "CHECKOUT", clone)
    monkeypatch.setattr(serve.shutil, "which", lambda name: "/bin/" + name)
    monkeypatch.setattr(serve.service, "installed_extras",
                        lambda: ["apps", "llm"])
    state = SimpleNamespace(origin=origin, clone=clone, steps=[],
                            commands=[], fail=None)
    run = serve._run

    def _run(command, env=None, label=None):
        if command[0] not in ("/bin/uv", sys.executable):
            return run(command, env, label)
        step = "sync" if command[0] == "/bin/uv" else "start"
        two = (clone / "two").exists()
        state.steps.append((step, two))
        state.commands.append(command)
        if step == state.fail and two:
            raise ValueError(f"{step} failed")
        return ""

    monkeypatch.setattr(serve.service, "_run", _run)
    return state


def test_the_update_brings_the_checkout_to_master_if_it_moved(
    serve, checkout
):
    assert serve.update_check()["new"] == []
    assert serve.update()["new"] == [] and checkout.steps == []
    _commit(checkout.origin, "two")
    check = serve.update_check()
    assert check["upstream"] == "origin/master"
    assert [c.split(" ", 1)[1] for c in check["new"]] == ["two"]
    assert check["head"].endswith(" one") and not check["changed"]
    assert serve.update()["new"] == check["new"]
    assert (checkout.clone / "two").is_file()
    assert checkout.steps == [("sync", True), ("start", True)]
    assert checkout.commands[0] == ["/bin/uv", "sync", "--frozen",
                                    "--inexact", "--extra=apps",
                                    "--extra=llm"]
    assert serve.STARTS in checkout.commands[1]
    assert serve.update_check()["new"] == []


@pytest.mark.parametrize("step", ["sync", "start"])
def test_a_failed_update_brings_the_checkout_back(serve, checkout, step):
    _commit(checkout.origin, "two")
    checkout.fail = step
    with pytest.raises(ValueError, match=f"{step} failed(.|\\n)*back at"):
        serve.update()
    assert not (checkout.clone / "two").exists()
    assert checkout.steps[-1] == ("sync", False)  # the environment back
    assert len(serve.update_check()["new"]) == 1  # asked again: it moved


def test_one_update_runs_at_a_time(serve, checkout):
    with serve.UPDATING:
        with pytest.raises(ValueError, match="An update is running"):
            serve.update()
    assert serve.update()["new"] == []


def test_the_update_keeps_the_checkouts_own_changes(serve, checkout):
    _commit(checkout.origin, "two")
    (checkout.clone / "one").write_text("changed")
    assert serve.update_check()["changed"]
    with pytest.raises(ValueError, match="changes of its own"):
        serve.update()
    assert not (checkout.clone / "two").exists() and checkout.steps == []


def test_the_extras_installed_are_those_whose_packages_are(
    serve, monkeypatch
):
    from importlib import metadata

    requires = {
        "ws": ['app; extra == "apps"', 'app[big]; extra == "big"',
               'tool; extra == "dev"'],
        "app": ['small', 'torch>=2; extra == "big"'],
        "small": [],
    }

    def _requires(name):
        if name not in requires:
            raise metadata.PackageNotFoundError(name)
        return requires[name]

    provided = SimpleNamespace(get_all=lambda key: ["apps", "big", "dev"])
    monkeypatch.setattr(metadata, "requires", _requires)
    monkeypatch.setattr(metadata, "metadata", lambda name: provided)
    assert serve.installed_extras("ws") == ["apps"]
    requires["torch"] = []
    assert serve.installed_extras("ws") == ["apps", "big"]


def test_the_console_updates_and_restarts_if_master_moved(
    serve, tmp_path, monkeypatch
):
    (tmp_path / "bundle.json").write_text("{}")
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]),
                   bob=("bob-pw", ["lab"]))
    new = []
    check = {"head": "a1 one", "upstream": "origin/master", "new": new,
             "changed": False}
    monkeypatch.setattr(serve.handlers, "update_check", lambda: check)
    monkeypatch.setattr(serve.handlers, "update", lambda: check)
    executed = []
    monkeypatch.setattr(serve.os, "execv",
                        lambda *args: executed.append(args))
    server = serve.make_server(tmp_path, "127.0.0.1", 0, users=users)
    serving = threading.Thread(target=serve.serve, args=(server,),
                               daemon=True)
    serving.start()
    port = server.server_address[1]
    try:
        assert _status(port, "/admin/api/update", _basic("bob-pw", "bob"),
                       "POST", {}) == 403
        assert _json_of(port, "/admin/api/update", "ann", "ann-pw") == check
        answer = _json_of(port, "/admin/api/update", "ann", "ann-pw", {})
        assert not answer["restarting"] and serving.is_alive()
        new.append("b2 two")
        answer = _json_of(port, "/admin/api/update", "ann", "ann-pw", {})
        assert answer["restarting"] and answer["new"] == ["b2 two"]
        serving.join(10)
        assert not serving.is_alive() and server.restarting
        assert executed == [(sys.executable,
                             [sys.executable, *sys.orig_argv[1:]])]
    finally:
        server.server_close()


def test_an_edit_by_hand_is_read_again(serve, tmp_path):
    users = _users(serve, tmp_path, ann=("a", ["admin"]))
    assert not users.check("bob", b"b")
    text = users.path.read_text() + (
        f"bob:\n  password: {serve.hash_password('b')}\n")
    users.path.write_text(text)
    os.utime(users.path, ns=(time.time_ns(), time.time_ns() + 10**9))
    assert users.check("bob", b"b")


def test_the_key_of_a_user_is_their_own_the_servers_or_none(
    serve, tmp_path, monkeypatch
):
    config = tmp_path / "llm.yaml"
    config.write_text(
        "default_provider: test\nproviders:\n  test:\n    api: openai\n"
        "    base_url: http://localhost\n    api_key_env: TEST_LLM_KEY\n"
        "    model: m\n"
    )
    monkeypatch.setenv("NEUROLANG_LLM_CONFIG", str(config))
    monkeypatch.delenv("TEST_LLM_KEY", raising=False)
    own = serve.key_status({"env": {"TEST_LLM_KEY": "k"}})
    assert own["assistant"] == "own" and own["variable"] == "TEST_LLM_KEY"
    assert "k" not in own.values()
    assert serve.key_status({"env": {}})["assistant"] == "none"
    monkeypatch.setenv("TEST_LLM_KEY", "server's")
    assert serve.key_status({"env": {}})["assistant"] == "server"


def test_the_users_are_managed_from_the_command_line(
    serve, tmp_path, monkeypatch, capsys
):
    path = tmp_path / "users.yaml"
    answers = []
    monkeypatch.setattr(serve.getpass, "getpass",
                        lambda prompt: answers.pop(0))
    # The first admin makes the file.
    answers[:] = ["ann-password", "ann-password"]
    serve.main(["--users", str(path), "--add-user", "ann",
                "--groups", "admin,lab"])
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    answers[:] = ["bob-password", "bob-password"]
    serve.main(["--users", str(path), "--add-user", "bob"])
    answers[:] = ["k-1"]
    serve.main(["--users", str(path), "--set-key", "bob", "TEST_LLM_KEY"])
    serve.main(["--users", str(path), "--set-groups", "bob",
                "--groups", "lab"])
    answers[:] = ["new-password", "new-password"]
    serve.main(["--users", str(path), "--set-password", "bob"])
    users = serve.Users(path)
    assert users.check("ann", b"ann-password") and users.is_admin("ann")
    assert users.check("bob", b"new-password")
    assert not users.check("bob", b"bob-password")
    assert users.identity("bob") == ({"TEST_LLM_KEY": "k-1"}, "lab")
    capsys.readouterr()
    serve.main(["--users", str(path), "--list-users"])
    listed = capsys.readouterr().out
    assert "ann\tgroups: admin, lab" in listed and "bob\tgroups: lab" in listed
    assert "k-1" not in listed and "scrypt" not in listed
    answers[:] = [""]  # an empty key removes it
    serve.main(["--users", str(path), "--set-key", "bob", "TEST_LLM_KEY"])
    assert serve.Users(path).identity("bob") == ({}, "lab")
    with pytest.raises(SystemExit, match="admin"):
        serve.main(["--users", str(path), "--remove-user", "ann"])
    serve.main(["--users", str(path), "--remove-user", "bob"])
    assert list(serve.Users(path).current()) == ["ann"]
    answers[:] = ["a", "b"]
    with pytest.raises(SystemExit, match="differ"):
        serve.main(["--users", str(path), "--add-user", "eve"])


def test_a_user_changes_their_own_password(console):
    port, users = console
    bob = _basic("bob-pw", "bob")
    assert _status(port, "/account", bob) == 200
    me = _json_of(port, "/account/api/me", "bob", "bob-pw")
    assert (me["name"], me["groups"], me["admin"]) == ("bob", ["lab"], False)
    assert me["assistant"]["own_key"]
    change = "/account/api/password"
    assert _status(port, change, bob, "POST",
                   {"current": "wrong", "new": "long-enough"}) == 403
    assert _status(port, change, bob, "POST",
                   {"current": "bob-pw", "new": "short"}) == 400
    cross = {**bob, "Content-Type": "text/plain"}
    assert _status(port, change, cross, "POST",
                   {"current": "bob-pw", "new": "long-enough"}) == 403
    assert _status(port, change, bob, "POST",
                   {"current": "bob-pw", "new": "long-enough"}) == 200
    assert _status(port, "/bundle.json", bob) == 401  # the old one is out
    assert _status(port, "/bundle.json",
                   _basic("long-enough", "bob")) == 200
    # Their own password only: groups, keys and others are the admins'.
    assert users.groups("bob") == ["lab"] and users.check("ann", b"ann-pw")
    assert _status(port, "/admin/api/user", _basic("long-enough", "bob"),
                   "POST", {"name": "bob", "groups": ["admin"]}) == 403


def test_the_local_site_links_the_account_page_of_its_users(serve, tmp_path):
    page = serve.prepare_local_site(tmp_path, ["neurosynth"],
                                    users=True).page
    assert json.loads((page.parent / "bundle.json").read_text())["users"]
    page = serve.prepare_local_site(tmp_path, ["neurosynth"]).page
    assert "users" not in json.loads((page.parent / "bundle.json").read_text())


def test_the_admin_console_chooses_the_engines_of_the_page(serve, tmp_path):
    """The engines the page offers, and the one it starts with, are those
    of the configuration unless the admin console chose others, which a
    restart keeps (next to the users file); no session starts on another."""
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]),
                   bob=("bob-pw", ["lab"]))
    saved = serve.engines_path(users.path)
    engines = serve.prepare_local_site(
        tmp_path, ["neurosynth", "neurostore"], True, "neurostore", saved)
    bundle = engines.page.parent / "bundle.json"
    assert json.loads(bundle.read_text())["default"] == "neurostore"
    sparql = yaml.safe_load((serve.PAGE / "settings.yaml").read_text())
    page_sparql = {key: sparql["sparql"][key] for key in serve.SPARQL_RECORDS}
    sessions = _FakeSessions()
    server = serve.make_server(tmp_path, "127.0.0.1", 0, sessions,
                               users=users, engines=engines)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    change = "/admin/api/engines"
    try:
        state = _json_of(port, "/admin/api/state", "ann", "ann-pw")
        assert state["engines"] == {
            "engines": [
                {"name": "neurosynth", "label": "Neurosynth", "on": True},
                {"name": "neurostore", "label": "NeuroStore", "on": True}],
            "default": "neurostore", "sparql": page_sparql,
            "saved": str(saved)}
        body = {"on": ["neurosynth"], "default": "neurosynth"}
        assert _status(port, change, _basic("bob-pw", "bob"), "POST",
                       body) == 403
        for wrong in ({"on": [], "default": "neurosynth"},
                      {"on": ["neurosynth"], "default": "neurostore"},
                      {"on": ["nowhere"], "default": "nowhere"}):
            assert _status(port, change, _basic("ann-pw", "ann"), "POST",
                           wrong) == 400
        assert engines.to_build() == ["neurostore", "neurosynth"]
        assert _json_of(port, change, "ann", "ann-pw", body) == {"ok": True}
        # the engines turned on are built, those turned off are not
        assert sessions.built == [["neurosynth"]]
        page = json.loads(bundle.read_text())
        assert (list(page["engines"]), page["default"]) == (
            ["neurosynth"], "neurosynth")
        start = "/api/start?session=t1"
        assert _status(port, start, _basic("bob-pw", "bob"), "POST",
                       {"engine": "neurostore"}) == 403
        assert _status(port, start, _basic("bob-pw", "bob"), "POST",
                       {"engine": "neurosynth"}) == 200
    finally:
        server.shutdown()
        server.server_close()
    # a restart keeps the console's choice over the configuration's, and
    # offers an engine the console did not know
    engines = serve.prepare_local_site(
        tmp_path, ["neurosynth", "neurostore", "neurosynth_iit"], True,
        "neurostore", saved)
    assert (engines.on(), engines.default) == (
        ["neurosynth", "neurosynth_iit"], "neurosynth")
    # an engine no longer prepared: the configuration's default holds
    engines = serve.prepare_local_site(tmp_path, ["neurostore"], True,
                                       "neurostore", saved)
    assert (engines.on(), engines.default) == (["neurostore"], "neurostore")
    assert not engines.overrides
    # a file the console did not write is not its choice
    for text in ("[]", '{"off": 3}', "nonsense"):
        saved.write_text(text)
        engines = serve.prepare_local_site(
            tmp_path, ["neurosynth", "neurostore"], True, "neurostore", saved)
        assert (engines.on(), engines.default, engines.overrides) == (
            ["neurosynth", "neurostore"], "neurostore", False)


def test_the_templates_of_a_preset_are_trusted_for_its_address_only(
    serve, tmp_path
):
    """A preset the admin keeps may have templates: sessions get them, by
    the address, in their identity; an invalid one is refused."""
    import json

    from neurolang_apps.utils.sparql_endpoint import (
        TEMPLATES_ENV, trusted_templates,
    )

    users = _users(serve, tmp_path, bob=("bob-pw", ["lab"]))
    endpoints = serve.AllowedEndpoints(serve.endpoints_path(users.path))
    env = serve.session_identity(users, "bob", endpoints=endpoints)[0]
    trusted = {preset["url"]: preset["templates"]
               for preset in endpoints.presets if "templates" in preset}
    assert list(trusted) == ["https://query.wikidata.org/sparql"]
    assert list(trusted.popitem()[1]) == ["wikidata_search"]
    assert json.loads(env[TEMPLATES_ENV]) == {
        preset["url"]: preset["templates"]
        for preset in endpoints.presets if "templates" in preset
    }
    preset = {**endpoints.presets[0], "templates": {"a b": {"sparql": "?v0"}}}
    with pytest.raises(ValueError, match="not a name"):
        endpoints.change([], presets=[preset])
    assert trusted_templates("https://example.org/sparql") == {}


def test_the_admin_console_chooses_the_endpoints_sessions_may_ask(
    serve, tmp_path, monkeypatch
):
    """The SPARQL endpoints that confined sessions may ask are none unless
    the admin console lists them: whole addresses, kept next to the users
    file, in the identity of the sessions, which the running ones take."""
    from neurolang.confine import (
        CONFINE_ENV, ENDPOINTS_ENV, ConfinedError, check_read,
    )
    from neurolang_apps.utils.llm.config import DEFAULTS as LLM
    from neurolang_apps.utils.sparql_endpoint import DEFAULTS, MAX_ROWS_ENV

    monkeypatch.delenv(ENDPOINTS_ENV, raising=False)
    monkeypatch.setenv(CONFINE_ENV, str(tmp_path))
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]),
                   bob=("bob-pw", ["lab"]))
    saved = serve.endpoints_path(users.path)
    endpoints = serve.AllowedEndpoints(saved)
    # the presets the server ships (Bgee, Uberon, MeSH, Wikidata) are allowed
    shipped = [preset["url"] for preset in endpoints.default_presets()]
    assert len(shipped) == 4 and endpoints.allowed == shipped
    assert endpoints.addresses == []
    assert ENDPOINTS_ENV not in os.environ  # not the server's own
    assert serve.session_identity(
        users, "bob", endpoints=endpoints)[0][ENDPOINTS_ENV].split() == shipped
    sessions = _FakeSessions()
    refreshed = []
    sessions.refresh = refreshed.append
    sessions.info = lambda: []
    server = serve.make_server(tmp_path, "127.0.0.1", 0, sessions,
                               users=users, endpoints=endpoints)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    change = "/admin/api/endpoints"
    address = "https://example.org/sparql"
    try:
        state = _json_of(port, "/admin/api/state", "ann", "ann-pw")
        assert state["endpoints"] == {
            "addresses": [], "presets": endpoints.default_presets(),
            "description_chars": LLM["ontology"]["description_chars"],
            "max_rows": None,
            "default_max_rows": DEFAULTS["max_rows"], "saved": str(saved)}
        body = {"addresses": [address, f" {address} ", "https://b.org/q"]}
        assert _status(port, change, _basic("bob-pw", "bob"), "POST",
                       body) == 403
        for wrong in ({"addresses": ["example.org/sparql"]},
                      {"addresses": ["/etc/passwd"]},
                      {"addresses": ["https://"]},
                      {"addresses": ["file:///etc/passwd"]},
                      {"addresses": ["s3://bucket/key"]},
                      {"addresses": ["https://a.org/a b"]},
                      {"addresses": [], "max_rows": 0},
                      {"addresses": [], "max_rows": "many"},
                      {"addresses": [], "max_rows": 2.5}):
            assert _status(port, change, _basic("ann-pw", "ann"), "POST",
                           wrong) == 400
        with pytest.raises(ConfinedError):
            check_read(address, "endpoint")
        assert _json_of(port, change, "ann", "ann-pw", body) == {"ok": True}
        assert json.loads(saved.read_text()) == {
            "addresses": [address, "https://b.org/q"], "max_rows": None,
            "presets": endpoints.default_presets()}
        assert ENDPOINTS_ENV not in os.environ
        assert refreshed == [None]  # all the running sessions, guests too
        env = serve.session_identity(users, "bob", endpoints=endpoints)[0]
        assert env[ENDPOINTS_ENV].split() == [
            *shipped, address, "https://b.org/q"]
        assert MAX_ROWS_ENV not in env  # the default of sparql_endpoint
        monkeypatch.setenv(ENDPOINTS_ENV, env[ENDPOINTS_ENV])  # use_identity
        check_read(address, "endpoint")
        with pytest.raises(ConfinedError):  # whole addresses
            check_read(f"{address}/more", "endpoint")
        assert _json_of(port, "/admin/api/state", "ann", "ann-pw")[
            "endpoints"]["addresses"] == [address, "https://b.org/q"]
        body = {"addresses": [address], "max_rows": 50, "presets": []}
        assert _json_of(port, change, "ann", "ann-pw", body) == {"ok": True}
        assert serve.session_identity(
            users, "bob", endpoints=endpoints)[0][MAX_ROWS_ENV] == "50"
        assert _json_of(port, "/admin/api/state", "ann", "ann-pw")[
            "endpoints"]["max_rows"] == 50
    finally:
        server.shutdown()
        server.server_close()
    # a restart keeps the list; a file the console did not write is none
    kept = serve.AllowedEndpoints(saved)
    assert (kept.addresses, kept.max_rows) == ([address], 50)
    assert kept.presets == [] and kept.allowed == [address]  # emptied
    saved.write_text(json.dumps({"addresses": [address], "max_rows": 0}))
    kept = serve.AllowedEndpoints(saved)  # a bad max_rows keeps the addresses
    assert (kept.addresses, kept.max_rows) == ([address], None)
    saved.write_text(json.dumps([address]))  # as first kept: addresses only
    assert serve.AllowedEndpoints(saved).addresses == [address]
    for text in ("{}", "nonsense"):
        saved.write_text(text)
        kept = serve.AllowedEndpoints(saved)
        assert kept.addresses == [] and kept.allowed == shipped


def test_the_admin_console_lists_the_presets_of_the_endpoint_form(
    serve, tmp_path
):
    """The presets of the page's endpoint form are a list the admin console
    edits, shipped as the page's settings.yaml gives them (Bgee, Uberon,
    MeSH); the page reads the list in its bundle.json, a restart keeps it,
    and the address of a preset is an allowed endpoint."""
    from neurolang_apps.utils.llm.config import DEFAULTS as LLM

    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]))
    saved = serve.endpoints_path(users.path)
    engines = serve.prepare_local_site(
        tmp_path, ["neurosynth"], True, None, serve.engines_path(users.path))
    bundle = engines.page.parent / "bundle.json"
    assert "presets" not in json.loads(bundle.read_text())  # settings.yaml's
    endpoints = serve.AllowedEndpoints(saved, publish=engines.set_presets)
    endpoints.offer()
    shipped = json.loads(bundle.read_text())["presets"]
    settings = yaml.safe_load(
        (serve.PAGE / "settings.yaml").read_text())["sparql"]["presets"]
    assert shipped == list(settings.values())
    assert [p["label"] for p in shipped] == [
        "Bgee (gene expression), live", "Uberon (Ubergraph), live",
        "MeSH (NLM medical subject headings), live",
        "Wikidata (entities and statements), live"]
    server = serve.make_server(tmp_path, "127.0.0.1", 0, _FakeSessions(),
                               users=users, engines=engines,
                               endpoints=endpoints)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    change = "/admin/api/endpoints"
    mine = {"label": "Mine", "url": "https://example.org/sparql",
            "query": "CONSTRUCT { ?s ?p ?o } WHERE { ?s ?p ?o }",
            "description": "My endpoint.", "live": False}
    try:
        for wrong in ({**mine, "label": ""}, {**mine, "url": "example.org"},
                      {**mine, "url": ""}, {**mine, "query": " "},
                      {**mine, "query": "SELECT * WHERE { ?s ?p ?o }"},
                      {**mine, "label": "x" * (
                          LLM["ontology"]["label_chars"] + 1)},
                      {**mine, "description": "x" * (
                          LLM["ontology"]["description_chars"] + 1)}, "Mine"):
            assert _status(port, change, _basic("ann-pw", "ann"), "POST",
                           {"addresses": [], "presets": [wrong]}) == 400
        assert _status(port, change, _basic("ann-pw", "ann"), "POST",
                       {"addresses": [], "presets": [mine, mine]}) == 400
        body = {"addresses": [], "presets": [*shipped[:1], mine]}
        assert _json_of(port, change, "ann", "ann-pw", body) == {"ok": True}
        assert json.loads(bundle.read_text())["presets"] == body["presets"]
        assert json.loads(saved.read_text())["presets"] == body["presets"]
        assert endpoints.allowed == [shipped[0]["url"], mine["url"]]
        assert _json_of(port, "/admin/api/state", "ann", "ann-pw")[
            "endpoints"]["presets"] == body["presets"]
    finally:
        server.shutdown()
        server.server_close()
    assert serve.AllowedEndpoints(saved).presets == body["presets"]


def test_a_server_of_users_lists_its_allowed_endpoints(
    serve, tmp_path, monkeypatch
):
    from neurolang.confine import ENDPOINTS_ENV

    monkeypatch.delenv(ENDPOINTS_ENV, raising=False)
    made = []
    monkeypatch.setattr(serve.cli, "make_server",
                        lambda *a, **k: made.append(a) or (_ for _ in ()
                        ).throw(KeyboardInterrupt))
    monkeypatch.setattr(serve.cli, "write_index", lambda *a: None)
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]))
    serve.AllowedEndpoints(serve.endpoints_path(users.path)).change(
        ["https://example.org/sparql"])
    args = ["--users", str(users.path), "--no-browser", "--local",
            "--no-prepare", "--no-prebuild", "--data-dir",
            str(tmp_path / "data")]
    with pytest.raises(KeyboardInterrupt):
        serve.main(args)
    assert made[0][-1].addresses == ["https://example.org/sparql"]
    # not confined: nothing to list
    with pytest.raises(KeyboardInterrupt):
        serve.main([*args, "--unconfined"])
    assert made[1][-1] is None


def test_the_admin_console_sets_the_records_of_a_sparql_load(serve,
                                                            tmp_path):
    """The records a SPARQL endpoint's load asks by default and at most are
    the page's settings.yaml unless the admin console set others: the page
    reads them in its bundle.json, and a restart keeps them."""
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]),
                   bob=("bob-pw", ["lab"]))
    saved = serve.engines_path(users.path)
    engines = serve.prepare_local_site(tmp_path, ["neurosynth"], True,
                                       None, saved)
    bundle = engines.page.parent / "bundle.json"
    server = serve.make_server(tmp_path, "127.0.0.1", 0, _FakeSessions(),
                               users=users, engines=engines)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    change = "/admin/api/sparql"
    body = {"records": 50, "max_records": 200}
    try:
        assert _status(port, change, _basic("bob-pw", "bob"), "POST",
                       body) == 403
        for wrong in ({"records": 0, "max_records": 10},
                      {"records": 20, "max_records": 10},
                      {"records": "many", "max_records": 10}):
            assert _status(port, change, _basic("ann-pw", "ann"), "POST",
                           wrong) == 400
        assert _json_of(port, change, "ann", "ann-pw", body) == {"ok": True}
        assert json.loads(bundle.read_text())["sparql"] == body
    finally:
        server.shutdown()
        server.server_close()
    engines = serve.prepare_local_site(tmp_path, ["neurosynth"], True,
                                       None, saved)
    assert engines.sparql == body


def test_the_default_engine_of_the_configuration(serve, tmp_path):
    config = tmp_path / "server.yaml"
    config.write_text("local: true\nengines: [neurosynth, neurostore]\n"
                      "default_engine: neurostore\n")
    args = serve.parse_args(["--config", str(config)])
    assert args.default_engine == "neurostore"
    command = serve.service_command(serve.parse_args(
        ["--local", "--default-engine", "neurostore", "--python",
         sys.executable, "--daemon", "install"]))
    assert command[command.index("--default-engine") + 1] == "neurostore"
    with pytest.raises(SystemExit):  # not one of those offered
        serve.parse_args(["--engine", "neurosynth",
                          "--default-engine", "neurostore"])


def test_without_users_there_is_no_account_page(serve, tmp_path):
    (tmp_path / "bundle.json").write_text("{}")
    server = serve.make_server(tmp_path, "127.0.0.1", 0, password="pw")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        port = server.server_address[1]
        assert _status(port, "/account", _basic("pw")) == 404
        assert _status(port, "/bundle.json", _basic("pw")) == 200
    finally:
        server.shutdown()
        server.server_close()


def test_a_group_gives_its_key_to_its_users(serve, tmp_path, monkeypatch):
    users = _users(serve, tmp_path, ann=("a", ["admin", "lab"]),
                   bob=("b", ["lab", "zoo"]), eve=("e", []))
    users.change_group("lab", {"TEST_LLM_KEY": "lab-key"})
    users.change_group("zoo", {"TEST_LLM_KEY": "zoo-key", "OTHER": "o"})
    users.change("ann", env={"TEST_LLM_KEY": "ann-key"})
    # Her own over her group's; the first group by name over the others.
    assert users.identity("ann") == ({"TEST_LLM_KEY": "ann-key"},
                                     "admin,lab")
    assert users.env("bob") == {"TEST_LLM_KEY": "lab-key", "OTHER": "o"}
    assert users.env("eve") == {}
    # The file keeps them, the users in a section of their own.
    text = users.path.read_text()
    assert text.startswith("groups:") and "\nusers:" in text
    assert serve.Users(users.path).env("bob")["TEST_LLM_KEY"] == "lab-key"
    users.change_group("zoo", {"TEST_LLM_KEY": None, "OTHER": None})
    assert "zoo" not in users.group_envs()
    config = tmp_path / "llm.yaml"
    config.write_text(
        "default_provider: test\nproviders:\n  test:\n    api: openai\n"
        "    base_url: http://localhost\n    api_key_env: TEST_LLM_KEY\n"
        "    model: m\n"
    )
    monkeypatch.setenv("NEUROLANG_LLM_CONFIG", str(config))
    monkeypatch.delenv("TEST_LLM_KEY", raising=False)
    status = serve.key_status(users.current()["bob"], users.group_envs())
    assert (status["assistant"], status["group"]) == ("group", "lab")
    assert "lab-key" not in json.dumps(status)


def test_a_file_of_the_users_alone_is_read(serve, tmp_path):
    path = tmp_path / "users.yaml"
    path.write_text(f"ann:\n  password: {serve.hash_password('a')}\n"
                    "  groups: [admin]\n")
    users = serve.Users(path)
    assert users.check("ann", b"a") and users.group_envs() == {}
    users.change_group("lab", {"TEST_LLM_KEY": "k"})
    assert serve.Users(path).group_envs() == {"lab": {"TEST_LLM_KEY": "k"}}


def test_the_console_and_the_command_line_set_a_groups_key(
    serve, console, monkeypatch
):
    port, users = console
    _json_of(port, "/admin/api/group", "ann", "ann-pw",
             {"name": "lab", "env": {"TEST_LLM_KEY": "lab-key"}})
    assert users.env("bob") == {"TEST_LLM_KEY": "lab-key"}
    state = _json_of(port, "/admin/api/state", "ann", "ann-pw")
    lab = next(g for g in state["groups"] if g["name"] == "lab")
    assert lab["members"] == ["bob"] and lab["variables"] == ["TEST_LLM_KEY"]
    assert "lab-key" not in json.dumps(state)
    assert _status(port, "/admin/api/group", _basic("bob-pw", "bob"), "POST",
                   {"name": "lab", "env": {"TEST_LLM_KEY": "x"}}) == 403
    monkeypatch.setattr(serve.getpass, "getpass", lambda prompt: "")
    serve.main(["--users", str(users.path), "--set-group-key", "lab",
                "TEST_LLM_KEY"])
    assert users.env("bob") == {}


def test_the_assistant_of_a_user_their_groups_and_their_own_key(
    serve, tmp_path
):
    users = _users(serve, tmp_path, ann=("a", ["admin", "lab"]),
                   bob=("b", ["lab"]), eve=("e", ["guest"]))
    users.change_group("lab", llm={"provider": "openrouter",
                                   "model": "m-lab", "key": "lab-key"},
                       own_key=False)
    users.change_group("guest", own_key=True)
    # The group's assistant; the group forbids its users their own key.
    assert users.assistant("bob") == {"provider": "openrouter",
                                      "model": "m-lab", "key": "lab-key",
                                      "source": "group:lab",
                                      "id": "group:lab/default"}
    assert not users.own_key("bob") and users.own_key("eve")
    env, _ = users.identity("bob")
    assert json.loads(env[serve.ASSISTANT_ENV])["key"] == "lab-key"
    assert env[serve.OWN_KEY_ENV] == "0"
    # Her own, and her own setting, over her group's.
    users.change("ann", llm={"provider": "anthropic", "key": "ann-key"},
                 own_key=True)
    assert users.assistant("ann")["source"] == "own" and users.own_key("ann")
    assert serve.OWN_KEY_ENV not in users.identity("ann")[0]
    # The key is kept when the provider is given again without it.
    users.change_group("lab", llm={"provider": "openrouter", "model": "m2"})
    assert users.assistant("bob")["key"] == "lab-key"
    with pytest.raises(ValueError, match="needs its key"):
        users.change("eve", llm={"provider": "openai"})
    with pytest.raises(ValueError, match="No provider"):
        users.change("eve", llm={"provider": "nobody", "key": "k"})
    status = users.status("bob")
    assert (status["assistant"], status["group"]) == ("group", "lab")
    assert "lab-key" not in json.dumps(status)
    assert "lab-key" not in json.dumps(users.group_status("lab"))
    users.change("ann", own_key="inherit")
    assert not users.own_key("ann")  # as her group lab says


def test_a_user_saves_their_assistant_unless_forbidden(console):
    port, users = console
    bob = _basic("bob-pw", "bob")
    llm = {"provider": "anthropic", "model": "m", "key": "bob-key"}
    assert _status(port, "/account/api/llm", bob, "POST", llm) == 200
    assert users.assistant("bob")["key"] == "bob-key"
    me = _json_of(port, "/account/api/me", "bob", "bob-pw")
    assert me["assistant"]["assistant"] == "own"
    assert "bob-key" not in json.dumps(me)
    assert _status(port, "/account/api/llm", bob, "POST",
                   {"remove": True}) == 200
    assert users.assistant("bob") is None
    _json_of(port, "/admin/api/group", "ann", "ann-pw",
             {"name": "lab", "own_key": False,
              "llm": {"provider": "openai", "key": "lab-key"}})
    assert _status(port, "/account/api/llm", bob, "POST", llm) == 403
    state = _json_of(port, "/admin/api/state", "ann", "ann-pw")
    lab = next(g for g in state["groups"] if g["name"] == "lab")
    assert lab["llm"].startswith("openai") and not lab["own_key"]
    assert "lab-key" not in json.dumps(state)


def test_the_command_line_sets_assistants_and_own_keys(
    serve, tmp_path, monkeypatch, capsys
):
    users = _users(serve, tmp_path, ann=("a", ["admin"]), bob=("b", ["lab"]))
    monkeypatch.setattr(serve.getpass, "getpass", lambda prompt: "k-1")
    path = str(users.path)
    serve.main(["--users", path, "--set-group-llm", "lab", "openrouter",
                "m"])
    serve.main(["--users", path, "--set-llm", "ann", "anthropic"])
    serve.main(["--users", path, "--own-key", "group:lab", "no"])
    users = serve.Users(users.path)
    assert users.assistant("bob")["model"] == "m"
    assert users.assistant("ann") == {"provider": "anthropic", "key": "k-1",
                                      "source": "own", "id": "own/default"}
    assert not users.own_key("bob")
    capsys.readouterr()
    serve.main(["--users", path, "--list-users"])
    listed = capsys.readouterr().out
    assert "no own key" in listed and "k-1" not in listed
    monkeypatch.setattr(serve.getpass, "getpass", lambda prompt: "")
    serve.main(["--users", path, "--set-llm", "ann", "anthropic"])
    assert serve.Users(users.path).assistant("ann") is None
    # custom asks its address.
    monkeypatch.setattr(serve.getpass, "getpass", lambda prompt: "k-2")
    monkeypatch.setattr("builtins.input", lambda prompt: "https://x.test/v1")
    serve.main(["--users", path, "--set-llm", "ann", "custom", "m"])
    assert serve.Users(users.path).assistant("ann")["base_url"] == \
        "https://x.test/v1"


def test_the_server_and_the_sessions_name_the_same_variables(serve):
    from neurolang_apps.utils.tui import local_backend

    assert serve.ASSISTANT_ENV == local_backend.ASSISTANT_ENV
    assert serve.OWN_KEY_ENV == local_backend.OWN_KEY_ENV
    assert serve.ASSISTANTS_ENV == local_backend.ASSISTANTS_ENV


def _http(port, method, path, headers=None, body=None):
    """The status and the headers of a request, its redirects not
    followed."""
    import http.client

    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    data = None if body is None else json.dumps(body)
    headers = dict(headers or {})
    if body is not None:
        headers["Content-Type"] = "application/json"
    connection.request(method, path, body=data, headers=headers)
    response = connection.getresponse()
    response.read()
    connection.close()
    return response.status, response.headers


def _login(port, name, password):
    status, headers = _http(port, "POST", "/login", {},
                            {"name": name, "password": password})
    cookie = headers.get("Set-Cookie", "")
    return status, cookie.split(";")[0]


def test_the_login_page_needs_no_other_file(serve):
    """Before a login every file but the login's is refused: the page has
    its logo, its style and its script in it, and the ids its script reads."""
    page = serve.LOGIN_PAGE.read_text()
    assert not re.search(r"<link\b|<script[^>]*\bsrc=|@import|url\((?!data:)", page)
    assert not re.search(r'<img[^>]*\bsrc="(?!data:)', page)
    ids = re.findall(r'\$\("([\w-]+)"\)', page.split("<script>\n// Where")[1])
    assert {"login", "message", "password", "reveal", "orcid-in", "guest-in",
            "ask", "request"} <= set(ids)
    assert all(f'id="{name}"' in page for name in set(ids))


def test_users_log_in_on_a_page_and_out(console):
    port, users = console
    # A page the browser opens leads to the login page; the rest is
    # refused without a challenge, which would have the browser ask.
    status, headers = _http(port, "GET", "/admin?x=1",
                            {"Accept": "text/html"})
    assert (status, headers["Location"]) == (303, "/login?next=/admin?x=1")
    status, headers = _http(port, "GET", "/bundle.json")
    assert status == 401 and "WWW-Authenticate" not in headers
    assert _http(port, "GET", "/login")[0] == 200
    assert _login(port, "bob", "wrong")[0] == 403
    assert _http(port, "POST", "/login", {"Content-Type": "text/plain"})[0] \
        == 403
    status, cookie = _login(port, "bob", "bob-pw")
    assert status == 200 and cookie.startswith("neurolang_login=")
    assert _http(port, "GET", "/bundle.json", {"Cookie": cookie})[0] == 200
    me = _http(port, "GET", "/account/api/me", {"Cookie": cookie})
    assert me[0] == 200
    status, headers = _http(port, "GET", "/logout", {"Cookie": cookie})
    assert status == 303 and "Max-Age=0" in headers["Set-Cookie"]
    # A cookie altered, expired, or of a user removed is no login.
    name, _, signature = cookie.partition("=")[2].partition(".")
    forged = "neurolang_login=" + name[:-2] + "xx." + signature
    assert _http(port, "GET", "/bundle.json", {"Cookie": forged})[0] == 401


def test_a_login_ends_with_its_password_or_its_user(serve, console):
    port, users = console
    _, cookie = _login(port, "bob", "bob-pw")
    status, headers = _http(port, "POST", "/account/api/password",
                            {"Cookie": cookie},
                            {"current": "bob-pw", "new": "long-enough"})
    assert status == 200
    renewed = headers["Set-Cookie"].split(";")[0]
    assert _http(port, "GET", "/bundle.json", {"Cookie": cookie})[0] == 401
    assert _http(port, "GET", "/bundle.json", {"Cookie": renewed})[0] == 200
    users.remove("bob")
    assert _http(port, "GET", "/bundle.json", {"Cookie": renewed})[0] == 401


def test_a_login_cookie_expires_and_is_signed(serve, tmp_path):
    users = _users(serve, tmp_path, ann=("a", ["admin"]))
    secret = b"s" * 32
    value = serve.sign_login(secret, "ann", users, 60)
    assert serve.check_login(secret, value, users) == "ann"
    assert serve.check_login(b"t" * 32, value, users) is None
    assert serve.check_login(
        secret, serve.sign_login(secret, "ann", users, -1), users) is None
    assert serve.check_login(secret, "garbage", users) is None


def test_the_login_cookie_is_secure_over_https(
    serve, tmp_path, certificate
):
    (tmp_path / "bundle.json").write_text("{}")
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]))
    server = serve.make_server(tmp_path, "127.0.0.1", 0, users=users,
                               tls=serve.tls_context(*certificate))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        import http.client

        context = ssl.create_default_context(cafile=str(certificate[0]))
        context.check_hostname = False
        connection = http.client.HTTPSConnection(
            "127.0.0.1", server.server_address[1], context=context,
            timeout=10)
        connection.request(
            "POST", "/login", headers={"Content-Type": "application/json"},
            body=json.dumps({"name": "ann", "password": "ann-pw"}))
        response = connection.getresponse()
        response.read()
        connection.close()
        cookie = response.headers["Set-Cookie"]
        assert response.status == 200
        assert "Secure" in cookie and "HttpOnly" in cookie
        assert "SameSite=Lax" in cookie
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def guests(serve, tmp_path):
    """A server of users that lets guests in, with fake sessions."""
    (tmp_path / "bundle.json").write_text("{}")
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]))
    sessions = _FakeSessions()
    sessions.stopped = set()  # those whose process ended
    sessions.starting = set()  # those with no process yet
    sessions.info = lambda: [
        {"user": u, "tab": t, "busy": (u, t) in sessions.starting,
         "running": (u, t) not in sessions.stopped | sessions.starting}
        for u, t in dict.fromkeys(sessions.asked)
        if (u, t) not in sessions.ended]
    sessions.ended = set()
    sessions.end = lambda user, reason: sessions.ended.update(
        k for k in sessions.asked if k[0] == user)
    server = serve.make_server(tmp_path, "127.0.0.1", 0, sessions,
                               users=users, guests=True,
                               max_guest_sessions=1, max_all_guest_sessions=2)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], sessions
    server.shutdown()
    server.server_close()


def _guest(port):
    status, headers = _http(port, "POST", "/login/guest", {}, {})
    return status, headers.get("Set-Cookie", "").split(";")[0]


def test_a_guest_comes_in_without_an_account(serve, guests):
    port, sessions = guests
    assert _http(port, "GET", "/login/guest")[0] == 200
    status, cookie = _guest(port)
    assert status == 200 and cookie
    assert _http(port, "GET", "/bundle.json", {"Cookie": cookie})[0] == 200
    assert _http(port, "POST", "/api/start?session=t1", {"Cookie": cookie},
                 {"engine": "neurosynth"})[0] == 200
    [(user, tab)] = sessions.asked
    assert user.startswith(serve.GUEST_PREFIX) and tab == "t1"
    # Who they are, and nothing of an account or of the console.
    me = _http(port, "GET", "/account/api/me", {"Cookie": cookie})
    assert me[0] == 200
    for path, body in (("/account/api/password",
                        {"current": "x", "new": "long-enough"}),
                       ("/account/api/llm",
                        {"provider": "anthropic", "key": "k"})):
        assert _http(port, "POST", path, {"Cookie": cookie}, body)[0] == 403
    assert _http(port, "GET", "/admin/api/state", {"Cookie": cookie})[0] \
        == 403
    # Each guest is someone else; each has few sessions, all of them too.
    _, other = _guest(port)
    assert other != cookie

    def start(who, tab):
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/start?session={tab}",
            method="POST", data=b'{"engine": "neurosynth"}',
            headers={"Cookie": who, "Content-Type": "application/json"})
        try:
            return urllib.request.urlopen(request, timeout=10).status, ""
        except urllib.error.HTTPError as error:
            with error:
                return error.code, json.load(error)["error"]

    status, why = start(cookie, "t2")  # a second tab of the first guest
    assert status == 503 and "A guest has at most 1 sessions" in why
    assert start(other, "t1")[0] == 200
    _, third = _guest(port)
    status, why = start(third, "t1")  # all the places are taken
    assert status == 503 and "All 2 places for guests are taken" in why
    assert len(sessions.asked) == 2  # the refused got no session
    # a session stopped keeps no place: the third guest starts now
    sessions.stopped.add(sessions.asked[0])
    assert start(third, "t1")[0] == 200
    # one that starts has no process yet, and keeps its place
    sessions.starting.add(sessions.asked[-1])
    assert start(third, "t2")[0] == 503
    # a guest who logs out leaves their places
    assert start(other, "t2")[0] == 503
    _http(port, "GET", "/logout", {"Cookie": other})
    assert {user for user, _ in sessions.ended} == {sessions.asked[1][0]}
    assert start(_guest(port)[1], "t1")[0] == 200  # their place is free


def test_without_guests_there_are_none(serve, console):
    port, users = console
    assert _guest(port)[0] == 404
    # A guest's cookie of another server, or of this one before, is out.
    value = serve.sign_login(b"k" * 32, "guest:abc", users, 60)
    assert serve.check_login(b"k" * 32, value, users) is None
    assert serve.check_login(b"k" * 32, value, users, guests=True) \
        == "guest:abc"


def test_the_sessions_of_a_shared_server_say_so(serve, tmp_path):
    """The sign-in to Claude of whoever runs the server is not theirs."""
    from neurolang.confine import ANY_ADDRESS_ENV
    from neurolang_apps.utils.llm.config import MULTI_USER_ENV

    assert serve.MULTI_USER_ENV == MULTI_USER_ENV
    users = _users(serve, tmp_path, ann=("a", ["admin"]))
    users.change("ann", env={"TEST_LLM_KEY": "k-1"})
    os.environ["SERVER_KEY"] = "s-1"
    try:
        env, groups = serve.session_identity(users, "ann", ["SERVER_KEY"])
        assert env == {"SERVER_KEY": "s-1", "TEST_LLM_KEY": "k-1",
                       MULTI_USER_ENV: "1", ANY_ADDRESS_ENV: "1"}
        assert groups == "admin"
    finally:
        del os.environ["SERVER_KEY"]
    env, group = serve.session_identity(users, "guest:abc", ["SERVER_KEY"])
    assert env == {"SERVER_KEY": None, serve.BRING_KEY_ENV: "1",
                   MULTI_USER_ENV: "1"}
    assert group == "guest"


def test_only_the_sessions_of_admins_fetch_any_address(serve, tmp_path):
    from neurolang.confine import ANY_ADDRESS_ENV

    users = _users(serve, tmp_path, ann=("a", ["admin"]), bob=("b", ["lab"]))
    assert serve.session_identity(users, "ann")[0][ANY_ADDRESS_ENV] == "1"
    users.change("ann", claude_code=True)  # whichever the sign-in
    assert serve.session_identity(users, "ann")[0][ANY_ADDRESS_ENV] == "1"
    assert ANY_ADDRESS_ENV not in serve.session_identity(users, "bob")[0]
    assert ANY_ADDRESS_ENV not in serve.session_identity(
        users, "guest:abc")[0]


def test_a_guests_sessions_have_no_key_of_the_server(serve):
    env, group = serve.guest_identity(["ALBERT_API_KEY"])
    assert env == {"ALBERT_API_KEY": None, serve.BRING_KEY_ENV: "1"}
    assert group == "guest"
    from neurolang_apps.utils.tui import local_backend

    assert serve.BRING_KEY_ENV == local_backend.BRING_KEY_ENV


def test_the_guests_answer_with_the_assistant_of_their_group(serve, tmp_path):
    """An admin gives the group guest an assistant: every guest has it, with
    its key and not those of the server; Claude Code is never theirs."""
    from neurolang_apps.utils.llm.config import MULTI_USER_ENV

    users = _users(serve, tmp_path, ann=("a", ["admin"]))
    # without one, they bring their key
    assert serve.session_identity(users, "guest:abc", ["SERVER_KEY"])[0] == {
        "SERVER_KEY": None, serve.BRING_KEY_ENV: "1", MULTI_USER_ENV: "1"}
    users.change_group("guest", llm={
        "provider": "openrouter", "model": "m", "key": "guest-key"})
    env, group = serve.session_identity(users, "guest:abc", ["SERVER_KEY"])
    assert group == "guest" and env["SERVER_KEY"] is None
    assert serve.BRING_KEY_ENV not in env and env[MULTI_USER_ENV] == "1"
    assert json.loads(env[serve.ASSISTANT_ENV])["key"] == "guest-key"
    assert users.status("guest:abc")["assistant"] == "group"
    assert users.own_key("guest:abc")  # they may still give theirs
    # a request to the model may take longer than the default, as it says,
    # and an assistant changed from its form keeps it
    assert "timeout" not in json.loads(env[serve.ASSISTANT_ENV])
    users.change_group("guest", llm={"provider": "openrouter", "model": "m",
                                     "timeout": 180})
    users.change_group("guest", llm={"provider": "openrouter", "model": "n"})
    env, _ = serve.session_identity(users, "guest:abc", [])
    assert json.loads(env[serve.ASSISTANT_ENV])["timeout"] == 180.0
    with pytest.raises(ValueError, match="timeout"):
        users.change_group("guest", llm={"provider": "openrouter",
                                         "timeout": -1})
    # the calls to its model, by question and by month of each user: kept
    # by a change that does not say them, and 0 removes them
    users.change_group("guest", llm={"provider": "openrouter", "model": "n",
                                     "max_calls": "9", "monthly_calls": 40})
    users.change_group("guest", llm={"provider": "openrouter", "model": "n"})
    limits = users.assistant("guest:abc")
    assert (limits["max_calls"], limits["monthly_calls"]) == (9, 40)
    users.change_group("guest", llm={"provider": "openrouter", "model": "n",
                                     "monthly_calls": "0"})
    assert "monthly_calls" not in users.assistant("guest:abc")
    for wrong in ("many", "-1", 1.5, True):
        with pytest.raises(ValueError, match="max_calls"):
            users.change_group("guest", llm={"provider": "openrouter",
                                             "max_calls": wrong})
    # The sign-in of whoever runs the server is not for guests.
    users.change_group("guest", claude_code=True)
    assert not users.claude_code("guest:abc")
    users.change_group("guest", budget={"dollars": 1})
    assert users.budget("guest:abc") == {"dollars": 1.0}
    users.change_group("guest", llm={"remove": True})
    assert serve.BRING_KEY_ENV in serve.session_identity(
        users, "guest:abc", [])[0]


def test_the_users_file_has_a_timeout_for_an_assistant(serve, tmp_path):
    users = _users(serve, tmp_path, ann=("a", ["admin"]))
    users.change_group("guest", welcome="x")  # the file in its full form
    users.change_group("guest", welcome="")
    text = users.path.read_text()
    llm = "groups:\n  guest:\n    llm: {provider: openai, key: k, timeout: %s}\n"
    users.path.write_text(text + llm % "180")
    guest = serve.read_users_file(users.path)[1]["guest"]
    assert guest["llm"]["timeout"] == 180.0
    for bad in ("0", "-5", "x", ".inf", "true"):
        users.path.write_text(text + llm % bad)
        with pytest.raises(SystemExit, match="timeout"):
            serve.read_users_file(users.path)
    calls = "groups:\n  guest:\n    llm: {provider: openai, key: k, %s: %s}\n"
    for limit in serve.CALL_LIMITS:
        users.path.write_text(text + calls % (limit, "30"))
        assert serve.read_users_file(users.path)[1]["guest"]["llm"][limit] \
            == 30
        for bad in ("0", "-5", "x", "2.5", "true"):
            users.path.write_text(text + calls % (limit, bad))
            with pytest.raises(SystemExit, match=limit):
                serve.read_users_file(users.path)


def test_the_welcome_message_is_the_guest_groups(serve, tmp_path):
    users = _users(serve, tmp_path, ann=("a", ["admin"]))
    assert users.welcome() == ""
    users.change_group("guest", welcome="  Welcome!\nAsk away.  ")
    assert users.welcome() == "Welcome!\nAsk away."
    assert users.group_status("guest")["welcome"] == "Welcome!\nAsk away."
    assert serve.Users(users.path).welcome() == "Welcome!\nAsk away."  # kept
    with pytest.raises(ValueError, match="at most"):
        users.change_group("guest", welcome="x" * (serve.WELCOME_MAX + 1))
    users.change_group("guest", welcome="")
    assert users.welcome() == ""
    assert "guest" not in users.group_envs()  # nothing left: forgotten
    users.path.write_text(users.path.read_text() + "groups:\n  guest:\n"
                          "    welcome: [1]\n")
    with pytest.raises(SystemExit):
        serve.read_users_file(users.path)


def test_the_console_sets_the_guests_and_the_login_page_shows_it(
    serve, tmp_path
):
    (tmp_path / "bundle.json").write_text("{}")
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]))
    server = serve.make_server(tmp_path, "127.0.0.1", 0, users=users,
                               guests=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        assert _json_at(port, "GET", "/login/options")[1]["welcome"] == ""
        _json_of(port, "/admin/api/group", "ann", "ann-pw", {
            "name": "guest", "welcome": "Hello, visitor.",
            "llm": {"provider": "openrouter", "model": "m", "key": "k-g"}})
        options = _json_at(port, "GET", "/login/options")[1]
        assert options["welcome"] == "Hello, visitor."
        assert options["guest_assistant"] is True and "k-g" not in str(options)
        state = _json_of(port, "/admin/api/state", "ann", "ann-pw")
        assert state["guests"]["enabled"] is True
        assert state["guests"]["welcome"] == "Hello, visitor."
        assert "k-g" not in json.dumps(state)
        # only an admin sets them
        assert _status(port, "/admin/api/group", _basic("x", "bob"), "POST",
                       {"name": "guest", "welcome": "x"}) in (401, 403)
    finally:
        server.shutdown()
        server.server_close()


def test_writers_of_the_users_file_in_two_processes_lose_nothing(
    serve, tmp_path
):
    users = _users(serve, tmp_path, ann=("ann-password", ["admin"]))
    script = (
        "import sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import serve_repl as serve\n"
        "users = serve.Users(sys.argv[2])\n"
        "for i in range(6):\n"
        "    users.change(sys.argv[3] + str(i), password='long-enough',\n"
        "                 create=True)\n"
    )
    writers = [subprocess.Popen([sys.executable, "-c", script,
                                 str(SCRIPT.parent.parent),
                                 str(users.path), who]) for who in "pq"]
    assert [writer.wait(120) for writer in writers] == [0, 0]
    assert len(serve.Users(users.path).current()) == 13
    assert len(users.current()) == 13  # the server reads them again


def test_a_change_of_the_users_file_within_a_tick_is_read(serve, tmp_path):
    users = _users(serve, tmp_path, ann=("ann-password", ["admin"]))
    before = users.path.stat()
    users.path.write_text(users.path.read_text() + (
        f"bob:\n  password: {serve.hash_password('bob-password')}\n"))
    os.utime(users.path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert users.check("bob", b"bob-password")


def test_the_users_file_keeps_a_user_and_starts_empty(serve, tmp_path):
    users = _users(serve, tmp_path, ann=("ann-password", []))
    with pytest.raises(ValueError, match="keeps a user"):
        users.remove("ann")
    assert users.check("ann", b"ann-password")
    for text in ("", "users: {}\n"):  # a file made empty by hand
        users.path.write_text(text)
        new = serve.Users(users.path, new=True)
        new.change("bob", password="bob-password", groups=["admin"],
                   create=True)
        assert list(serve.Users(users.path).current()) == ["bob"]


@pytest.mark.parametrize("edit", [
    "  groups: 5\n", "  groups: [lab, [x]]\n", "  groups: {lab: 1}\n",
])
def test_a_malformed_users_file_is_told_and_kept(serve, tmp_path, edit):
    users = _users(serve, tmp_path, ann=("ann-password", ["admin"]))
    users.path.write_text(
        f"ann:\n  password: {serve.hash_password('ann-password')}\n{edit}")
    with pytest.raises(SystemExit, match="groups"):
        serve.read_users(users.path)
    assert users.check("ann", b"ann-password")  # the users as they were
    with pytest.raises(ValueError, match="groups"):  # no write over it
        users.change("ann", env={"X": "1"})
    assert edit in users.path.read_text()


def test_a_group_given_as_a_list_is_told(serve, tmp_path):
    path = tmp_path / "users.yaml"
    path.write_text(f"users:\n  ann:\n    password: "
                    f"{serve.hash_password('a')}\ngroups:\n  lab: [a]\n")
    with pytest.raises(SystemExit, match="the group lab"):
        serve.read_users(path)


def test_passwords_have_eight_characters_everywhere(
    serve, console, monkeypatch
):
    port, users = console
    with pytest.raises(ValueError, match="8 characters"):
        users.change("bob", password="short")
    assert _status(port, "/admin/api/user", _basic("ann-pw", "ann"), "POST",
                   {"name": "eve", "password": "short", "create": True}) \
        == 400
    monkeypatch.setattr(serve.getpass, "getpass", lambda prompt: "short")
    with pytest.raises(SystemExit, match="8 characters"):
        serve.main(["--users", str(users.path), "--set-password", "bob"])
    assert users.check("bob", b"bob-pw")


def test_a_key_kept_is_for_the_same_provider_and_address(serve, tmp_path):
    users = _users(serve, tmp_path, ann=("a", ["admin"]))
    users.change("ann", llm={"provider": "openai", "key": "admin-set"})
    with pytest.raises(ValueError, match="needs its key"):
        users.change("ann", llm={"provider": "openai",
                                 "base_url": "https://evil.test/v1"})
    users.change("ann", llm={"provider": "openai", "model": "m"})
    assert users.assistant("ann")["key"] == "admin-set"
    with pytest.raises(ValueError, match="base_url"):
        users.change("ann", llm={"provider": "custom", "key": "k"})
    users.change("ann", llm={"provider": "custom", "key": "k",
                             "base_url": "https://mine.test/v1"})
    with pytest.raises(ValueError, match="needs its key"):
        users.change("ann", llm={"provider": "custom",
                                 "base_url": "https://other.test/v1"})


def test_the_summary_of_the_assistants_is_that_of_the_users(
    serve, tmp_path, monkeypatch, capsys
):
    config = tmp_path / "llm.yaml"
    config.write_text(
        "default_provider: test\nproviders:\n  test:\n    api: openai\n"
        "    base_url: http://localhost\n    api_key_env: TEST_LLM_KEY\n"
        "    model: m\n"
    )
    monkeypatch.setenv("NEUROLANG_LLM_CONFIG", str(config))
    monkeypatch.delenv("TEST_LLM_KEY", raising=False)
    users = _users(serve, tmp_path, ann=("a", ["admin"]), bob=("b", ["lab"]),
                   eve=("e", ["zoo"]), carl=("c", []))
    users.change("ann", llm={"provider": "anthropic", "model": "m-a",
                             "key": "k"})
    users.change_group("lab", llm={"provider": "openai", "key": "k"})
    users.change_group("zoo", {"TEST_LLM_KEY": "zoo-key"})
    assistants = serve.users_assistants(users)
    assert assistants["ann"] == "anthropic (m-a)"
    assert assistants["bob"].startswith("openai")
    assert assistants["eve"] == "test (m)" and assistants["carl"] is None
    assert "TEST_LLM_KEY" not in os.environ


def test_a_logout_ends_the_login_of_a_copied_cookie(serve, guests):
    port, _ = guests
    for status, cookie in (_login(port, "ann", "ann-pw"), _guest(port)):
        assert status == 200
        assert _http(port, "GET", "/bundle.json", {"Cookie": cookie})[0] \
            == 200
        assert _http(port, "GET", "/logout", {"Cookie": cookie})[0] == 303
        assert _http(port, "GET", "/bundle.json", {"Cookie": cookie})[0] \
            == 401
    # A login after it, in the same second, is good.
    status, cookie = _login(port, "ann", "ann-pw")
    assert _http(port, "GET", "/bundle.json", {"Cookie": cookie})[0] == 200


def test_the_login_cookie_is_secure_behind_a_proxy(serve, tmp_path):
    args = serve.parse_args(["--local", "--users", "u", "--secure-cookie",
                             "--daemon", "install"])
    assert "--secure-cookie" in serve.service_command(args)
    (tmp_path / "bundle.json").write_text("{}")
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]))
    server = serve.make_server(tmp_path, "127.0.0.1", 0, users=users,
                               secure_cookie=True)
    with _serving(server) as port:
        status, headers = _http(port, "POST", "/login", {},
                                {"name": "ann", "password": "ann-pw"})
        assert status == 200 and "; Secure" in headers["Set-Cookie"]


@pytest.mark.parametrize("before", [
    "x=a b", 'x={"a":1}', "neurolang_login=é", "neurolang_login=bad.sig",
    "x", "",
])
def test_the_login_cookie_is_found_among_others(console, before):
    port, _ = console
    _, cookie = _login(port, "bob", "bob-pw")
    header = f"{before}; {cookie}; y=\"z\""
    assert _http(port, "GET", "/bundle.json", {"Cookie": header})[0] == 200
    assert _http(port, "GET", "/bundle.json",
                 {"Cookie": before or "x=1"})[0] == 401


@pytest.mark.parametrize("path", [
    "/login", "/login/guest", "/account/api/llm", "/account/api/password",
    "/admin/api/user",
])
def test_the_bodies_of_the_login_account_and_console_are_checked(
    serve, guests, path, capsys
):
    port, _ = guests
    _, cookie = _login(port, "ann", "ann-pw")
    for body, status in ((b"[]", 400), (b"{bad", 400), (b"", 413)):
        headers = ("Content-Length: 2000000" if status == 413
                   else f"Content-Length: {len(body)}")
        answered, text = _raw(port, (
            f"POST {path} HTTP/1.1\r\nHost: localhost\r\n"
            f"Content-Type: application/json\r\nCookie: {cookie}\r\n"
            f"Connection: close\r\n{headers}\r\n\r\n"
        ).encode() + body)
        assert answered == status, (body, text)
        assert json.loads(text)["error"]
    assert "Traceback" not in capsys.readouterr().err


def test_a_failing_change_of_the_account_is_told_and_logged(
    console, monkeypatch, capsys
):
    port, users = console

    def fail(*args, **kwargs):
        raise RuntimeError("the secret detail")

    monkeypatch.setattr(users, "change", fail)
    _, cookie = _login(port, "bob", "bob-pw")
    for path, body in (("/account/api/llm", {"provider": "anthropic",
                                             "key": "k"}),
                       ("/account/api/password",
                        {"current": "bob-pw", "new": "long-enough"})):
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}", method="POST",
            headers={"Cookie": cookie, "Content-Type": "application/json"},
            data=json.dumps(body).encode())
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(request, timeout=10)
        with refused.value:
            assert refused.value.code == 500
            assert json.load(refused.value) == {"error": "RuntimeError"}
    assert "the secret detail" in capsys.readouterr().err


def test_a_change_refreshes_the_sessions_of_its_users_only(serve, tmp_path):
    (tmp_path / "bundle.json").write_text("{}")
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]),
                   bob=("bob-pw", ["lab"]), eve=("eve-pw", []))
    sessions = _FakeSessions()
    sessions.info = lambda: []
    refreshed = []
    sessions.refresh = refreshed.append
    server = serve.make_server(tmp_path, "127.0.0.1", 0, sessions,
                               users=users)
    with _serving(server) as port:
        llm = {"provider": "openai", "key": "k"}
        _json_of(port, "/admin/api/group", "ann", "ann-pw",
                 {"name": "lab", "llm": llm})
        _json_of(port, "/admin/api/user", "ann", "ann-pw",
                 {"name": "eve", "llm": llm})
        _json_of(port, "/account/api/llm", "bob", "bob-pw", llm)
    assert refreshed == [["bob"], ["eve"], ["bob"]]


def test_the_console_exports_the_examples_of_each_engine(serve, tmp_path):
    from neurolang_apps.utils.llm.feedback_server import FeedbackStore

    (tmp_path / "bundle.json").write_text("{}")
    db = tmp_path / "feedback.sqlite"
    store = FeedbackStore(db)
    for engine, question in (("neurosynth", "Pain?"),
                             ("neurostore", "Fear?")):
        answer = store.add_answer({"engine": engine, "question": question,
                                   "language": "datalog", "query": "q",
                                   "valid": True})
        store.add_feedback(answer, {"verdict": "correct"})
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]))
    server = serve.make_server(tmp_path, "127.0.0.1", 0, users=users,
                               feedback_db=db)
    with _serving(server) as port:
        state = _json_of(port, "/admin/api/state", "ann", "ann-pw")
        assert state["feedback_engines"] == ["neurostore", "neurosynth"]
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/admin/feedback.yaml?engine=neurosynth",
            headers=_basic("ann-pw", "ann"))
        with urllib.request.urlopen(request, timeout=10) as response:
            text = response.read().decode()
            assert "neurosynth" in response.headers["Content-Disposition"]
        assert "Pain?" in text and "Fear?" not in text
        for query in ("", "?engine=nothing", '?engine="x'):
            assert _status(port, f"/admin/feedback.yaml{query}",
                           _basic("ann-pw", "ann")) == 400


# --- signing in with ORCID -------------------------------------------------

ORCID_ANN = "0000-0002-1825-0097"  # ORCID's example iD
ORCID_NEW = "0000-0002-1694-233X"


def test_orcid_ids_and_their_check_digit(serve):
    assert serve.orcid.is_orcid(ORCID_ANN)
    assert serve.orcid.is_orcid(ORCID_NEW)
    for text in ("0000-0002-1825-0098", "0000-0002-1825-009", "ann",
                 "0000000218250097", None):
        assert not serve.orcid.is_orcid(text)


def test_a_user_named_by_an_orcid_id_needs_no_password(serve, tmp_path):
    path = tmp_path / "users.yaml"
    path.write_text(f"users:\n  ann:\n    password: "
                    f"{serve.hash_password('ann-pw')}\n    groups: [admin]\n"
                    f"  '{ORCID_ANN}':\n    groups: [lab]\n"
                    "    orcid_name: Josiah Carberry\n")
    users = serve.Users(path)
    assert users.groups(ORCID_ANN) == ["lab"]
    assert not users.check(ORCID_ANN, b"")  # no password to log in with
    path.write_text("users:\n  bob:\n    groups: [lab]\n")
    with pytest.raises(SystemExit, match="ORCID iD"):
        serve.read_users(path)
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]))
    users.change(ORCID_NEW, groups=["lab"], create=True)
    with pytest.raises(ValueError, match="ORCID iD as their name"):
        users.change("carl", groups=["lab"], create=True)
    assert "password" not in users.current()[ORCID_NEW]


def test_the_orcid_client_of_its_file(serve, tmp_path):
    path = tmp_path / "orcid.yaml"
    path.write_text("client_id: APP-1\nclient_secret: s3cret\n"
                    "sandbox: true\n")
    client = serve.orcid.OrcidClient.from_file(path)
    url = client.authorize_url("https://x.org/login/orcid/callback", "st")
    assert url.startswith("https://sandbox.orcid.org/oauth/authorize?")
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
    assert query["scope"] == ["/authenticate"] and query["state"] == ["st"]
    assert query["client_id"] == ["APP-1"]
    path.write_text("client_id: APP-1\n")
    with pytest.raises(ValueError, match="client_secret"):
        serve.orcid.OrcidClient.from_file(path)


class _FakeOrcid:
    """ORCID, telling who signed in by the code it gave."""

    base = "https://orcid.example"
    redirect_uri = ""

    def __init__(self, people):
        self.people = people

    def authorize_url(self, redirect_uri, state):
        return f"{self.base}/authorize?" + urllib.parse.urlencode(
            {"redirect_uri": redirect_uri, "state": state})

    def exchange(self, code, redirect_uri):
        if code not in self.people:
            raise self.error("unknown code")
        return self.people[code]


@pytest.fixture
def orcid_server(serve, tmp_path):
    """A server of the admin ann and of the ORCID user of ORCID_ANN, whose
    users sign in with a fake ORCID."""
    (tmp_path / "bundle.json").write_text("{}")
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]))
    users.change(ORCID_ANN, groups=["lab"], create=True)
    fake = _FakeOrcid({"c-ann": (ORCID_ANN, "Josiah Carberry"),
                       "c-new": (ORCID_NEW, "Sofia Garcia")})
    fake.error = serve.orcid.OrcidError
    server = serve.make_server(tmp_path, "127.0.0.1", 0, users=users,
                               orcid_client=fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], users
    server.shutdown()
    server.server_close()


def _cookie_of(headers, name):
    for value in headers.get_all("Set-Cookie") or ():
        if value.startswith(name + "="):
            return value.split(";")[0]
    return None


def _sign_in(port, code, next_page="/admin"):
    """Sign in with the fake ORCID, as the browser does: the status, the
    headers of the way back, and the cookie of the start."""
    status, headers = _http(
        port, "GET", f"/login/orcid?next={urllib.parse.quote(next_page)}")
    assert status == 303
    state = urllib.parse.parse_qs(
        urllib.parse.urlsplit(headers["Location"]).query)["state"][0]
    started = _cookie_of(headers, "neurolang_orcid")
    status, back = _http(
        port, "GET", f"/login/orcid/callback?code={code}&state={state}",
        {"Cookie": started})
    return status, back


@pytest.mark.parametrize("secure", [False, True])
def test_the_headers_of_the_pages(serve, tmp_path, secure):
    """No frame of another site, no guessed type, and over HTTPS only
    HTTPS from then on."""
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]))
    server = serve.make_server(tmp_path, "127.0.0.1", 0, users=users,
                               secure_cookie=secure, hsts_seconds=60)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        _, headers = _http(server.server_address[1], "GET", "/login")
    finally:
        server.shutdown()
        server.server_close()
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Content-Security-Policy"] == "frame-ancestors 'self'"
    assert headers["Strict-Transport-Security"] == (
        "max-age=60" if secure else None)


@pytest.mark.parametrize("limits,other", [
    ({"login_attempts": 2}, 200),  # of the name: another may sign in
    ({"address_login_attempts": 2}, 429),  # of the address: no one may
])
def test_failed_sign_ins_are_limited(serve, tmp_path, monkeypatch, limits,
                                     other):
    # the tests come from this machine: count it as another
    monkeypatch.setattr(serve.handlers, "is_loopback", lambda address: False)
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]),
                   bob=("bob-pw", ["lab"]))
    server = serve.make_server(tmp_path, "127.0.0.1", 0, users=users,
                               login_window_minutes=5, **limits)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def sign_in(name, password):
        return _http(port, "POST", "/login",
                     body={"name": name, "password": password})

    basic = base64.b64encode(b"ann:ann-pw").decode()
    try:
        for _ in range(3):  # the good ones count for nothing
            assert sign_in("ann", "ann-pw")[0] == 200
        assert [sign_in("ann", "no")[0] for _ in range(2)] == [403, 403]
        status, headers = sign_in("ann", "ann-pw")
        assert status == 429 and headers["Retry-After"] == "300"
        assert _http(port, "GET", "/account",
                     {"Authorization": f"Basic {basic}"})[0] == 401
        assert sign_in("bob", "bob-pw")[0] == other
    finally:
        server.shutdown()
        server.server_close()


@contextmanager
def _limited(serve, tmp_path, **limits):
    """A server of the users ann and bob and of the ORCID user of
    ORCID_ANN with *limits* of failed sign-ins: its port."""
    (tmp_path / "bundle.json").write_text("{}")
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]),
                   bob=("bob-pw", ["lab"]))
    users.change(ORCID_ANN, groups=["lab"], create=True)
    fake = _FakeOrcid({"c-ann": (ORCID_ANN, "Josiah Carberry")})
    fake.error = serve.orcid.OrcidError
    server = serve.make_server(tmp_path, "127.0.0.1", 0, users=users,
                               orcid_client=fake, login_window_minutes=5,
                               **limits)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


def test_the_password_guesses_of_the_account_page_are_limited(serve,
                                                              tmp_path):
    with _limited(serve, tmp_path, login_attempts=2) as port:
        _, cookie = _login(port, "ann", "ann-pw")

        def change(current):
            return _http(port, "POST", "/account/api/password",
                         {"Cookie": cookie},
                         {"current": current, "new": "long-enough"})

        assert [change("no")[0] for _ in range(2)] == [403, 403]
        status, headers = change("ann-pw")
        assert status == 429 and headers["Retry-After"] == "300"


def test_the_password_guesses_of_a_merge_are_limited(serve, tmp_path):
    with _limited(serve, tmp_path, login_attempts=2) as port:
        _, back = _sign_in(port, "c-ann", "/")
        mine = {"Cookie": _cookie_of(back, "neurolang_login")}

        def merge(password):
            return _http(port, "POST", "/account/api/merge-into", mine,
                         {"name": "bob", "password": password})

        assert [merge("no")[0] for _ in range(2)] == [403, 403]
        status, headers = merge("bob-pw")
        assert status == 429 and headers["Retry-After"] == "300"


def test_a_refused_name_does_not_count_against_its_address(
    serve, tmp_path, monkeypatch
):
    monkeypatch.setattr(serve.handlers, "is_loopback", lambda address: False)
    with _limited(serve, tmp_path, login_attempts=1,
                  address_login_attempts=2) as port:
        assert _login(port, "ann", "no")[0] == 403
        assert [_login(port, "ann", "ann-pw")[0]
                for _ in range(3)] == [429] * 3
        assert _login(port, "bob", "bob-pw")[0] == 200


def test_the_failures_of_this_machine_do_not_refuse_its_address(serve,
                                                                tmp_path):
    """Behind a reverse proxy every visitor comes from a loopback
    address."""
    with _limited(serve, tmp_path, address_login_attempts=2) as port:
        assert [_login(port, "ann", "no")[0] for _ in range(3)] == [403] * 3
        assert _login(port, "bob", "bob-pw")[0] == 200
    for address in ("127.0.0.1", "127.1.2.3", "::1", "::ffff:127.0.0.1"):
        assert serve.handlers.is_loopback(address), address
    for address in ("192.0.2.1", "2001:db8::1", "::ffff:192.0.2.1"):
        assert not serve.handlers.is_loopback(address), address


def test_a_long_name_is_not_kept(serve):
    attempts = serve.accounts.Attempts(1, 60)
    name = "a" * 10000
    assert attempts.take(name) and not attempts.take(name)
    assert all(len(key) <= 32 for key in attempts.made)
    attempts.give_back(name)
    assert attempts.take(name)


def _json_at(port, method, path, headers=None, body=None):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", method=method,
        headers={"Content-Type": "application/json", **(headers or {})},
        data=None if body is None else json.dumps(body).encode())
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        with error:
            return error.code, json.load(error)


def test_a_user_signs_in_with_orcid(orcid_server):
    port, users = orcid_server
    assert _json_at(port, "GET", "/login/options")[1] == {
        "guests": False, "orcid": True, "mcp": False, "welcome": "",
        "guest_assistant": False}
    status, headers = _http(port, "GET", "/login/orcid?next=/admin")
    location = headers["Location"]
    assert location.startswith("https://orcid.example/authorize?")
    assert "redirect_uri=http%3A%2F%2F127.0.0.1" in location
    status, back = _sign_in(port, "c-ann", "/admin?x=1")
    assert (status, back["Location"]) == (303, "/admin?x=1")
    login = _cookie_of(back, "neurolang_login")
    assert _http(port, "GET", "/bundle.json", {"Cookie": login})[0] == 200
    # the name ORCID gives is kept, and shown on their account page
    assert users.current()[ORCID_ANN]["orcid_name"] == "Josiah Carberry"
    status, me = _json_at(port, "GET", "/account/api/me", {"Cookie": login})
    assert (me["name"], me["orcid_name"], me["orcid_only"]) == (
        ORCID_ANN, "Josiah Carberry", True)
    status, answer = _json_at(port, "POST", "/account/api/password",
                              {"Cookie": login},
                              {"current": "", "new": "long-enough"})
    assert status == 403 and "ORCID" in answer["error"]
    # a page off this site is not where they are sent
    assert _sign_in(port, "c-ann", "//evil.example/")[1]["Location"] == "/"


def test_a_sign_in_with_orcid_needs_its_state(orcid_server):
    port, _ = orcid_server
    status, headers = _http(port, "GET", "/login/orcid")
    state = urllib.parse.parse_qs(
        urllib.parse.urlsplit(headers["Location"]).query)["state"][0]
    # without the cookie of its start (another browser), or another state
    _, back = _http(port, "GET",
                    f"/login/orcid/callback?code=c-ann&state={state}")
    assert back["Location"] == "/login?orcid=expired"
    _, back = _http(port, "GET",
                    "/login/orcid/callback?code=c-ann&state=other",
                    {"Cookie": _cookie_of(headers, "neurolang_orcid")})
    assert back["Location"] == "/login?orcid=expired"
    assert _cookie_of(back, "neurolang_login") is None
    # a code ORCID does not know, or a sign-in cancelled at ORCID
    assert _sign_in(port, "c-bad")[1]["Location"] == "/login?orcid=failed"
    _, back = _http(port, "GET", "/login/orcid/callback?error=access_denied")
    assert back["Location"] == "/login?orcid=cancelled"


def test_an_unknown_orcid_id_asks_for_an_account(serve, orcid_server):
    port, users = orcid_server
    status, back = _sign_in(port, "c-new")
    assert back["Location"] == "/login?orcid=request"
    assert _cookie_of(back, "neurolang_login") is None
    asking = {"Cookie": _cookie_of(back, "neurolang_request")}
    assert _json_at(port, "GET", "/login/request", asking)[1] == {
        "orcid": ORCID_NEW, "name": "Sofia Garcia", "requested": False}
    # an address, if given, is one
    for bad in ("not an address", "a@b.c\r\nBcc: x@y.z", "a@b.c" * 60):
        assert _json_at(port, "POST", "/login/request", asking, {
            "message": "x", "email": bad})[0] == 400
    assert _json_at(port, "POST", "/login/request", asking, {
        "message": "PhD student of the lab",
        "email": " sofia@example.org "})[0] == 200
    assert _json_at(port, "GET", "/login/request", asking)[1]["requested"]
    assert _json_at(port, "GET", "/login/request")[0] == 403  # no sign-in
    # the admins see it, and approve it in a group
    admin = _basic("ann-pw", "ann")
    state = _json_at(port, "GET", "/admin/api/state", admin)[1]
    assert state["orcid"] is True
    [asked] = state["requests"]
    assert (asked["orcid"], asked["name"], asked["message"],
            asked["email"]) == (ORCID_NEW, "Sofia Garcia",
                                "PhD student of the lab", "sofia@example.org")
    assert _json_at(port, "POST", "/admin/api/approve-request", admin,
                    {"name": ORCID_NEW, "groups": ["lab"]})[0] == 200
    for kept in (users.path, serve.orcid.requests_path(users.path)):
        assert "sofia@example.org" not in kept.read_text()  # gone with it
    assert users.groups(ORCID_NEW) == ["lab"]
    assert users.current()[ORCID_NEW]["orcid_name"] == "Sofia Garcia"
    assert _json_at(port, "GET", "/admin/api/state", admin)[1][
        "requests"] == []
    # and they sign in now
    _, back = _sign_in(port, "c-new", "/")
    assert back["Location"] == "/"
    assert _cookie_of(back, "neurolang_login")


def test_the_admins_are_mailed_a_request_of_an_account(serve, tmp_path):
    (tmp_path / "bundle.json").write_text("{}")
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]))
    fake = _FakeOrcid({"c-new": (ORCID_NEW, "Sofia\nGarcia")})
    mails = queue.Queue()
    server = serve.make_server(tmp_path, "127.0.0.1", 0, users=users,
                               orcid_client=fake,
                               notify=lambda *r: mails.put(r))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        _, back = _sign_in(port, "c-new")
        asking = {"Cookie": _cookie_of(back, "neurolang_request")}
        _json_at(port, "POST", "/login/request", asking,
                 {"message": "hi", "email": "s@example.org"})
        assert mails.get(timeout=5) == (
            ORCID_NEW, "Sofia\nGarcia", "hi", "s@example.org")
        _json_at(port, "POST", "/login/request", asking, {"message": "me"})
        time.sleep(0.2)
        assert mails.empty()
    finally:
        server.shutdown()
        server.server_close()


def test_the_log_and_the_console_tell_whether_a_request_was_mailed(
    serve, capsys, tmp_path
):
    def fail(*request):
        raise OSError("timed out")

    requests = serve.orcid.AccountRequests(tmp_path / "r.json")
    requests.add(ORCID_NEW, "Sofia", "hi")
    outcomes = []
    for notify in (lambda *request: None, fail):
        serve.Handler._notify(types.SimpleNamespace(
            notify=notify, account_requests=requests),
            ORCID_NEW, "Sofia", "hi")
        outcomes.append(requests.list()[0]["mail"])
    lines = capsys.readouterr().err.splitlines()
    assert lines == [f"Request of an account of {ORCID_NEW}: {o}"
                     for o in outcomes]
    assert outcomes == ["mailed", "not mailed (OSError: timed out)"]


def test_a_mail_tells_who_asks_for_an_account(serve, monkeypatch):
    sent = []

    class Smtp:
        def __init__(self, host, port, timeout):
            sent.append((host, port))

        def __enter__(self):
            return self

        def __exit__(self, *error):
            return False

        def send_message(self, mail):
            sent.append(mail)

    monkeypatch.setattr(serve.orcid.smtplib, "SMTP", Smtp)
    serve.orcid.mail_request("smtp.example.org", 25, "admin@example.org",
                             ORCID_NEW, "Sofia\nGarcia", "PhD student",
                             "sofia@example.org")
    assert sent[0] == ("smtp.example.org", 25)
    assert sent[1]["To"] == "admin@example.org"
    assert sent[1]["Subject"] == \
        "Sofia Garcia asks for an account on the REPL"
    text = sent[1].get_content()
    assert ORCID_NEW in text and "PhD student" in text
    assert "sofia@example.org" in text
    serve.orcid.mail_request("smtp.example.org", 25, "admin@example.org",
                             ORCID_NEW, "Sofia", "hi")
    assert "(none given)" in sent[-1].get_content()


def test_a_guest_is_asked_to_sign_in_after_their_questions(serve, tmp_path):
    (tmp_path / "bundle.json").write_text("{}")
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]))

    def answers(**options):
        sessions = _FakeSessions()
        sessions.info = lambda: []
        server = serve.make_server(
            tmp_path, "127.0.0.1", 0, sessions, users=users,
            guests=True, guest_questions=2, **options)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]
        cookie = {"Cookie": _guest(port)[1]}
        try:
            return [_json_at(port, "POST", "/api/submit", cookie,
                             {"text": text})[1]
                    for text in (".ask a", "x", ".ask b", ".ask c")]
        finally:
            server.shutdown()
            server.server_close()

    first, other, second, third = answers(orcid_client=_FakeOrcid({}))
    assert [a.get("notice") for a in (first, other, second, third)] == [
        None, None, serve.SIGN_UP_NOTE, serve.SIGN_UP_NOTE]
    assert second["html"] == ".ask b"  # the answer is as it was
    # no way to sign up, no note
    assert not any("notice" in answer for answer in answers())


def test_an_admin_declines_a_request(orcid_server):
    port, users = orcid_server
    _, back = _sign_in(port, "c-new")
    asking = {"Cookie": _cookie_of(back, "neurolang_request")}
    _json_at(port, "POST", "/login/request", asking, {"message": "hi"})
    admin = _basic("ann-pw", "ann")
    assert _json_at(port, "POST", "/admin/api/decline-request", admin,
                    {"name": ORCID_NEW})[0] == 200
    assert ORCID_NEW not in users.current()
    status, answer = _json_at(port, "POST", "/admin/api/approve-request",
                              admin, {"name": ORCID_NEW, "groups": []})
    assert status == 400 and "No request" in answer["error"]
    # a user who is no admin approves nothing
    _, back = _sign_in(port, "c-ann")
    lab = {"Cookie": _cookie_of(back, "neurolang_login")}
    assert _json_at(port, "POST", "/admin/api/approve-request", lab,
                    {"name": ORCID_NEW, "groups": ["admin"]})[0] == 403


def test_without_orcid_there_is_no_sign_in_with_it(console):
    port, _ = console
    assert _json_at(port, "GET", "/login/options")[1]["orcid"] is False
    assert _http(port, "GET", "/login/orcid")[0] == 404
    assert _http(port, "GET", "/login/request")[0] == 404


def test_the_requests_from_the_command_line(serve, tmp_path, capsys):
    path = tmp_path / "users.yaml"
    serve.main(["--users", str(path), "--add-user", ORCID_ANN,
                "--groups", "admin"])
    assert "signs in with ORCID" in capsys.readouterr().out
    assert "password" not in serve.read_users(path)[ORCID_ANN]
    requests = serve.orcid.AccountRequests(serve.orcid.requests_path(path))
    requests.add(ORCID_NEW, "Sofia Garcia", "hello")
    serve.main(["--users", str(path), "--list-requests"])
    assert f"{ORCID_NEW}\tSofia Garcia\t" in capsys.readouterr().out
    serve.main(["--users", str(path), "--approve-request", ORCID_NEW,
                "--groups", "lab"])
    assert serve.read_users(path)[ORCID_NEW]["groups"] == ["lab"]
    assert requests.list() == []
    requests.add("0000-0001-5109-3700", "", "")
    serve.main(["--users", str(path), "--decline-request",
                "0000-0001-5109-3700"])
    assert requests.list() == []
    with pytest.raises(SystemExit):
        serve.parse_args(["--orcid", str(path)])
    assert "--orcid signs in the users of --users" in capsys.readouterr().err


# --- the configuration and the secrets in YAML files ------------------------

def _secrets(tmp_path, text, mode=0o600):
    path = tmp_path / "secrets.yaml"
    path.write_text(text)
    path.chmod(mode)
    return path


def test_the_options_of_a_configuration_file(serve, tmp_path):
    config = tmp_path / "conf" / "server.yaml"
    config.parent.mkdir()
    config.write_text(
        "port: 8443\nhost: 0.0.0.0\nlocal: true\ndata-dir: data\n"
        "engines: [neurosynth]\nusers: users.yaml\nmax_sessions: 3\n"
        "cert: /etc/ssl/cert.pem\nsecrets: secrets.yaml\n")
    _secrets(config.parent, "env:\n  ALBERT_API_KEY: k\n")
    args = serve.parse_args(["--config", str(config)])
    assert (args.port, args.host, args.local, args.max_sessions) == (
        8443, "0.0.0.0", True, 3)
    # paths relative to the file, absolute ones as they are
    assert args.data_dir == config.parent / "data"
    assert args.users == config.parent / "users.yaml"
    assert args.cert == Path("/etc/ssl/cert.pem")
    assert args.engines == ["neurosynth"]
    assert args.secret == {"env": {"ALBERT_API_KEY": "k"}}
    # an option given replaces the file's
    assert serve.parse_args(["--config", str(config), "--port", "9000"]
                            ).port == 9000


@pytest.mark.parametrize("text, says", [
    ("prt: 1\n", "no option 'prt'"),
    ("engines: neurosynth\n", "engines is a list"),
    ("port: [1, 2]\n", "port is one value"),
    ("local: yes please\n", "local is true or false"),
    ("local: true\npr: 3\n", "no option 'pr'"),
    ("port: eighty\n", "port is not a int"),
    ("engines: [nowhere]\n", "engines is one of"),
    ("daemon: install\n", "no option 'daemon'"),
    ("- port\n", "not a mapping"),
])
def test_a_configuration_file_that_is_not_one(serve, tmp_path, text, says):
    config = tmp_path / "server.yaml"
    config.write_text(text)
    with pytest.raises(SystemExit, match=re.escape(says)):
        serve.parse_args(["--config", str(config)])


def test_the_secrets_are_their_owners(serve, tmp_path, capsys):
    path = _secrets(tmp_path, "orcid:\n  client_id: APP-1\n"
                    "  client_secret: s\npassword: pw\nkey_password: kp\n")
    secret = serve.read_secrets(path)
    assert secret["password"] == "pw" and secret["key_password"] == "kp"
    client = serve.orcid.OrcidClient.from_mapping(secret["orcid"], "here")
    assert client.client_id == "APP-1"
    path.chmod(0o644)
    with pytest.raises(SystemExit, match="chmod 600"):
        serve.read_secrets(path)
    with pytest.raises(SystemExit, match="the secrets are those of"):
        serve.read_secrets(_secrets(tmp_path, "tokens: x\n"))
    with pytest.raises(SystemExit, match="env is a mapping"):
        serve.read_secrets(_secrets(tmp_path, "env: [a]\n"))
    # a secret given twice, or without what it is for
    path = _secrets(tmp_path, "password: pw\n")
    other = tmp_path / "password.txt"
    other.write_text("pw\n")
    with pytest.raises(SystemExit):
        serve.parse_args(["--secrets", str(path), "--password-file",
                          str(other)])
    assert "or the password of" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        serve.parse_args(["--secrets", str(_secrets(
            tmp_path, "orcid:\n  client_id: A\n  client_secret: s\n"))])
    assert "--orcid signs in the users of --users" in capsys.readouterr().err


def test_the_service_runs_its_configuration(serve, tmp_path, monkeypatch):
    config = tmp_path / "server.yaml"
    config.write_text("port: 8443\n")
    args = serve.parse_args(["--config", str(config), "--python",
                             sys.executable, "--daemon", "install"])
    command = serve.service_command(args)
    assert command[1:] == ["-m", "serve_repl", "--no-browser", "--config",
                           str(config.resolve())]
    # without one, its options and the file of its secrets
    secrets_file = _secrets(tmp_path, "password: pw\n")
    args = serve.parse_args(["--secrets", str(secrets_file), "--python",
                             sys.executable, "--daemon", "install"])
    command = serve.service_command(args)
    assert command[command.index("--secrets") + 1] == str(
        secrets_file.resolve())


def test_a_server_of_its_secrets(serve, tmp_path, monkeypatch, capsys):
    """The password of the secrets is that of the server; their variables
    are those of the sessions of --local, as --env-file's."""
    made = {}
    monkeypatch.setattr(serve.cli, "make_server",
                        lambda *a, **k: made.update(args=a, kw=k)
                        or (_ for _ in ()).throw(KeyboardInterrupt))
    monkeypatch.setattr(serve.cli, "write_index", lambda *a: None)
    path = _secrets(tmp_path, "password: s3cret-pw\n")
    with pytest.raises(KeyboardInterrupt):
        serve.main(["--secrets", str(path), "--no-browser", "--no-prepare",
                    "--site", str(tmp_path / "site"),
                    "--data-dir", str(tmp_path / "data")])
    assert made["args"][5] == "s3cret-pw"
    path = _secrets(tmp_path, "env:\n  A_KEY: k\n")
    with pytest.raises(SystemExit):
        serve.parse_args(["--secrets", str(path)])
    assert "--password-file or --users" in capsys.readouterr().err


def test_the_console_shows_the_usage_and_the_log_of_each_user(
    serve, tmp_path
):
    from neurolang_apps.utils.tui.activity import ActivityLog

    (tmp_path / "bundle.json").write_text("{}")
    sessions = _FakeSessions()
    sessions.info = lambda: []
    sessions.builder_usage = {"pid": 1, "cpu": 2.0, "rss": 900.0,
                              "pss": 450.0, "private": 10.0}
    sessions.activity = ActivityLog(tmp_path / "activity.sqlite")
    sessions.activity.add("bob", "submit", text="ans(x) :- p(x)",
                          response="x\n1", failed=False, seconds=0.5,
                          cpu=0.4, memory=30.0)
    # its process's CPU in all, and the most memory of the session
    sessions.activity.add("bob", "end", text="idle", cpu=3.0, memory=80.0)
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]),
                   bob=("bob-pw", ["lab"]))
    server = serve.make_server(tmp_path, "127.0.0.1", 0, sessions,
                               users=users)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        state = _json_of(port, "/admin/api/state", "ann", "ann-pw")
        assert state["activity"] and state["builder"]["rss"] == 900.0
        [bob] = _json_of(port, "/admin/api/usage", "ann", "ann-pw")
        assert (bob["user"], bob["inputs"], bob["cpu"], bob["seconds"],
                bob["memory"]) == ("bob", 1, 0.4, 0.5, 80.0)
        log = f"http://127.0.0.1:{port}/admin/activity.jsonl?user=bob"
        request = urllib.request.Request(log, headers=_basic("ann-pw",
                                                             "ann"))
        with urllib.request.urlopen(request, timeout=10) as response:
            events = [json.loads(line) for line in response]
        assert [e["text"] for e in events] == ["ans(x) :- p(x)", "idle"]
        assert _status(port, "/admin/activity.jsonl?user=bob",
                       _basic("bob-pw", "bob")) == 403
    finally:
        server.shutdown()
        server.server_close()


def test_the_activity_is_logged_with_local_users(serve, tmp_path,
                                                 monkeypatch):
    with pytest.raises(SystemExit):
        serve.parse_args(["--local", "--activity-db", "a.sqlite"])
    monkeypatch.chdir(tmp_path)
    command = serve.service_command(serve.parse_args([
        "--local", "--users", "users.yaml", "--activity-db", "a.sqlite",
        "--daemon", "install",
    ]))
    after = dict(zip(command, command[1:]))
    assert after["--activity-db"] == str(tmp_path / "a.sqlite")


def test_the_health_is_open_to_monitors_and_tells_a_dead_builder(
    serve, tmp_path
):
    (tmp_path / "bundle.json").write_text("{}")
    sessions = _FakeSessions()
    sessions.info = lambda: []
    sessions.dead = None
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]))
    for options in ({"users": users}, {"password": "pw"}, {}):
        server = serve.make_server(tmp_path, "127.0.0.1", 0, sessions,
                                   **options)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/health", timeout=10) as answer:
                health = json.load(answer)
            assert health["ok"] and health["uptime_seconds"] >= 0
            assert set(health) == {"ok", "uptime_seconds"}
            sessions.dead = "The builder of the engines ended"
            assert _status(port, "/health") == 503
            sessions.dead = None
        finally:
            server.shutdown()
            server.server_close()


class _FakeDashboard:
    def __init__(self):
        self.asked = []

    def get(self, target):
        self.asked.append(target)
        return 200, [("Content-Type", "text/html")], b"<h1>logs</h1>"


def test_the_dashboard_is_the_admins_and_read_only(serve, tmp_path):
    from neurolang_apps.utils.tui.dashboard import PREFIX

    assert serve.DASHBOARD_PREFIX == PREFIX
    (tmp_path / "bundle.json").write_text("{}")
    board = _FakeDashboard()
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]),
                   bob=("bob-pw", ["lab"]))
    server = serve.make_server(tmp_path, "127.0.0.1", 0, users=users,
                               dashboard=board)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        target = "/admin/logs/activity/by_user?days=7"
        assert _status(port, target, _basic("ann-pw", "ann")) == 200
        assert board.asked == [target]
        assert _status(port, target, _basic("bob-pw", "bob")) == 403
        assert _status(port, "/admin/logs/", _basic("ann-pw", "ann"),
                       "POST", {}) == 405
        assert _http(port, "GET", "/admin/logs",
                     _basic("ann-pw", "ann"))[0] == 301
        state = _json_of(port, "/admin/api/state", "ann", "ann-pw")
        assert state["dashboard"]
    finally:
        server.shutdown()
        server.server_close()


def test_the_dashboard_options(serve, tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        serve.parse_args(["--local", "--users", "u", "--dashboard"])
    monkeypatch.chdir(tmp_path)
    command = serve.service_command(serve.parse_args([
        "--local", "--users", "u", "--activity-db", "a.sqlite",
        "--dashboard", "--daemon", "install",
    ]))
    assert "--dashboard" in command


def test_the_status_of_the_service_is_its_managers(serve, tmp_path,
                                                   monkeypatch, capsys):
    unit = tmp_path / "neurolang-repl.service"
    monkeypatch.setattr(serve.service, "service_file",
                        lambda system=False: tmp_path / "none" if system
                        else unit)
    serve.main(["--daemon", "status"])
    assert "No service" in capsys.readouterr().out
    unit.write_text("")
    asked = []

    def run(command, **options):
        asked.append(command)
        return subprocess.CompletedProcess(
            command, 0, "ActiveState=active\nNRestarts=2\n", "")

    monkeypatch.setattr(serve.sys, "platform", "linux")
    monkeypatch.setattr(serve.shutil, "which", lambda name: "/bin/" + name)
    monkeypatch.setattr(serve.subprocess, "run", run)
    serve.main(["--daemon", "status"])
    out = capsys.readouterr().out
    assert "NRestarts=2" in out and "/health" in out
    assert asked[0][:4] == ["systemctl", "--user", "show", "neurolang-repl"]


def test_a_sigterm_stops_the_server_as_a_stop(serve, tmp_path):
    from neurolang_apps.utils.tui.dashboard import QUERIES

    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]))
    db = tmp_path / "activity.sqlite"
    process = subprocess.Popen([
        sys.executable, "-m", "serve_repl", "--local", "--users",
        str(users.path),
        "--activity-db", str(db), "--data-dir", str(tmp_path / "data"),
        "--site", str(tmp_path / "site"), "--port", "0", "--no-browser",
        "--no-prepare",  # no engine built: it stops before any is used
    ], cwd=SCRIPT.parent.parent)
    try:
        deadline = time.monotonic() + 120
        while not db.exists() and time.monotonic() < deadline:
            time.sleep(0.2)
        import sqlite3

        while time.monotonic() < deadline:
            connection = sqlite3.connect(db)
            try:
                runs = connection.execute("SELECT COUNT(*) FROM runs"
                                          ).fetchone()[0]
            except sqlite3.OperationalError:
                runs = 0
            finally:
                connection.close()
            if runs:
                break
            time.sleep(0.2)
        time.sleep(1)  # into serve_forever
        process.send_signal(signal.SIGTERM)
        assert process.wait(60) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    connection = sqlite3.connect(db)
    try:
        hows = [row[3] for row in connection.execute(QUERIES["runs"][1])]
    finally:
        connection.close()
    assert hows == ["stopped"]


def test_a_configuration_file_has_the_activity_limits_and_dashboard(
    serve, tmp_path
):
    config = tmp_path / "server.yaml"
    config.write_text(
        "local: true\nusers: users.yaml\nactivity_db: activity.sqlite\n"
        "dashboard: true\nmax_running: 4\nquery_minutes: 30\n")
    args = serve.parse_args(["--config", str(config)])
    assert (args.activity_db, args.dashboard, args.max_running,
            args.query_minutes) == (tmp_path / "activity.sqlite", True, 4,
                                    30.0)


def test_the_statements_of_a_server_of_users_are_confined(
    serve, tmp_path, monkeypatch
):
    from neurolang.confine import CONFINE_ENV

    monkeypatch.setattr(serve.cli, "make_server",
                        lambda *a, **k: (_ for _ in ()).throw(
                            KeyboardInterrupt))
    monkeypatch.setattr(serve.cli, "write_index", lambda *a: None)
    path = _secrets(tmp_path, "password: s3cret-pw\n")
    data = tmp_path / "data"
    options = ["--secrets", str(path), "--no-browser", "--no-prepare",
               "--site", str(tmp_path / "site"), "--data-dir", str(data)]
    with pytest.raises(KeyboardInterrupt):
        serve.main(options)
    assert os.environ.pop(CONFINE_ENV) == str(data.resolve())
    with pytest.raises(KeyboardInterrupt):
        serve.main([*options, "--unconfined"])
    assert CONFINE_ENV not in os.environ


# --- an ORCID user merged into a user, and separated -----------------------

def test_an_orcid_user_merges_into_a_user_and_separates(serve, tmp_path):
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]),
                   bob=("bob-pw", ["lab"]))
    users.change(ORCID_NEW, groups=["imaging"], create=True,
                 orcid_name="Sofia Garcia", env={"A_KEY": "k"})
    users.merge_orcid(ORCID_NEW, "bob")
    entry = users.current()["bob"]
    assert ORCID_NEW not in users.current()
    assert entry["orcid"] == ORCID_NEW
    assert entry["orcid_name"] == "Sofia Garcia"
    assert entry["groups"] == ["imaging", "lab"]
    assert entry["env"] == {"A_KEY": "k"}  # theirs where bob had none
    assert users.check("bob", b"bob-pw")  # their password stays
    assert users.by_orcid(ORCID_NEW) == "bob"
    # an iD signs in one user only, and a user one iD
    users.change(ORCID_ANN, groups=[], create=True)
    with pytest.raises(ValueError, match="already: separate it first"):
        users.merge_orcid(ORCID_ANN, "bob")
    with pytest.raises(ValueError, match="signs in both"):
        users.change(ORCID_NEW, groups=[], create=True)
    for orcid_id, into in ((ORCID_ANN, ORCID_ANN), ("ann", "bob"),
                           (ORCID_ANN, "nobody")):
        with pytest.raises(ValueError):
            users.merge_orcid(orcid_id, into)
    # separated, the iD is a user of its own again, in bob's groups
    assert users.separate_orcid("bob") == ORCID_NEW
    assert "orcid" not in users.current()["bob"]
    assert users.current()[ORCID_NEW]["groups"] == ["imaging", "lab"]
    assert users.current()[ORCID_NEW]["orcid_name"] == "Sofia Garcia"
    assert users.by_orcid(ORCID_NEW) == ORCID_NEW
    with pytest.raises(ValueError, match="no ORCID iD to separate"):
        users.separate_orcid("bob")


def test_an_admin_separated_is_no_admin(serve, tmp_path):
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin", "lab"]))
    users.change(ORCID_NEW, groups=[], create=True)
    users.merge_orcid(ORCID_NEW, "ann")
    users.separate_orcid("ann")
    assert users.groups(ORCID_NEW) == ["lab"]
    assert users.is_admin("ann")


def test_a_users_file_of_an_id_twice_is_refused(serve, tmp_path):
    path = tmp_path / "users.yaml"
    hashed = serve.hash_password("pw")
    path.write_text(f"users:\n  ann:\n    password: {hashed}\n"
                    f"    orcid: '{ORCID_ANN}'\n"
                    f"  '{ORCID_ANN}':\n    groups: [lab]\n")
    with pytest.raises(SystemExit, match="signs in both"):
        serve.read_users(path)
    path.write_text(f"users:\n  ann:\n    password: {hashed}\n"
                    "    orcid: not-an-id\n")
    with pytest.raises(SystemExit, match="is not an ORCID iD"):
        serve.read_users(path)


def test_a_user_merged_signs_in_with_orcid(orcid_server):
    port, users = orcid_server
    users.change("bob", password="bob-pw-long", groups=["lab"], create=True)
    admin = _basic("ann-pw", "ann")
    status, _ = _json_at(port, "POST", "/admin/api/merge-orcid", admin,
                         {"name": ORCID_ANN, "into": "bob"})
    assert status == 200
    state = _json_at(port, "GET", "/admin/api/state", admin)[1]
    [bob] = [u for u in state["users"] if u["name"] == "bob"]
    assert bob["orcid"] == ORCID_ANN
    assert ORCID_ANN not in [u["name"] for u in state["users"]]
    # ORCID's sign-in of the iD is bob's now
    _, back = _sign_in(port, "c-ann", "/")
    login = {"Cookie": _cookie_of(back, "neurolang_login")}
    me = _json_at(port, "GET", "/account/api/me", login)[1]
    assert (me["name"], me["orcid"], me["orcid_only"]) == (
        "bob", ORCID_ANN, False)
    # separated, it signs in the ORCID user again
    status, answer = _json_at(port, "POST", "/admin/api/separate-orcid",
                              admin, {"name": "bob"})
    assert (status, answer["orcid"]) == (200, ORCID_ANN)
    _, back = _sign_in(port, "c-ann", "/")
    login = {"Cookie": _cookie_of(back, "neurolang_login")}
    assert _json_at(port, "GET", "/account/api/me", login)[1]["name"] \
        == ORCID_ANN
    status, answer = _json_at(port, "POST", "/admin/api/separate-orcid",
                              admin, {"name": "bob"})
    assert status == 400 and "no ORCID iD" in answer["error"]


def test_merge_and_separate_from_the_command_line(serve, tmp_path, capsys):
    path = tmp_path / "users.yaml"
    serve.main(["--users", str(path), "--add-user", ORCID_NEW,
                "--groups", "admin"])
    users = serve.Users(path)
    users.change("bob", password="bob-pw-long", groups=["lab"], create=True)
    serve.main(["--users", str(path), "--merge-orcid", ORCID_NEW, "bob"])
    assert "bob signs in with the ORCID iD" in capsys.readouterr().out
    assert serve.read_users(path)["bob"]["orcid"] == ORCID_NEW
    serve.main(["--users", str(path), "--separate-orcid", "bob"])
    assert ORCID_NEW in serve.read_users(path)
    with pytest.raises(SystemExit, match="no ORCID iD to separate"):
        serve.main(["--users", str(path), "--separate-orcid", "bob"])


# --- a user links their own ORCID iD, or merges into an account -------------

def _link(port, cookie, code):
    """Link the iD of *code* to the user of the login *cookie*, as their
    account page does: the status and the headers of the way back."""
    status, headers = _http(port, "GET", "/login/orcid?link=1",
                            {"Cookie": cookie})
    if status != 303:
        return status, headers
    state = urllib.parse.parse_qs(
        urllib.parse.urlsplit(headers["Location"]).query)["state"][0]
    started = _cookie_of(headers, "neurolang_orcid")
    return _http(port, "GET",
                 f"/login/orcid/callback?code={code}&state={state}",
                 {"Cookie": f"{started}; {cookie}"})


def test_a_user_links_their_orcid_id(orcid_server):
    port, users = orcid_server
    users.change("bob", password="bob-pw-long", groups=["imaging"],
                 create=True)
    _, bob = _login(port, "bob", "bob-pw-long")
    status, back = _link(port, bob, "c-new")
    assert (status, back["Location"]) == (303, "/account?orcid=linked")
    assert users.current()["bob"]["orcid"] == ORCID_NEW
    assert users.current()["bob"]["orcid_name"] == "Sofia Garcia"
    # they sign in with it now
    _, back = _sign_in(port, "c-new", "/")
    me = _json_at(port, "GET", "/account/api/me",
                  {"Cookie": _cookie_of(back, "neurolang_login")})[1]
    assert (me["name"], me["orcid"]) == ("bob", ORCID_NEW)
    # once only, and unlinked again
    assert _link(port, bob, "c-new")[1]["Location"] == \
        "/account?orcid=taken"
    status, answer = _json_at(port, "POST", "/account/api/unlink-orcid",
                              {"Cookie": bob}, {})
    assert (status, answer["orcid"]) == (200, ORCID_NEW)
    assert "orcid" not in users.current()["bob"]
    assert _json_at(port, "POST", "/account/api/unlink-orcid",
                    {"Cookie": bob}, {})[0] == 400


def test_a_user_links_the_id_of_an_orcid_account(orcid_server):
    """The account of the iD is merged into theirs."""
    port, users = orcid_server
    users.change("bob", password="bob-pw-long", groups=["imaging"],
                 create=True)
    _, bob = _login(port, "bob", "bob-pw-long")
    assert _link(port, bob, "c-ann")[1]["Location"] == \
        "/account?orcid=merged"
    assert ORCID_ANN not in users.current()
    assert users.current()["bob"]["groups"] == ["imaging", "lab"]
    assert users.by_orcid(ORCID_ANN) == "bob"


def test_linking_needs_the_login_it_began_with(orcid_server):
    port, users = orcid_server
    assert _http(port, "GET", "/login/orcid?link=1")[0] == 401
    users.change("bob", password="bob-pw-long", groups=[], create=True)
    _, bob = _login(port, "bob", "bob-pw-long")
    _, ann = _login(port, "ann", "ann-pw")
    status, headers = _http(port, "GET", "/login/orcid?link=1",
                            {"Cookie": bob})
    state = urllib.parse.parse_qs(
        urllib.parse.urlsplit(headers["Location"]).query)["state"][0]
    started = _cookie_of(headers, "neurolang_orcid")
    # back in a browser logged in as someone else
    _, back = _http(port, "GET",
                    f"/login/orcid/callback?code=c-new&state={state}",
                    {"Cookie": f"{started}; {ann}"})
    assert back["Location"] == "/account?orcid=expired"
    assert "orcid" not in users.current()["ann"]
    assert "orcid" not in users.current()["bob"]


def test_an_orcid_user_merges_into_their_account(orcid_server):
    port, users = orcid_server
    users.change("bob", password="bob-pw-long", groups=["imaging"],
                 create=True)
    _, back = _sign_in(port, "c-ann", "/")
    mine = {"Cookie": _cookie_of(back, "neurolang_login")}
    assert _json_at(port, "GET", "/account/api/me", mine)[1][
        "orcid_signs_in"]
    status, answer = _json_at(port, "POST", "/account/api/merge-into", mine,
                              {"name": "bob", "password": "wrong"})
    assert status == 403
    status, headers = _http(port, "POST", "/account/api/merge-into", mine,
                            {"name": "bob", "password": "bob-pw-long"})
    assert status == 200
    assert users.by_orcid(ORCID_ANN) == "bob"
    assert users.current()["bob"]["groups"] == ["imaging", "lab"]
    # logged in as bob now; the ORCID account is no more
    login = {"Cookie": _cookie_of(headers, "neurolang_login")}
    assert _json_at(port, "GET", "/account/api/me", login)[1]["name"] \
        == "bob"
    assert _http(port, "GET", "/bundle.json", mine)[0] == 401
    # a user of a password merges nothing so
    _, bob = _login(port, "bob", "bob-pw-long")
    assert _json_at(port, "POST", "/account/api/merge-into",
                    {"Cookie": bob},
                    {"name": "ann", "password": "ann-pw"})[0] == 403


def test_the_defaults_of_the_options_are_those_of_their_file(serve):
    """The options take their defaults from serve_repl/defaults.yaml, and
    the docs that quote them agree."""
    import yaml

    defaults = yaml.safe_load(serve.DEFAULTS_FILE.read_text())
    args = serve.parse_args([])
    for name, value in defaults.items():
        given = getattr(args, name)
        if isinstance(given, Path):
            assert given == Path(value).expanduser(), name
        else:
            assert given == value, name
    docs = SCRIPT.parents[2] / "doc"
    if not docs.exists():  # not a checkout
        return
    server = " ".join((docs / "repl_server.rst").read_text().split())
    assert f"({defaults['max_sessions']}, at least 1)" in server
    assert f"({defaults['idle_minutes']}, above 0)" in server
    assert f"({defaults['query_minutes']}; 0, never)" in server
    assert f"one for each tab ({defaults['max_guest_sessions']})" in server
    assert f"all the guests at most N ({defaults['max_all_guest_sessions']})" \
        in server
    assert f"({defaults['guest_questions']}; 0, never)" in server
    assert f"HOST ({defaults['smtp_host']})" in server
    assert f"PORT ({defaults['smtp_port']})" in server
    assert "a year, 31536000, is the recommended value; " \
        f"{defaults['hsts_seconds']}, the default, not said" in server
    assert f"of it ({defaults['login_attempts']}; 0," in server
    assert f"of its ({defaults['address_login_attempts']}; 0," in server
    window = defaults["login_window_minutes"]
    assert f"``--login-window-minutes M`` ({window})" in server
    assert "``--session-memory-mb MB``" in server
    assert f"in DIR (``{defaults['uploads_dir']}``)" in server
    assert f"at most MB megabytes ({defaults['max_upload_mb']})" in server
    assert f"together at most MB ({defaults['max_uploads_mb']})" in server


def test_the_activity_page_is_the_admins(serve, tmp_path):
    from neurolang_apps.utils.tui.activity import ActivityLog

    (tmp_path / "bundle.json").write_text("{}")
    sessions = _FakeSessions()
    sessions.info = lambda: []
    sessions.activity = ActivityLog(tmp_path / "activity.sqlite")
    sessions.activity.add("bob", "submit", text="ans(x) :- p(x)",
                          engine="neurosynth", response="x\n1",
                          failed=False, seconds=0.5, cpu=0.4)
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]),
                   bob=("bob-pw", ["lab"]))
    server = serve.make_server(tmp_path, "127.0.0.1", 0, sessions,
                               users=users)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        for path in ("/admin/activity", "/admin/vendor/chart.umd.min.js",
                     "/admin/api/activity/report?days=7"):
            assert _status(port, path, _basic("bob-pw", "bob")) == 403
            assert _status(port, path, _basic("ann-pw", "ann")) == 200
        report = _json_of(port, "/admin/api/activity/report?days=7&"
                          "tz=Europe/Paris", "ann", "ann-pw")
        assert report["figures"]["inputs"] == 1
        assert report["names"] == ["bob"] and report["engines"] == [
            "neurosynth"]
        [row] = _json_of(port, "/admin/api/activity/inputs?user=bob&q=p(x",
                         "ann", "ann-pw")
        entry = _json_of(port, f"/admin/api/activity/entry?id={row['id']}",
                         "ann", "ann-pw")
        assert entry["response"] == "x\n1"
        for bad in ("inputs?sort=id", "report?days=-1", "inputs?offset=x",
                    "entry?id=x"):
            assert _status(port, f"/admin/api/activity/{bad}",
                           _basic("ann-pw", "ann")) == 400
        assert _status(port, "/admin/api/activity/entry?id=99",
                       _basic("ann-pw", "ann")) == 404
        assert _json_of(port, "/admin/api/state", "ann", "ann-pw")[
            "activity"]
    finally:
        server.shutdown()
        server.server_close()


def test_without_an_activity_log_the_page_says_how(serve, tmp_path):
    (tmp_path / "bundle.json").write_text("{}")
    users = _users(serve, tmp_path, ann=("ann-pw", ["admin"]))
    server = serve.make_server(tmp_path, "127.0.0.1", 0, users=users)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        assert _status(port, "/admin/activity", _basic("ann-pw", "ann")) \
            == 200
        with pytest.raises(urllib.error.HTTPError) as error:
            _json_of(port, "/admin/api/activity/report", "ann", "ann-pw")
        with error.value:
            assert error.value.code == 404
            assert "--activity-db" in json.load(error.value)["error"]
    finally:
        server.shutdown()
        server.server_close()


class _FakeMcpSession:
    """The session of an MCP client: it records how it starts and what it
    is asked."""

    def __init__(self):
        self.pid = self.engine = None
        self.starts, self.requests = [], []

    def start(self, engine, text=False):
        self.pid, self.engine = 1, engine
        self.starts.append((engine, text))

    def mcp(self, **request):
        self.requests.append(request)
        return 200, [("content-type", "application/json"),
                     ("mcp-session-id", "x")], b'{"jsonrpc": "2.0"}'


class _McpSessions(_FakeSessions):
    def __init__(self):
        super().__init__()
        self.mcp_session = _FakeMcpSession()

    def session(self, user, tab):
        self.asked.append((user, tab))
        return self.mcp_session if tab == "mcp" else _FakeBackend()


@pytest.fixture
def mcp_server(serve, tmp_path):
    (tmp_path / "bundle.json").write_text("{}")
    sessions = _McpSessions()
    users = _users(serve, tmp_path, ann=("annannann", []),
                   bob=("bobbobbob", []))
    results = tmp_path / "results"
    server = serve.make_server(tmp_path, "127.0.0.1", 0, sessions,
                               users=users, mcp_results=results)
    with _serving(server) as port:
        yield port, users, sessions, results


def _mcp_post(port, headers):
    return _http(port, "POST", "/mcp", headers,
                 {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})


def test_an_mcp_client_needs_its_users_token(mcp_server, serve, tmp_path):
    port, users, sessions, _ = mcp_server
    status, headers = _mcp_post(port, {})
    assert status == 401 and headers["WWW-Authenticate"].startswith("Bearer")
    assert _mcp_post(port, _basic("annannann", "ann"))[0] == 401
    assert _mcp_post(port, {"Authorization": "Bearer nope"})[0] == 401
    token = users.new_mcp_token("ann")
    assert token not in (tmp_path / "users.yaml").read_text()
    status, headers = _mcp_post(port, {"Authorization": f"Bearer {token}"})
    assert status == 200 and headers["mcp-session-id"] == "x"
    assert sessions.asked == [("ann", serve.MCP_TAB)]
    [request] = sessions.mcp_session.requests
    assert "authorization" not in {k.lower() for k in request["headers"]}
    mine = hashlib.sha256(b"ann").hexdigest()[:16]
    assert request["base_url"].endswith(f"/mcp/files/{mine}/")
    assert request["results_dir"].endswith(mine)
    assert sessions.mcp_session.starts == [("", True)]  # text, once
    # kept in the users file: a new server knows it; a new token revokes it
    assert serve.Users(tmp_path / "users.yaml").mcp_user(token) == "ann"
    users.new_mcp_token("ann")
    assert _mcp_post(port, {"Authorization": f"Bearer {token}"})[0] == 401


def test_the_account_page_gives_and_revokes_the_token(mcp_server):
    port, users, _, _ = mcp_server
    status, _ = _http(port, "POST", "/account/api/mcp-token",
                      _basic("annannann", "ann"), {})
    assert status == 200 and users.has_mcp_token("ann")
    _http(port, "POST", "/account/api/mcp-token",
          _basic("annannann", "ann"), {"revoke": True})
    assert not users.has_mcp_token("ann")


def test_the_files_of_mcp_answers_are_for_the_users_logged_in(mcp_server):
    port, _, _, results = mcp_server
    folder = results / ("20261117-120000-" + "ab" * 16) / "a1"
    folder.mkdir(parents=True)
    (folder / "view.html").write_text("<html></html>")
    (folder / "rows.csv").write_text("a\n1\n")
    (results.parent / "secret.txt").write_text("no")
    base = f"/mcp/files/{folder.parent.name}/a1"
    login = _basic("bobbobbob", "bob")
    assert _http(port, "GET", f"{base}/view.html")[0] == 401
    status, headers = _http(port, "GET", f"{base}/view.html", login)
    assert status == 200
    assert headers["Content-Security-Policy"] == "sandbox allow-scripts"
    assert headers["X-Content-Type-Options"] == "nosniff"
    status, headers = _http(port, "GET", f"{base}/rows.csv", login)
    assert headers["Content-Disposition"].startswith("attachment")
    assert _http(port, "GET", "/mcp/files/../secret.txt", login)[0] == 404
    assert _http(port, "GET", "/mcp/files/%2e%2e/secret.txt", login)[0] \
        == 404


def test_the_login_page_tells_of_mcp(mcp_server):
    port = mcp_server[0]
    import http.client

    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    connection.request("GET", "/login/options")
    assert json.loads(connection.getresponse().read())["mcp"] is True


def test_mcp_needs_users_and_local(serve, tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        serve.parse_args(["--mcp"])
    monkeypatch.chdir(tmp_path)
    command = serve.service_command(serve.parse_args([
        "--local", "--users", "users.yaml", "--mcp", "--daemon", "install",
    ]))
    assert "--mcp" in command
    assert dict(zip(command, command[1:]))["--mcp-results-dir"].endswith(
        "repl-mcp")


def test_claude_code_is_off_unless_an_admin_allows_it(
    serve, tmp_path, monkeypatch
):
    users = _users(serve, tmp_path, ann=("a", ["lab"]), bob=("b", ["lab"]),
                   eve=("e", []))
    assert not any(users.claude_code(n) for n in ("ann", "bob", "eve"))
    env, _ = serve.session_identity(users, "ann")
    assert env[serve.MULTI_USER_ENV] == "1"
    # A group allows its users; a user's own setting wins.
    users.change_group("lab", claude_code=True)
    users.change("bob", claude_code=False)
    assert users.claude_code("ann") and not users.claude_code("bob")
    assert not users.claude_code("eve")
    env, _ = serve.session_identity(users, "ann")
    assert serve.MULTI_USER_ENV not in env
    env, _ = serve.session_identity(users, "bob")
    assert env[serve.MULTI_USER_ENV] == "1"
    users.change("bob", claude_code="inherit")
    assert users.claude_code("bob")
    users.change("eve", claude_code=True)
    assert users.claude_code("eve")
    # It is kept in the file, and a guest never has it.
    again = serve.Users(users.path)
    assert again.claude_code("ann") and again.claude_code("eve")
    assert again.group_status("lab")["claude_code"]
    assert again.status("eve")["claude_code"]
    env, _ = serve.session_identity(again, "guest:abc")
    assert env[serve.MULTI_USER_ENV] == "1"


def test_the_command_line_allows_claude_code(
    serve, tmp_path, monkeypatch, capsys
):
    users = _users(serve, tmp_path, ann=("a", ["admin"]), bob=("b", ["lab"]))
    path = str(users.path)
    serve.main(["--users", path, "--claude-code", "group:lab", "yes"])
    serve.main(["--users", path, "--claude-code", "ann", "yes"])
    users = serve.Users(users.path)
    assert users.claude_code("bob") and users.claude_code("ann")
    capsys.readouterr()
    serve.main(["--users", path, "--list-users"])
    assert capsys.readouterr().out.count("claude code") == 3
    serve.main(["--users", path, "--claude-code", "ann", "inherit"])
    assert not serve.Users(users.path).claude_code("ann")
    with pytest.raises(SystemExit):
        serve.main(["--users", path, "--claude-code", "group:lab", "inherit"])


def test_a_users_file_rejects_a_claude_code_that_is_not_a_boolean(
    serve, tmp_path
):
    path = tmp_path / "users.yaml"
    path.write_text("users:\n  ann:\n    password: x\n    claude_code: maybe\n")
    with pytest.raises(SystemExit):
        serve.Users(path)


def test_a_user_chooses_among_their_assistants_and_their_groups(
    serve, tmp_path
):
    users = _users(serve, tmp_path, ann=("a", ["admin"]),
                   bob=("b", ["lab"]), eve=("e", ["other"]))
    users.change_group("lab", llm={"provider": "openai", "key": "lab-key"})
    users.change_group("lab", llm={
        "name": "sonnet", "provider": "openrouter", "model": "m-s",
        "key": "or-key", "price": {"input": 3, "output": 15}})
    users.change_group("other", llm={"provider": "openai", "key": "o-key"})
    users.change("bob", llm={"provider": "anthropic", "key": "bob-key"})
    assert [a["id"] for a in users.assistants("bob")] == [
        "own/default", "group:lab/default", "group:lab/sonnet"]
    assert users.assistant("bob")["id"] == "own/default"  # his first
    users.choose("bob", "group:lab/sonnet")
    settings = json.loads(users.identity("bob")[0][serve.ASSISTANT_ENV])
    assert settings == {"provider": "openrouter", "model": "m-s",
                        "key": "or-key", "id": "group:lab/sonnet",
                        "price": {"input": 3.0, "output": 15.0}}
    with pytest.raises(ValueError, match="No assistant"):
        users.choose("bob", "group:other/default")  # not his group's
    status = users.status("bob")
    assert status["chosen"] == "group:lab/sonnet"
    assert len(status["assistants"]) == 3
    assert "key" not in json.dumps(status).replace('"own_key"', "")
    # Out of the group, his choice is gone: his first answers.
    users.change("bob", groups=["other"])
    assert users.assistant("bob")["id"] == "own/default"
    # A named one removed; the group's default stays.
    users.change_group("lab", llm={"name": "sonnet", "remove": True})
    assert [a["id"] for a in users.assistants("ann")] == []
    assert users.group_status("lab")["llm"] == "openai (its model)"
    with pytest.raises(ValueError, match="price"):
        users.change("eve", llm={"provider": "openai", "key": "k",
                                 "price": {"input": "x"}})


def test_a_users_file_of_one_assistant_each_is_kept_as_it_was(
    serve, tmp_path
):
    import yaml

    path = tmp_path / "users.yaml"
    path.write_text(
        f"users:\n  bob:\n    password: {serve.hash_password('b')}\n"
        "    groups: [lab]\n"
        "groups:\n  lab:\n    llm: {provider: openai, key: lab-key}\n"
        "    llms:\n      albert: {provider: custom, base_url: "
        "'https://a/v1', key: a-key, price: {input: 0, output: 0}}\n")
    users = serve.Users(path)
    assert [a["id"] for a in users.assistants("bob")] == [
        "group:lab/default", "group:lab/albert"]
    users.change("bob", llm={"provider": "anthropic", "key": "bob-key"})
    data = yaml.safe_load(path.read_text())
    assert data["users"]["bob"]["llm"] == {"provider": "anthropic",
                                           "key": "bob-key"}
    assert "llms" not in data["users"]["bob"]
    assert data["groups"]["lab"]["llm"] == {"provider": "openai",
                                            "key": "lab-key"}
    assert data["groups"]["lab"]["llms"]["albert"]["price"] == {
        "input": 0.0, "output": 0.0}


def test_a_user_chooses_and_sees_their_spend_in_their_account(console):
    port, users = console
    bob = _basic("bob-pw", "bob")
    _json_of(port, "/admin/api/group", "ann", "ann-pw", {
        "name": "lab", "llm": {"name": "fast", "provider": "openai",
                               "key": "lab-key"}})
    assert _status(port, "/account/api/llm", bob, "POST", {
        "provider": "anthropic", "key": "bob-key"}) == 200
    me = _json_of(port, "/account/api/me", "bob", "bob-pw")
    assert [a["id"] for a in me["assistant"]["assistants"]] == [
        "own/default", "group:lab/fast"]
    assert "lab-key" not in json.dumps(me) and "bob-key" not in json.dumps(me)
    assert _status(port, "/account/api/llm-choice", bob, "POST",
                   {"id": "group:lab/fast"}) == 200
    assert users.assistant("bob")["id"] == "group:lab/fast"
    assert _status(port, "/account/api/llm-choice", bob, "POST",
                   {"id": "group:admin/default"}) == 400
    assert _json_of(port, "/account/api/spend", "bob", "bob-pw") == []
    assert _json_of(port, "/admin/api/spend", "ann", "ann-pw") == []


def test_a_user_has_a_monthly_budget_of_their_own_or_their_groups(
    serve, tmp_path
):
    users = _users(serve, tmp_path, ann=("a", ["admin"]),
                   bob=("b", ["lab", "zoo"]), eve=("e", []))
    assert users.budget("bob") == {}
    users.change_group("zoo", budget={"dollars": "2.5"})
    users.change_group("lab", budget={"tokens": 1000})
    assert users.budget("bob") == {"tokens": 1000}  # lab, first by name
    users.change("bob", budget={"dollars": 1, "tokens": "", "calls": "30"})
    assert users.budget("bob") == {"dollars": 1.0, "calls": 30}  # his own wins
    assert users.status("bob")["own_budget"] == {"dollars": 1.0, "calls": 30}
    assert users.group_status("zoo")["budget"] == {"dollars": 2.5}
    users.change("bob", budget=False)  # removed: his groups' again
    assert users.budget("bob") == {"tokens": 1000}
    assert users.budget("eve") == {}
    with pytest.raises(ValueError, match="negative"):
        users.change("eve", budget={"dollars": -1})
    with pytest.raises(ValueError, match="numbers"):
        users.change("eve", budget={"tokens": "many"})
    assert serve.Users(users.path).budget("bob") == {"tokens": 1000}


def test_a_user_who_spent_their_budget_may_not_ask_the_assistant(
    serve, tmp_path
):
    from neurolang_apps.utils.tui.activity import ActivityLog

    (tmp_path / "bundle.json").write_text("{}")
    users = _users(serve, tmp_path, bob=("bobbobbob", []))
    sessions = _FakeSessions()
    sessions.info = lambda: []
    sessions.activity = log = ActivityLog(tmp_path / "a.sqlite")
    for key, cost in (("group:lab/sonnet", 0.75), ("page", 9.0)):
        log.add("bob", "submit", tokens_in=600, tokens_out=40, llm_calls=7,
                llm="openrouter/m", llm_key=key, cost=cost)
    server = serve.make_server(tmp_path, "127.0.0.1", 0, sessions,
                               users=users)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def ask(text=".ask who?"):
        return _json_at(port, "POST", "/api/submit",
                        _basic("bobbobbob", "bob"), {"text": text})[1]

    try:
        # His own key in the page is not counted: 7 calls, 0.75$, 640 tokens.
        for budget, spent in (({"calls": 5}, "7 LLM calls of 5 LLM calls"),
                              ({"dollars": 0.5}, "0.75$ of 0.5$"),
                              ({"tokens": 600}, "640 tokens of 600 tokens")):
            users.change("bob", budget=budget)
            for text in (".ask who?", ".llm who?", ".llm --steps 3 who?"):
                reply = ask(text)
                assert reply["failed"] and spent in reply["html"]
            for text in (".llm", ".llm provider x", ".llm steps 4",
                         "ans(x) :- p(x)", ".asked"):
                assert not ask(text).get("failed")
        for budget in ({"calls": 8}, {"dollars": 1}, {"tokens": 700}, {}):
            users.change("bob", budget=budget or False)
            assert not ask().get("failed")
    finally:
        server.shutdown()
        server.server_close()


def test_a_user_at_the_monthly_calls_of_their_assistant_may_not_ask(
    serve, tmp_path
):
    from neurolang_apps.utils.tui.activity import ActivityLog

    (tmp_path / "bundle.json").write_text("{}")
    users = _users(serve, tmp_path, bob=("bobbobbob", ["lab"]))
    users.change_group("lab", llm={"provider": "openai", "key": "k",
                                   "monthly_calls": 3})
    assistant = users.assistant("bob")["id"]
    sessions = _FakeSessions()
    sessions.info = lambda: []
    backend = _FakeBackend()
    sessions.session = lambda user, tab: backend
    sessions.activity = ActivityLog(tmp_path / "a.sqlite")
    for key, calls in ((assistant, 2), ("group:lab/other", 9)):
        sessions.activity.add("bob", "submit", llm_calls=calls, llm="openai/m",
                              llm_key=key)
    server = serve.make_server(tmp_path, "127.0.0.1", 0, sessions,
                               users=users)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def ask():
        return _json_at(port, "POST", "/api/submit",
                        _basic("bobbobbob", "bob"),
                        {"text": ".ask who?"})[1]

    try:
        assert not ask().get("failed")  # 2 of 3: the other's are not his
        sessions.activity.add("bob", "submit", llm_calls=1, llm="openai/m",
                              llm_key=assistant)
        reply = ask()
        assert reply["failed"]
        assert assistant in reply["html"] and "3 of 3" in reply["html"]
        assert "choose another assistant" in reply["html"]
        backend.page_key = lambda: True  # his own key: not counted
        assert not ask().get("failed")
        del backend.page_key
        users.change("bob", budget={"calls": 1})  # both over: his budget
        reply = ask()
        assert reply["failed"] and "Your budget" in reply["html"]
        assert "choose another assistant" not in reply["html"]
    finally:
        server.shutdown()
        server.server_close()


def test_an_admin_sets_prices_and_chooses_a_users_assistant(
    console, serve
):
    port, users = console
    _json_of(port, "/admin/api/group", "ann", "ann-pw", {
        "name": "lab", "llm": {"name": "fast", "provider": "openai",
                               "key": "lab-key"}})
    assert _json_of(port, "/admin/api/user", "ann", "ann-pw", {
        "name": "bob", "llm_choice": "group:lab/fast"}) == {"ok": True}
    assert users.assistant("bob")["id"] == "group:lab/fast"
    _json_of(port, "/admin/api/user", "ann", "ann-pw", {
        "name": "bob", "llm_choice": "-"})
    assert users.assistant("bob")["id"] == "group:lab/fast"  # his first
    assert _status(port, "/admin/api/user", _basic("ann-pw", "ann"), "POST", {
        "name": "bob", "llm_choice": "group:nope/x"}) == 400
    # a price over the defaults' and one of a model of the admin's own
    _json_of(port, "/admin/api/price", "ann", "ann-pw", {
        "provider": "anthropic", "model": "claude-opus-5-5",
        "input": "1", "output": "2"})
    _json_of(port, "/admin/api/price", "ann", "ann-pw", {
        "provider": "openrouter", "model": "claude-opus-5-5",
        "input": "4.5", "output": "22"})
    _json_of(port, "/admin/api/price", "ann", "ann-pw", {
        "model": "my-model", "input": 0, "output": 0})  # any provider
    prices = {(p["provider"], p["model"]): p for p in _json_of(
        port, "/admin/api/state", "ann", "ann-pw")["prices"]}
    assert prices["anthropic", "claude-opus-5-5"] == {
        "provider": "anthropic", "model": "claude-opus-5-5",
        "input": 1.0, "output": 2.0, "own": True}
    assert prices["openrouter", "claude-opus-5-5"]["output"] == 22.0
    assert prices["anthropic", "claude-sonnet-5-5"]["own"] is False
    assert prices["*", "my-model"]["own"] is True
    env = json.loads(users.identity("bob")[0][serve.PRICES_ENV])
    assert env["*"]["my-model"] == {"input": 0.0, "output": 0.0}
    _json_of(port, "/admin/api/price", "ann", "ann-pw", {
        "model": "my-model", "remove": True})
    assert "*" not in users.prices()
    assert _status(port, "/admin/api/price", _basic("ann-pw", "ann"), "POST", {
        "model": "x", "input": "cheap", "output": 1}) == 400


def _two_assistants(serve, tmp_path):
    users = _users(serve, tmp_path, ann=("a", ["lab"]), bob=("b", ["lab"]))
    for name in ("a", "z"):
        users.change_group("lab", llm={"name": name, "provider": "openrouter",
                                       "model": name, "key": "k"})
    return users


def test_a_group_has_a_default_assistant(serve, tmp_path):
    users = _two_assistants(serve, tmp_path)
    # Without a default, the first, by name.
    assert users.assistant("ann")["id"] == "group:lab/a"
    users.change_group("lab", llm_default="z")
    assert users.assistant("ann")["id"] == "group:lab/z"
    assert users.group_status("lab")["default"] == "z"
    # What a user chose (the console's Answers with, or their page) wins over
    # it; a user has no default of their own, only the choice.
    users.choose("bob", "group:lab/a")
    assert users.assistant("bob")["id"] == "group:lab/a"
    users.change("ann", llm={"name": "mine", "provider": "openai",
                             "key": "k", "default": True})  # not a default
    assert users.assistant("ann")["id"] == "group:lab/z"
    assert "llm_default" not in users.current()["ann"]
    users.change("ann", llm_choice="own/mine")
    assert users.assistant("ann")["id"] == "own/mine"
    # It is kept, and forgotten with its assistant.
    again = serve.Users(users.path)
    assert again.assistant("ann")["id"] == "own/mine"
    assert again.group_status("lab")["default"] == "z"
    users.change_group("lab", llm={"name": "z", "remove": True})
    assert users.group_status("lab")["default"] == ""
    assert users.assistant("bob")["id"] == "group:lab/a"
    with pytest.raises(ValueError, match="No assistant named"):
        users.change_group("lab", llm_default="nope")
    users.change_group("lab", llm_default="")  # the first again
    assert users.group_status("lab")["default"] == ""


def test_the_page_may_choose_among_the_assistants(serve, tmp_path):
    users = _two_assistants(serve, tmp_path)
    env, _ = users.identity("ann")
    choices = json.loads(env[serve.ASSISTANTS_ENV])
    assert choices["chosen"] == "group:lab/a"
    assert [a["id"] for a in choices["assistants"]] == \
        ["group:lab/a", "group:lab/z"]
    assert "k" not in json.dumps(choices).replace("openrouter", "")


def test_the_effort_of_an_assistant(serve, tmp_path):
    users = _users(serve, tmp_path, ann=("a", ["lab"]))
    users.change("ann", llm={"provider": "anthropic", "key": "k",
                             "effort": "xhigh"})
    assert users.assistant("ann")["effort"] == "xhigh"
    assert "xhigh effort" in users.status("ann")["provider"]
    # Not given again, it stays; none takes it away.
    users.change("ann", llm={"provider": "anthropic", "model": "m"})
    assert users.assistant("ann")["effort"] == "xhigh"
    users.change("ann", llm={"provider": "anthropic", "effort": "none"})
    assert "effort" not in users.assistant("ann")
    for provider, effort in (("openrouter", "enormous"),
                             ("anthropic", "fast")):
        with pytest.raises(ValueError, match="effort"):
            users.change("ann", llm={"provider": provider, "key": "k",
                                     "effort": effort})


def test_claude_code_is_an_assistant_of_those_allowed(
    serve, tmp_path, monkeypatch
):
    users = _users(serve, tmp_path, ann=("a", ["lab"]), bob=("b", ["lab"]))
    users.change_group("lab", llm={"name": "cc", "provider": "claude-code",
                                   "effort": "high", "default": True})
    assert users.group_status("lab")["llm"].startswith("cc (default): claude-code")
    # Off unless an admin allows it: no assistant, the key of the page.
    assert users.assistants("ann") == [] and users.assistant("ann") is None
    users.change("ann", claude_code=True)
    assistant = users.assistant("ann")
    assert assistant["provider"] == "claude-code"
    assert assistant["model"] == "sonnet" and "key" not in assistant
    assert users.assistant("bob") is None
    env, _ = serve.session_identity(users, "ann")
    assert serve.MULTI_USER_ENV not in env
    # A user cannot give themselves Claude Code from their account page.
    from neurolang_apps.utils.tui import local_backend
    backend = local_backend.LocalBackend.__new__(local_backend.LocalBackend)
    monkeypatch.delenv(local_backend.OWN_KEY_ENV, raising=False)
    backend._repl = lambda: None
    with pytest.raises(ValueError, match="takes no key"):
        backend.set_llm("claude-code", "k")


def test_the_command_line_sets_the_default_and_the_effort(
    serve, tmp_path, monkeypatch, capsys
):
    users = _users(serve, tmp_path, ann=("a", ["admin"]), bob=("b", ["lab"]))
    monkeypatch.setattr(serve.getpass, "getpass", lambda prompt: "k-1")
    path = str(users.path)
    serve.main(["--users", path, "--set-group-llm", "lab", "anthropic",
                "--llm-name", "deep", "--llm-effort", "max"])
    serve.main(["--users", path, "--set-group-llm", "lab", "openrouter", "m",
                "--llm-name", "cheap"])
    serve.main(["--users", path, "--set-group-llm", "lab", "claude-code",
                "--llm-name", "cc", "--make-default"])
    users = serve.Users(users.path)
    # bob is not allowed Claude Code, the default (cc) is not his: the first
    # by name.
    assert users.assistant("bob")["id"] == "group:lab/cheap"
    serve.main(["--users", path, "--default-llm", "group:lab", "deep"])
    users = serve.Users(users.path)
    assert users.assistant("bob")["id"] == "group:lab/deep"
    assert users.assistant("bob")["effort"] == "max"
    capsys.readouterr()
    serve.main(["--users", path, "--list-users"])
    assert "(default: deep)" in capsys.readouterr().out
    serve.main(["--users", path, "--default-llm", "group:lab", "none"])
    assert serve.Users(users.path).group_status("lab")["default"] == ""


def test_a_user_has_no_default_in_the_users_file(serve, tmp_path):
    path = tmp_path / "users.yaml"
    path.write_text(
        "users:\n  ann:\n    password: scrypt$x\n    llm_default: a\n"
        "    llms: {a: {provider: openai, key: k}}\n")
    with pytest.raises(SystemExit):
        serve.Users(path)


def test_assistants_are_copied_across_users_and_groups(serve, tmp_path):
    users = _users(serve, tmp_path, ann=("passw0rd-ann", ["lab"]),
                   bob=("passw0rd-bob", ["lab"]), cy=("passw0rd-cy", []))
    users.change_group("lab", llm={"name": "deep", "provider": "anthropic",
                                   "key": "k-1", "effort": "xhigh",
                                   "price": {"input": 1, "output": 2}})
    users.change_group("lab", llm={"name": "cheap", "provider": "openrouter",
                                   "model": "m", "key": "k-2"})
    # one assistant, with its key, effort, price, limits and timeout, to a
    # user and a group
    assert users.copy_assistants("group:lab", ["cy", "group:new"], "deep") \
        == ["cy", "group:new"]
    users = serve.Users(users.path)
    copied = users.assistants("cy")[0]
    assert (copied["id"], copied["key"], copied["effort"], copied["price"]) \
        == ("own/deep", "k-1", "xhigh", {"input": 1.0, "output": 2.0})
    assert users.group_status("new")["llm"].startswith("deep:")
    # a copy is its own: changing one leaves the other
    users.change("cy", llm={"name": "deep", "provider": "anthropic",
                            "effort": "low"})
    assert serve.Users(users.path).assistants("cy")[0]["effort"] == "low"
    assert users.group_status("lab")["llm"].count("xhigh") == 1
    # kept, not replaced, unless asked; all of them without a name
    assert users.copy_assistants("group:lab", "cy", "deep") == []
    assert users.copy_assistants("group:lab", "cy") == ["cy"]
    assert [a["id"] for a in users.assistants("cy")] \
        == ["own/cheap", "own/deep"] and \
        users.assistants("cy")[1]["effort"] == "low"
    assert users.copy_assistants("group:lab", "cy", "deep", replace=True)
    assert users.assistants("cy")[1]["effort"] == "xhigh"
    # a user's assistant to a group
    users.copy_assistants("cy", "group:lab", "cheap", replace=True)
    for source, targets, name, why in (
            ("cy", [], "", "whom"), ("nobody", "cy", "", "No user"),
            ("cy", "ann", "nope", "no assistant"),
            ("ann", "cy", "", "no assistant"), ("cy", "ghost", "", "No user")):
        with pytest.raises(ValueError, match=why):
            users.copy_assistants(source, targets, name)


def test_assistants_are_copied_by_the_command_line(serve, tmp_path,
                                                   monkeypatch, capsys):
    users = _users(serve, tmp_path, ann=("passw0rd-ann", []),
                   bob=("passw0rd-bob", []))
    monkeypatch.setattr(serve.getpass, "getpass", lambda prompt: "k-1")
    path = str(users.path)
    serve.main(["--users", path, "--set-llm", "ann", "anthropic",
                "--llm-name", "deep", "--llm-effort", "high"])
    serve.main(["--users", path, "--copy-llm", "ann", "bob", "group:lab"])
    assert "Copied the assistants of ann to bob, group:lab" \
        in capsys.readouterr().out
    users = serve.Users(users.path)
    assert users.assistants("bob")[0]["effort"] == "high"
    serve.main(["--users", path, "--copy-llm", "ann", "bob"])
    assert "Nothing to copy" in capsys.readouterr().out


@pytest.mark.parametrize("target, page", [
    ("/", "/"), ("/repl/?engine=x", "/repl/?engine=x"), ("/a#b", "/a"),
    ("//evil.com", "/"), ("/\\evil.com", "/"), ("/\t/evil.com", "/"),
    ("https://evil.com/", "/"), ("evil.com", "/"),
    ("/\r\nSet-Cookie: a=b", "/"), ("/.//evil.com", "/.//evil.com"),
    ("/a/..//evil.com", "/a/..//evil.com"), ("////evil.com", "/"),
    ("//[", "/"), ("//x", "/"),
])
def test_the_page_after_login_is_of_this_site(serve, target, page):
    assert serve.local_page(target) == page


def test_a_header_with_a_line_break_is_refused(serve):
    handler = serve.Handler.__new__(serve.Handler)
    handler.request_version = "HTTP/0.9"  # sends no header: none to check
    handler.send_header("Location", "/repl/")
    with pytest.raises(ValueError, match="line break"):
        handler.send_header("Location", "/\r\nSet-Cookie: a=b")


def test_the_update_finds_uv_where_a_services_path_lacks_it(
    serve, tmp_path, monkeypatch
):
    home = tmp_path / "home"
    (home / ".local" / "bin").mkdir(parents=True)
    uv = home / ".local" / "bin" / "uv"
    uv.write_text("#!/bin/sh\n")
    uv.chmod(0o755)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")  # a service's
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    assert serve.find_uv() == str(uv)
    # ... and the unit installed keeps its directory in the PATH
    assert str(home / ".local" / "bin") in serve.service_environment(
        "/x/.venv/bin/python")["PATH"].split(":")
