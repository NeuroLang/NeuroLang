"""Tests of the confinement of the statements of a session to its data."""
import json

import pandas as pd
import pytest

from nl_expr.exceptions import InvalidCommandExpression
from neurolang.commands import DatalogModuleError
from neurolang.confine import (
    ANY_ADDRESS_ENV,
    CONFINE_ENV,
    ENDPOINTS_ENV,
    ConfinedError,
    check_read,
    check_write,
    is_url,
    lifted,
)
from neurolang.frontend import NeurolangDL, NeurolangPDL


@pytest.fixture
def confined(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv(CONFINE_ENV, str(data))
    return data


def test_unconfined_statements_reach_what_the_process_can(tmp_path,
                                                          monkeypatch):
    monkeypatch.delenv(CONFINE_ENV, raising=False)
    check_read(tmp_path / "anything")
    check_read("https://example.org/table.csv")
    check_write(tmp_path / "out.csv")


def test_confined_statements_read_their_data_only(confined, tmp_path):
    check_read(confined / "table.csv")
    check_read(confined / "sub" / ".." / "table.csv")
    for path in (tmp_path / "secret.csv", confined / ".." / "secret.csv",
                 "/etc/passwd"):
        with pytest.raises(ConfinedError, match="reads no file"):
            check_read(path)
    with pytest.raises(ConfinedError, match="fetches no address"):
        check_read("http://169.254.169.254/latest/meta-data")
    with pytest.raises(ConfinedError, match="writes no result"):
        check_write(confined / "out.csv", "result")
    assert is_url("s3://bucket/key") and not is_url("C:/data/table.csv")
    for address in ("file:/etc/passwd", "FILE:/etc/hosts", "file:///etc"):
        with pytest.raises(ConfinedError, match="fetches no address"):
            check_read(address)


def test_the_commands_of_a_confined_program(confined, tmp_path):
    pd.DataFrame({"a": [1, 2]}).to_csv(confined / "ok.csv", index=False)
    pd.DataFrame({"a": [3]}).to_csv(tmp_path / "secret.csv", index=False)
    (tmp_path / "secret.dl").write_text("secret(1).\n")
    nl = NeurolangDL()
    nl.execute_datalog_program(f'.load_csv(ok, "{confined / "ok.csv"}")')
    for statement, error in (
        (f'.load_csv(s, "{tmp_path / "secret.csv"}")',
         InvalidCommandExpression),
        ('.load_csv(s, "https://example.org/x.csv")',
         InvalidCommandExpression),
        ('.load_csv(s, "file:/etc/passwd")', InvalidCommandExpression),
        (f'.import("{tmp_path / "secret.dl"}")', DatalogModuleError),
        (f'.load_atlas(a, "{tmp_path / "secret.nii"}", "{tmp_path / "l.csv"}")',
         InvalidCommandExpression),
        ('.load_atlas(a, kind="nilearn", fetcher="craddock_2012", '
         'url="http://127.0.0.1:9/x")', InvalidCommandExpression),
        ('.load_atlas(a, kind="destrieux")', InvalidCommandExpression),
    ):
        with pytest.raises(error, match="reads no|fetches no|downloads no"):
            nl.execute_datalog_program(statement)


def test_the_modules_an_engine_ships_are_imported(confined, tmp_path):
    shipped = tmp_path / "engine_modules"
    shipped.mkdir()
    (shipped / "vocabulary.dl").write_text("word(1).\n")
    nl = NeurolangDL()
    nl.program_ir.module_directories = (str(shipped),)
    nl.execute_datalog_program('.import("vocabulary.dl")')
    assert nl.execute_datalog_program("ans(x) :- word(x)") is not None


def test_a_module_of_a_package_stays_in_the_package(confined, tmp_path,
                                                    monkeypatch):
    """``package:path`` reads the modules of the package, not any file the
    path leads to, absolute or through ``..``."""
    secret = tmp_path / "secret.dl"
    secret.write_text("secret(1).\n")
    up = "/".join([".."] * 40)
    nl = NeurolangDL()
    for name in (f"neurolang:{secret}", f"neurolang:{up}{secret}"):
        with pytest.raises(DatalogModuleError, match="reads no"):
            nl.execute_datalog_program(f'.import("{name}")')
    # a module of one file has no directory of its own: not its neighbours
    (tmp_path / "single_file_module.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(DatalogModuleError, match="reads no"):
        nl.execute_datalog_program('.import("single_file_module:secret.dl")')


def test_the_context_a_jsonld_file_names_is_checked(confined, tmp_path):
    """rdflib reads the contexts a JSON-LD file names: a confined session
    loads the context written in the file, not one it names."""
    secret = tmp_path / "secret.json"
    secret.write_text('{"@context": {"p": "http://example.org/secret"}}')
    ontology = confined / "o.jsonld"
    for context in (secret.as_uri(), "http://127.0.0.1:9/context"):
        ontology.write_text(json.dumps({"@context": context, "@id": "urn:a"}))
        with pytest.raises(ConfinedError, match="fetches no address"):
            NeurolangPDL().load_ontology(str(ontology))
    ontology.write_text(json.dumps(
        {"@context": {"p": "urn:p"}, "@id": "urn:a", "p": "x"}
    ))
    NeurolangPDL().load_ontology(str(ontology))


def test_the_links_of_the_data_are_the_servers(confined, tmp_path):
    shared = tmp_path / "cache"
    shared.mkdir()
    (shared / "atlas.nii").write_bytes(b"")
    (confined / "atlas").symlink_to(shared)
    check_read(confined / "atlas" / "atlas.nii")
    with pytest.raises(ConfinedError):
        check_read(confined / "atlas" / ".." / ".." / "cache" / "atlas.nii")


def test_what_the_server_runs_is_not_confined(confined, tmp_path):
    """Building an engine (its datalog_init) runs lifted(), in its own
    context: the statements of the other threads stay confined."""
    import threading

    seen = []
    with lifted():
        check_read(tmp_path / "engine.tck")
        check_write(tmp_path / "index.cache")
        thread = threading.Thread(target=lambda: seen.append(
            pytest.raises(ConfinedError, check_read, tmp_path / "x")))
        thread.start()
        thread.join()
    assert seen
    with pytest.raises(ConfinedError):
        check_read(tmp_path / "engine.tck")


def test_an_admins_session_fetches_any_address_but_no_file(
    confined, monkeypatch
):
    with pytest.raises(ConfinedError, match="fetches no address"):
        check_read("https://example.org/ontology.owl", "ontology")
    monkeypatch.setenv(ANY_ADDRESS_ENV, "1")
    check_read("https://example.org/ontology.owl", "ontology")
    check_read("https://other.org/sparql", "endpoint")
    # the files stay confined, those of file: and the other schemes too
    for address in ("file:///etc/passwd", "s3://bucket/key", "ftp://h/f"):
        with pytest.raises(ConfinedError, match="fetches no address"):
            check_read(address, "ontology")
    with pytest.raises(ConfinedError, match="reads no file"):
        check_read("/etc/passwd")
    with pytest.raises(ConfinedError, match="writes no"):
        check_write("/tmp/out.csv")


def test_a_confined_session_asks_the_endpoints_allowed(confined, monkeypatch):
    allowed = "https://example.org/sparql"
    with pytest.raises(ConfinedError, match="fetches no address"):
        check_read(allowed, "endpoint")
    monkeypatch.setenv(ENDPOINTS_ENV, f"{allowed}\nhttps://other.org/a b")
    check_read(allowed, "endpoint")
    check_read("https://other.org/a", "endpoint")
    # whole addresses: another path, or a longer address, is not allowed
    for address in (allowed + "/more", "https://example.org/",
                    "https://example.org/sparq", "https://other.org/b"):
        with pytest.raises(ConfinedError, match="fetches no address"):
            check_read(address, "endpoint")
    # it opens no file
    with pytest.raises(ConfinedError, match="reads no file"):
        check_read("/etc/passwd")
