import { test } from "node:test";
import assert from "node:assert/strict";

import { acceptHeader, limitedQuery, constructTriples, endpointFileName, liveCommand, withDescription } from "../../../../../../../doc/_static/repl/sparql.js";

const answering = (status, type, body = "") => async (url, init) => {
  answering.asked = { url, init };
  return new Response(body, { status, headers: type ? { "Content-Type": type } : {} });
};

test("a CONSTRUCT is posted to the endpoint, accepting RDF", async () => {
  const triples = "<http://a> <http://b> <http://c> .\n";
  const got = await constructTriples("https://e.org/sparql", "CONSTRUCT {} WHERE {}", undefined, answering(200, "application/N-Triples; charset=utf-8", triples));
  assert.equal(answering.asked.url, "https://e.org/sparql");
  assert.equal(answering.asked.init.body.get("query"), "CONSTRUCT {} WHERE {}");
  assert.match(answering.asked.init.headers.Accept, /^application\/n-triples, text\/turtle;q=0\.9, application\/rdf\+xml;q=0\.8/);
  assert.ok(answering.asked.init.signal instanceof AbortSignal);
  assert.equal(got.extension, ".nt");
  assert.equal(new TextDecoder().decode(got.bytes), triples);
});

test("a reply that is not triples, or an error, is refused", async () => {
  await assert.rejects(constructTriples("https://e.org/s", "q", undefined, answering(200, "application/sparql-results+json")), /not RDF triples/);
  await assert.rejects(constructTriples("https://e.org/s", "q", undefined, answering(503, null)), /answered 503/);
});

test("the file is named by the host and the query, with the extension of the reply", () => {
  const first = endpointFileName("https://bgee.org/sparql", ".ttl", "CONSTRUCT {} WHERE {}");
  assert.match(first, /^bgee\.org-[0-9a-z]+\.ttl$/);
  assert.notEqual(first, endpointFileName("https://bgee.org/sparql", ".ttl", "CONSTRUCT { ?a ?b ?c } WHERE {}"));
  assert.equal(endpointFileName("https://bgee.org/sparql", ".nt", "q", "mine"), "mine.nt");
  assert.equal(endpointFileName("https://bgee.org/sparql", ".nt", "q", "mine.nt"), "mine.nt");
});

test("a cancelled question, a timeout and a refusal say so", async () => {
  const stopped = new AbortController();
  stopped.abort();
  const failing = (error) => async () => { throw error; };
  const named = (name) => Object.assign(new Error("x"), { name });
  await assert.rejects(constructTriples("https://e.org/s", "q", stopped.signal, failing(named("AbortError"))), /cancelled/);
  await assert.rejects(constructTriples("https://e.org/s", "q", undefined, failing(named("TimeoutError"))), /no answer in \d+ s/);
  await assert.rejects(constructTriples("https://e.org/s", "q", undefined, failing(new TypeError("Failed to fetch"))), /CORS/);
});

test("the Accept header weighs each format less than the one before", () => {
  assert.equal(acceptHeader({ "a/b": ".a", "c/d": ".c", "e/f": ".e" }), "a/b, c/d;q=0.9, e/f;q=0.8");
});

test("the query asked when the page gives only an address is a CONSTRUCT, which a load bounds", async () => {
  const { SETTINGS } = await import("../../../../../../../doc/_static/repl/settings.js");
  assert.match(SETTINGS.sparql.default_query, /^CONSTRUCT /);
  assert.match(SETTINGS.sparql.default_query, /owl#ObjectProperty/); // the properties are predicates too
  assert.ok(1 <= SETTINGS.sparql.records && SETTINGS.sparql.records <= SETTINGS.sparql.max_records);
});

test("a load asks the records given, up to the most, unless the query has its LIMIT", async () => {
  const { SETTINGS } = await import("../../../../../../../doc/_static/repl/settings.js");
  const most = SETTINGS.sparql.max_records;
  assert.equal(limitedQuery("CONSTRUCT {} WHERE {}", 5), "CONSTRUCT {} WHERE {} LIMIT 5");
  assert.equal(limitedQuery("CONSTRUCT {} WHERE {} limit 7", 5), "CONSTRUCT {} WHERE {} limit 7");
  assert.throws(() => limitedQuery("CONSTRUCT {} WHERE {}", most + 1), /records are 1 to/);
  assert.throws(() => limitedQuery("CONSTRUCT {} WHERE {}", 0), /records are 1 to/);
  assert.throws(() => limitedQuery(`CONSTRUCT {} WHERE {} LIMIT ${most + 1}`, 5), /over/);
});

test("a live load is the .ontology statement, its query on one line and quoted", () => {
  assert.equal(
    liveCommand("https://e.org/sparql", "CONSTRUCT { ?c a <http://x#C> }\n WHERE { ?c ?p 'it''s' } LIMIT 5"),
    ".ontology 'https://e.org/sparql' --query 'CONSTRUCT { ?c a <http://x#C> } WHERE { ?c ?p '\"'\"'it'\"'\"''\"'\"'s'\"'\"' } LIMIT 5' --live",
  );
});

test("a live load with a description ends with it, on one line and quoted; none adds nothing", () => {
  const live = ".ontology 'https://e.org/sparql' --query 'CONSTRUCT {} WHERE {}' --live";
  assert.equal(liveCommand("https://e.org/sparql", "CONSTRUCT {} WHERE {}", "  Brain\n anatomy: it's  nested. "), `${live} --description 'Brain anatomy: it'\"'\"'s nested.'`);
  assert.equal(liveCommand("https://e.org/sparql", "CONSTRUCT {} WHERE {}", " \n "), live);
});

test("a live load with relations has them as one quoted JSON mapping, and refuses a text that is not JSON", () => {
  const live = ".ontology 'https://e.org/sparql' --query 'CONSTRUCT {} WHERE {}' --live";
  const relations = '{ "r": {"columns": ["a"],\n "pattern": "?a ?p ?o"} }';
  assert.equal(liveCommand("https://e.org/sparql", "CONSTRUCT {} WHERE {}", "", relations), `${live} --relations '{"r":{"columns":["a"],"pattern":"?a ?p ?o"}}'`);
  assert.equal(liveCommand("https://e.org/sparql", "CONSTRUCT {} WHERE {}", "", "  "), live);
  assert.throws(() => liveCommand("https://e.org/sparql", "CONSTRUCT {} WHERE {}", "", "{oops"), SyntaxError);
});

test("a description starting with -- is refused, as the REPL could not read it", () => {
  assert.throws(() => withDescription(".ontology 'a.ttl'", "  --x"), /cannot start with --/);
});

test("the statement of an uploaded copy takes the description the same way", () => {
  assert.equal(withDescription(".ontology 'a.ttl'", "Staff."), ".ontology 'a.ttl' --description 'Staff.'");
  assert.equal(withDescription(".ontology 'a.ttl'", ""), ".ontology 'a.ttl'");
});

test("a live load refuses a # comment, which one line would swallow, but keeps # in IRIs and strings", () => {
  assert.throws(() => liveCommand("https://e.org/sparql", "CONSTRUCT {} # all\nWHERE {}"), /remove the # comments/);
  assert.match(liveCommand("https://e.org/sparql", 'CONSTRUCT { ?c a <http://x#C> } WHERE { ?c ?p "a#b" }'), /<http:\/\/x#C>.*"a#b"/);
});
