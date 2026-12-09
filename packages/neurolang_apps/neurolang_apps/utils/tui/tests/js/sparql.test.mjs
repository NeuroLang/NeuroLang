import { test } from "node:test";
import assert from "node:assert/strict";

import { acceptHeader, constructTriples, endpointFileName } from "../../../../../../../doc/_static/repl/sparql.js";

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

test("the query asked when the page gives only an address is a CONSTRUCT, bounded", async () => {
  const { SETTINGS } = await import("../../../../../../../doc/_static/repl/settings.js");
  assert.match(SETTINGS.sparql.default_query, /^CONSTRUCT .* LIMIT \d+$/);
});
