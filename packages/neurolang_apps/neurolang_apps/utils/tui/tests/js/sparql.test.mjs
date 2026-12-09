import { test } from "node:test";
import assert from "node:assert/strict";

import { constructTriples, endpointFileName } from "../../../../../../../doc/_static/repl/sparql.js";

const answering = (status, type, body = "") => async (url, init) => {
  answering.asked = { url, init };
  return new Response(body, { status, headers: type ? { "Content-Type": type } : {} });
};

test("a CONSTRUCT is posted to the endpoint, accepting RDF", async () => {
  const triples = "<http://a> <http://b> <http://c> .\n";
  const got = await constructTriples("https://e.org/sparql", "CONSTRUCT {} WHERE {}", answering(200, "application/n-triples; charset=utf-8", triples));
  assert.equal(answering.asked.url, "https://e.org/sparql");
  assert.equal(answering.asked.init.body.get("query"), "CONSTRUCT {} WHERE {}");
  assert.match(answering.asked.init.headers.Accept, /application\/n-triples, text\/turtle/);
  assert.equal(got.extension, ".nt");
  assert.equal(new TextDecoder().decode(got.bytes), triples);
});

test("a reply that is not triples, or an error, is refused", async () => {
  await assert.rejects(constructTriples("https://e.org/s", "q", answering(200, "application/sparql-results+json")), /not RDF triples/);
  await assert.rejects(constructTriples("https://e.org/s", "q", answering(503, null)), /answered 503/);
});

test("the file is named by the host of the endpoint", () => {
  assert.equal(endpointFileName("https://bgee.org/sparql", ".ttl"), "bgee.org.ttl");
});

test("the query asked when the page gives only an address is a CONSTRUCT, bounded", async () => {
  const { SETTINGS } = await import("../../../../../../../doc/_static/repl/settings.js");
  assert.match(SETTINGS.sparql.default_query, /^CONSTRUCT .* LIMIT \d+$/);
});
