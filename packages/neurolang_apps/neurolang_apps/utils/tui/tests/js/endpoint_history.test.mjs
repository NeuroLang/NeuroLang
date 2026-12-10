import assert from "node:assert/strict";
import test from "node:test";
import { SETTINGS } from "../../../../../../../doc/_static/repl/settings.js";
import { EndpointHistory, endpointLabel } from "../../../../../../../doc/_static/repl/endpoint_history.js";

class Storage {
  constructor() { this.items = {}; }
  getItem(key) { return this.items[key] ?? null; }
  setItem(key, value) { this.items[key] = String(value); }
}

const load = (url, extra = {}) => ({ url, query: "", records: "10000", name: "", description: "", live: false, ...extra });

test("a load is kept with what the form held, between visits", () => {
  const storage = new Storage();
  const entry = load("https://a.org/sparql", { query: "CONSTRUCT { ?s ?p ?o } WHERE { ?s ?p ?o }", records: "50", name: "mine", description: "Brain anatomy.", live: false });
  new EndpointHistory(storage).add(entry);
  assert.deepEqual(new EndpointHistory(storage).entries, [entry]);
});

test("the newest come first; one asked again moves to the front, not twice", () => {
  const history = new EndpointHistory(new Storage());
  history.add(load("https://a.org"));
  history.add(load("https://b.org"));
  history.add(load("https://a.org"));
  assert.deepEqual(history.newest().map((entry) => entry.url), ["https://a.org", "https://b.org"]);
});

test("the same endpoint with another query, records, name or Live box is another entry", () => {
  const history = new EndpointHistory(new Storage());
  history.add(load("https://a.org"));
  history.add(load("https://a.org", { query: "q" }));
  history.add(load("https://a.org", { records: "5" }));
  history.add(load("https://a.org", { name: "n" }));
  history.add(load("https://a.org", { live: true }));
  assert.equal(history.entries.length, 5);
});

test("the same load with another description is one entry, the newer description kept", () => {
  const history = new EndpointHistory(new Storage());
  history.add(load("https://a.org", { description: "old" }));
  history.add(load("https://a.org", { description: "new" }));
  assert.deepEqual(history.entries.map((entry) => entry.description), ["new"]);
});

test("an entry kept before the description existed still loads, with none", () => {
  const storage = new Storage();
  const { description, ...legacy } = load("https://a.org", { query: "q", live: true });
  storage.setItem("neurolang-repl-endpoints", JSON.stringify([legacy]));
  assert.deepEqual(new EndpointHistory(storage).entries, [load("https://a.org", { query: "q", live: true, records: "" })]);
});

test("a description that is not a text is not kept", () => {
  const history = new EndpointHistory(new Storage());
  history.add(load("https://a.org", { description: 5 }));
  assert.deepEqual(history.entries, []);
});

test("the oldest go past the limit, which settings.yaml gives by default", () => {
  const history = new EndpointHistory(new Storage(), 2);
  ["a", "b", "c"].forEach((host) => history.add(load(`https://${host}.org`)));
  assert.deepEqual(history.newest().map((entry) => entry.url), ["https://c.org", "https://b.org"]);
  assert.equal(new EndpointHistory().limit, 20);
});

test("one asked again at the limit moves to the front and keeps the others, the oldest alone go", () => {
  const history = new EndpointHistory(new Storage(), 2);
  ["a", "b", "a", "c"].forEach((host) => history.add(load(`https://${host}.org`)));
  assert.deepEqual(history.newest().map((entry) => entry.url), ["https://c.org", "https://a.org"]);
  history.add(load("https://a.org"));
  assert.deepEqual(history.newest().map((entry) => entry.url), ["https://a.org", "https://c.org"]);
});

test("a live load is the same whatever file name or records the form held, and keeps none", () => {
  const history = new EndpointHistory(new Storage());
  history.add(load("https://a.org", { live: true, name: "" }));
  history.add(load("https://a.org", { live: true, name: "stale", records: "5" }));
  assert.deepEqual(history.entries, [load("https://a.org", { live: true, records: "" })]);
  history.add(load("https://a.org", { name: "stale" }));
  assert.equal(history.entries.length, 2); // a file load keeps its name
});

test("an entry that is not a load is not kept", () => {
  const history = new EndpointHistory(new Storage());
  history.add(load(""));
  history.add({ url: "https://a.org" });
  history.add(load("https://a.org", { records: 5 }));
  history.add(load("https://a.org", { live: "yes" }));
  history.add(null);
  assert.deepEqual(history.entries, []);
});

test("a corrupted storage gives an empty history, or its valid entries", () => {
  const storage = new Storage();
  storage.setItem("neurolang-repl-endpoints", "{not json");
  assert.deepEqual(new EndpointHistory(storage).entries, []);
  storage.setItem("neurolang-repl-endpoints", JSON.stringify({ url: "https://a.org" }));
  assert.deepEqual(new EndpointHistory(storage).entries, []);
  storage.setItem("neurolang-repl-endpoints", JSON.stringify([load("https://a.org"), "text", null, { url: "https://b.org" }, { ...load("https://c.org"), extra: 1 }]));
  assert.deepEqual(new EndpointHistory(storage).entries, [load("https://a.org"), load("https://c.org")]);
});

test("a refused or full storage loses only the next visit, never throws", () => {
  const refused = { getItem() { throw new Error("no"); }, setItem() { throw new Error("no"); } };
  const history = new EndpointHistory(refused);
  history.add(load("https://a.org"));
  assert.equal(history.entries.length, 1); // in this visit still
  history.forget(load("https://a.org"));
  assert.equal(history.entries.length, 0);
});

test("a forgotten entry is gone from the storage too", () => {
  const storage = new Storage();
  const history = new EndpointHistory(storage);
  history.add(load("https://a.org"));
  history.add(load("https://b.org"));
  history.forget(load("https://a.org"));
  assert.deepEqual(new EndpointHistory(storage).entries, [load("https://b.org")]);
});

test("a menu line names the endpoint, a start of its query on one line, and Live", () => {
  assert.equal(endpointLabel(load("https://a.org")), "https://a.org");
  assert.equal(endpointLabel(load("https://a.org", { query: "CONSTRUCT {\n ?s ?p ?o }", live: true }), 40), "https://a.org · CONSTRUCT { ?s ?p ?o } · live");
  assert.equal(endpointLabel(load("a.org", { query: "abcdefghij" }), 5), "a.org · abcde…");
  assert.equal(endpointLabel(load("https://a.org", { live: true })), `https://a.org · ${SETTINGS.history.endpoint_live}`);
});

test("a long address is cut as a long query is, so that a line of the menu stays short", () => {
  assert.equal(endpointLabel(load("https://example.org/sparql"), 12), "https://exam…");
});
