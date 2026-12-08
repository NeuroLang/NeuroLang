// The triples of a SPARQL endpoint, asked by the page: the server fetches no
// address given by a statement (neurolang.confine), so the browser asks, and
// uploads the reply as the file of an ontology.
import { SETTINGS } from "./settings.js";

// The triples *query* (a CONSTRUCT) gives at *endpoint*: their bytes and the
// extension of their format. The endpoint must allow the page (CORS).
export async function constructTriples(endpoint, query, fetcher = fetch) {
  const { timeout_s: seconds, formats } = SETTINGS.sparql;
  const reply = await fetcher(endpoint, {
    method: "POST",
    headers: { Accept: Object.keys(formats).join(", ") },
    body: new URLSearchParams({ query }),
    signal: AbortSignal.timeout(seconds * 1000),
  });
  if (!reply.ok) throw new Error(`answered ${reply.status} ${reply.statusText}`.trim());
  const type = (reply.headers.get("Content-Type") ?? "").split(";")[0].trim();
  if (!(type in formats)) throw new Error(`answered ${type || "no type"}, not RDF triples`);
  return { bytes: new Uint8Array(await reply.arrayBuffer()), extension: formats[type] };
}

// The name of the file of the triples of *endpoint*: its host, then the extension.
export function endpointFileName(endpoint, extension) {
  return `${new URL(endpoint).hostname}${extension}`;
}
