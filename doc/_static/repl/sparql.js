// The triples of a SPARQL endpoint, asked by the page: the server fetches no
// address given by a statement (neurolang.confine), so the browser asks, and
// uploads the reply as the file of an ontology.
import { SETTINGS } from "./settings.js";

// The Accept header of *formats*: each type weighs less than the one before.
export function acceptHeader(formats) {
  const { q_step: step } = SETTINGS.sparql;
  return Object.keys(formats)
    .map((type, rank) => (rank ? `${type};q=${(1 - rank * step).toFixed(1)}` : type))
    .join(", ");
}

// The triples *query* (a CONSTRUCT) gives at *endpoint*: their bytes and the
// extension of their format. The endpoint must allow the page (CORS); *cancel*
// is an AbortSignal that stops the question.
export async function constructTriples(endpoint, query, cancel, fetcher = fetch) {
  const { timeout_s: seconds, formats } = SETTINGS.sparql;
  let reply;
  try {
    reply = await fetcher(endpoint, {
      method: "POST",
      headers: { Accept: acceptHeader(formats) },
      body: new URLSearchParams({ query }),
      signal: AbortSignal.any([AbortSignal.timeout(seconds * 1000), ...(cancel ? [cancel] : [])]),
    });
  } catch (error) {
    if (error.name === "TimeoutError") throw new Error(`no answer in ${seconds} s`);
    if (error.name === "AbortError") throw new Error("cancelled");
    throw new Error(`${error.message}: the endpoint is down or does not allow this page (CORS)`);
  }
  if (!reply.ok) throw new Error(`answered ${reply.status} ${reply.statusText}`.trim());
  const type = (reply.headers.get("Content-Type") ?? "").split(";")[0].trim().toLowerCase();
  if (!Object.hasOwn(formats, type)) throw new Error(`answered ${type || "no type"}, not RDF triples`);
  return { bytes: new Uint8Array(await reply.arrayBuffer()), extension: formats[type] };
}

// The query *query* asking at most *records* solutions: with a LIMIT of
// *records*, unless it has one of its own, which is not over max_records.
export function limitedQuery(query, records) {
  const { max_records: most } = SETTINGS.sparql;
  const own = /\bLIMIT\s+(\d+)\s*$/i.exec(query);
  if (own && Number(own[1]) > most) throw new Error(`its LIMIT is over ${most} records, the most a load asks`);
  if (own) return query;
  if (!(records >= 1 && records <= most)) throw new Error(`the records are 1 to ${most}`);
  return `${query} LIMIT ${records}`;
}

// A short hash of *text* (djb2), in base 36.
function shortHash(text) {
  let hash = 5381;
  for (const char of text) hash = (hash * 33 + char.codePointAt(0)) >>> 0;
  return hash.toString(36);
}

// The name of the file of the triples of *query* at *endpoint*: the *stem*
// given, else its host and a hash of the query, then the extension of the reply.
export function endpointFileName(endpoint, extension, query, stem = "") {
  const base = stem || `${new URL(endpoint).hostname}-${shortHash(query)}`;
  return base.endsWith(extension) ? base : `${base}${extension}`;
}

const quote = (text) => `'${text.replaceAll("'", `'"'"'`)}'`;

// The statement *statement* of an .ontology telling the assistant *description*
// (on one line, quoted), if there is one.
export function withDescription(statement, description) {
  const text = description.replace(/\s+/g, " ").trim();
  if (text.startsWith("--")) throw new Error("the description cannot start with --");
  return text ? `${statement} --description ${quote(text)}` : statement;
}

// The statement loading the endpoint *endpoint* live: its classes and
// properties of *query* (one line), asked again at each query by the session,
// and the template relations *relations* (the text of a JSON mapping from names to columns and pattern), if any.
export function liveCommand(endpoint, query, description = "", relations = "") {
  // a # outside <IRI>s and "strings" starts a comment, which one line would swallow with the rest
  if (/^(?:<[^<>\s]*>|"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|[^#<"'])*#/.test(query)) {
    throw new Error("remove the # comments of the query for a live load");
  }
  const declared = relations.trim() ? ` --relations ${quote(JSON.stringify(JSON.parse(relations)))}` : "";
  return withDescription(`.ontology ${quote(endpoint)} --query ${quote(query.replace(/\s+/g, " ").trim())} --live${declared}`, description);
}
