// The statements a session has run, to save it, open it, or run again what it
// defined after the engine is restarted (a stopped query ends the worker).

const FORMAT = "neurolang-repl-session";
const MAX_ENTRIES = 500;
const MAX_TEXT = 20000;

// A statement that loads a file as a relation (an uploaded one, on the page),
// a table (.load), an image (.image) or an ontology (.ontology), or names or
// describes a relation for the query assistant (.rename, .document).
const LOAD = /^\.(load\s|image\s|ontology\s|rename\s|document\s*\()/;

// Whether *text* defines a rule, whose head is not the answer, or loads a
// relation: the statements that leave something in the session. A query only asks.
export function definesRules(text) {
  if (LOAD.test(text)) return true;
  return text.split("\n").some((line) => {
    const head = /^\s*([A-Za-z_]\w*)\s*\(.*(:-|←)/.exec(line);
    return head !== null && head[1] !== "ans";
  });
}

// The file a statement loads (.load NAME, .image NAME, .ontology NAME), or null.
function loadedFile(text) {
  const match = /^\.(?:load|image|ontology)\s+(?:'([^']*)'|"([^"]*)"|(\S+))/.exec(text);
  return match ? match[1] ?? match[2] ?? match[3] : null;
}

// The *entries* without those loading a file of *names*, removed from the
// session (.uploads remove): they are not run again when the session is.
export function withoutUploads(entries, names) {
  const removed = new Set(names);
  return entries.filter(({ text }) => !removed.has(loadedFile(text)));
}

// The texts that give a session's rules back: ``.clear`` first if asked, then
// the statements that define rules.
export function replayTexts(entries, { clear = false } = {}) {
  const texts = clear ? [".clear"] : [];
  for (const { text } of entries) if (definesRules(text)) texts.push(text);
  return texts;
}

export class Session {
  constructor() {
    this.entries = [];
  }

  // Keep *text* as the session's.
  add(text) {
    const kept = text.trim();
    if (!kept || (kept.startsWith(".") && !LOAD.test(kept))) return;
    this.entries.push({ text: kept });
    if (this.entries.length > MAX_ENTRIES) this.entries.shift();
  }

  replace(entries) {
    this.entries = entries.map((entry) => ({ ...entry }));
  }

  // The text of the file that saves the session, with what is in the code box.
  serialise(box) {
    return JSON.stringify({ format: FORMAT, version: 1, box, entries: this.entries }, null, 2);
  }
}

// The entry of a saved file, or an Error saying it is not one.
function parseEntry(entry) {
  if (typeof entry?.text !== "string" || entry.text.length > MAX_TEXT) {
    throw new Error("This session has a statement that is not valid.");
  }
  return { text: entry.text };
}

// The JSON of a saved file, or an Error saying it is not a saved session.
function readSession(text) {
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    throw new Error("This file is not a saved session: it is not JSON.");
  }
  if (data?.format !== FORMAT || data.version !== 1 || !Array.isArray(data.entries)) {
    throw new Error("This file is not a saved NeuroLang session.");
  }
  if (data.entries.length > MAX_ENTRIES) throw new Error("This session has too many statements.");
  return data;
}

// The session of a saved file: its entries and the code box, or
// an Error saying what is wrong with the file.
export function parseSession(text) {
  const data = readSession(text);
  const box = typeof data.box === "string" && data.box.length <= MAX_TEXT ? data.box : "";
  return { entries: data.entries.map(parseEntry), box };
}
