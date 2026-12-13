// The SPARQL endpoints the page loaded, each with what it was asked, kept
// between visits: the history of the endpoint form, beside those of the code
// box (history.js) and of the assistant's box (asked.js).
import { SETTINGS } from "./settings.js";

const KEY = "neurolang-repl-endpoints";
const TEXTS = ["url", "query", "records", "name", "description"]; // the form's texts; its Live box is a boolean
const DEFAULTS = { description: "" }; // an entry kept before a text existed has none

// The entry *entry* as the form holds it, or null if it is not one; a live one has no file name nor records (the form's are disabled).
function entryOf(entry) {
  const texts = TEXTS.map((field) => entry?.[field] ?? DEFAULTS[field]);
  if (!texts.every((text) => typeof text === "string") || !texts[0] || typeof entry.live !== "boolean") return null;
  const kept = { ...Object.fromEntries(TEXTS.map((field, index) => [field, texts[index]])), live: entry.live, ...(entry.relations && typeof entry.relations === "string" ? { relations: entry.relations } : {}) }; // the live relations (JSON text), if it has some
  return entry.live ? { ...kept, name: "", records: "" } : kept;
}

// Two entries asked the same but for their description are one: the newer replaces the older.
const same = (a, b) => a.live === b.live && (a.relations ?? "") === (b.relations ?? "") && TEXTS.every((field) => field === "description" || a[field] === b[field]);

// The menu line of *entry*: its endpoint, a start of its query, and whether it was live.
export function endpointLabel({ url, query, live }, width = SETTINGS.history.endpoint_width, mark = SETTINGS.history.endpoint_live) {
  const shortened = (text) => (text.length > width ? `${text.slice(0, width)}…` : text);
  return [shortened(url), shortened(query.replace(/\s+/g, " ").trim()), live ? mark : ""].filter(Boolean).join(" · ");
}

export class EndpointHistory {
  // *storage* keeps the entries between visits (localStorage), if given.
  constructor(storage = null, limit = SETTINGS.history.endpoints) {
    this.storage = storage;
    this.limit = limit;
    this.entries = [];
    try {
      const saved = JSON.parse(storage?.getItem(KEY) ?? "[]");
      if (Array.isArray(saved)) this.entries = saved.map(entryOf).filter(Boolean);
    } catch {
      this.entries = [];
    }
  }

  // Keep the load of *entry* (its *url*, *query*, *records*, *name*, *description* and whether it is *live*), as
  // the form held them, at the front; one asked again moves there, not twice.
  add(entry) {
    entry = entryOf(entry);
    if (!entry) return;
    this.entries = this.entries.filter((kept) => !same(kept, entry));
    this.entries.push(entry);
    if (this.entries.length > this.limit) this.entries.splice(0, this.entries.length - this.limit);
    this.save();
  }

  // Forget the entry the same as *entry*.
  forget(entry) {
    this.entries = this.entries.filter((kept) => !same(kept, entry));
    this.save();
  }

  save() {
    try {
      this.storage?.setItem(KEY, JSON.stringify(this.entries));
    } catch {
      // A full or refused storage only loses the next visit's history.
    }
  }

  // The entries, the newest first.
  newest() {
    return [...this.entries].reverse();
  }
}
