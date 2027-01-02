// What the page tells when the engine does not start: in plain words, what
// to do, with the technical message kept apart.

export function explainStartError(message) {
  const text = String(message ?? "");
  const taken = text.match(/(All \d+ places for guests|A guest has at most \d+ sessions)[^]*/); // the guests' cap, said as the server does
  if (taken) return { summary: taken[0], detail: text };
  if (/<!doctype|not valid json|unexpected token '</i.test(text)) {
    return { summary: "The files of the engine were not found on the server: this is a problem of the site, not of your query.", detail: text };
  }
  if (/failed to fetch|networkerror|load failed|network/i.test(text)) {
    return { summary: "The server could not download the engine's data. Try again.", detail: text };
  }
  if (/memory/i.test(text)) {
    return { summary: "The server ran out of memory while building the engine. Try again.", detail: text };
  }
  return { summary: "The engine could not start. Try again.", detail: text };
}
