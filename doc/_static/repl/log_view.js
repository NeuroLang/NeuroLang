// What the log of a query shows when it is folded: its last line, which
// says how long the query took, or why it failed.

// The first line of a log that runs a query (utils/tui/app.py).
const PROGRESS = "Running query...";

const linesOf = (text) => text.split("\n").map((line) => line.trim()).filter(Boolean);

export function logSummary(text) {
  return linesOf(text).at(-1) ?? "";
}

// What a failed query's log says in a line: the title of the error that the
// engine formats ("Undefined symbol — symbol not found"; every title has the
// dash), not the progress line that comes before it; the last line of a
// traceback; else the first line that is not the progress line.
export function failureHeadline(text) {
  const lines = linesOf(text);
  if (/^Traceback/.test(lines[0])) return lines.at(-1);
  return lines.find((line) => line.includes(" — ") && !line.startsWith("note:")) ?? lines.find((line) => line !== PROGRESS) ?? "";
}

// Where a parse error says that *source* is wrong ("Location: line 1, column
// 22"): the offset of that place in it, or null when the log gives none, or
// when a dot-command splits the source: the engine counts lines from its chunk.
export function errorOffset(text, source) {
  const match = /Location: line (\d+), column (\d+)/.exec(text);
  const lines = source.split("\n");
  if (!match || match[1] > lines.length || lines.some((row) => row.startsWith("."))) return null;
  const [line, column] = [Number(match[1]), Number(match[2])];
  if (line < 1 || column < 1) return null;
  const before = lines.slice(0, line - 1).reduce((total, row) => total + row.length + 1, 0);
  return before + [...lines[line - 1]].slice(0, column - 1).join("").length;
}
