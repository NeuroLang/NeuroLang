// The rules of the code in the box, to relate each to the node of the graph and
// the plan of the predicate it defines. A rule goes on while a bracket is open,
// on a line that starts with a space, and after a line ending with a comma or
// ":-", as the REPL's statements do (see layout.js); its head is the predicate
// before the first bracket. Brackets in strings and comments count for nothing.

import { tokens } from "./highlight.js";

const HEAD = /^`?([^`(\s:]+)`?\s*\(/;
// The line endings continuing a rule: those of _CONTINUED in llm/comments.py, and "←".
const CONTINUES = /(:-|←|,|&|\||\/\/|∧)\s*$/;

// The [{ name, comment, start, end }] of the rules of *text*, *end* being that of its last line and
// *comment* the comment lines (% ...) just above it, as one text.
export function rules(text) {
  const found = [];
  let depth = 0, continued = false, offset = 0, current = null, comment = [];
  for (const line of text.split("\n")) {
    const start = offset;
    offset += line.length + 1;
    if (depth <= 0 && !continued && line.startsWith("%")) {
      comment.push(line.replace(/^%+/, "").trim());
      current = null;
      continue;
    }
    if (depth <= 0 && !continued && !/^\s/.test(line) && line.trim()) {
      const head = HEAD.exec(line); // a new statement: a rule, or a command and the like
      current = head && !line.startsWith(".") ? { name: head[1], comment: comment.join(" "), start, end: start } : null;
      comment = [];
      if (current) found.push(current);
    }
    if (current && line.trim()) current.end = start + line.length;
    for (const [kind, fragment] of tokens(line)) {
      if (kind === "string" || kind === "comment") continue;
      for (const char of fragment) depth += "([{".includes(char) ? 1 : ")]}".includes(char) ? -1 : 0;
    }
    if (line.trim()) continued = CONTINUES.test(line);
  }
  return found;
}

// The name of the predicate defined by the rule of *text* the caret at *caret* is in, or null.
export function ruleAt(text, caret) {
  return rules(text).find((rule) => caret >= rule.start && caret <= rule.end)?.name ?? null;
}

// The first rule of *text* defining the predicate *name*, as { start, end }, or null.
export function ruleOf(text, name) {
  return rules(text).find((rule) => rule.name === name) ?? null;
}

// The code of *text*: without its comment lines (% ...) and its spaces, what a summary is of.
export function codeOf(text) {
  return text.split("\n").filter((line) => !/^\s*%/.test(line)).join("").replace(/\s+/g, "");
}
