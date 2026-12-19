// The rules of the code in the box, to relate each to the node of the graph and
// the plan of the predicate it defines. A rule goes on while a bracket is open,
// and after a line ending, its comment left out, with one of the CONTINUATIONS, as the
// statements of tui/statements.py do; a blank line ends a rule; its head is the predicate
// before the first bracket. Brackets in strings and comments count for nothing.

import { tokens } from "./highlight.js";

const HEAD = /^`?([^`(\s:]+)`?\s*\(/;
// The line endings continuing a rule: DATALOG_CONTINUATIONS of tui/statements.py, the source of truth.
const CONTINUATIONS = [",", ":-", "←", "&", "|", "∧", "∨"];
const continues = (code) => CONTINUATIONS.some((ending) => code.trimEnd().endsWith(ending));

// The [{ name, comment, start, end }] of the rules of *text*, *end* being that of its last line and
// *comment* the comment lines (% ...) just above it, as one text.
export function rules(text) {
  const found = [];
  let depth = 0, continued = false, offset = 0, current = null, comment = [];
  for (const line of text.split("\n")) {
    const start = offset;
    offset += line.length + 1;
    if (!line.trim()) { // a blank line ends the statement, even in brackets
      depth = 0;
      continued = false;
      continue;
    }
    if (depth <= 0 && !continued && line.startsWith("%")) {
      comment.push(line.replace(/^%+/, "").trim());
      current = null;
      continue;
    }
    if (depth <= 0 && !continued) {
      const head = HEAD.exec(line.trimStart()); // a new statement: a rule, or a command and the like
      current = head && !line.startsWith(".") ? { name: head[1], comment: comment.join(" "), start, end: start } : null;
      comment = [];
      if (current) found.push(current);
    }
    if (current) current.end = start + line.length;
    let code = "";
    for (const [kind, fragment] of tokens(line)) {
      if (kind === "comment") continue;
      code += fragment;
      if (kind === "string") continue;
      for (const char of fragment) depth += "([{".includes(char) ? 1 : ")]}".includes(char) ? -1 : 0;
    }
    if (code.trim()) continued = continues(code);
  }
  return found;
}

// The name of the predicate defined by the rule of *text* the caret at *caret* is in, or null.
export function ruleAt(text, caret) {
  return rules(text).find((rule) => caret >= rule.start && caret <= rule.end)?.name ?? null;
}

// The rule of *text* defining the predicate *name* (the *nth* of them, the first by default), or null.
export function ruleOf(text, name, nth = 0) {
  return rules(text).filter((rule) => rule.name === name)[nth] ?? null;
}

// The code of *text*: without its comment lines (% ...) and its spaces, what a summary is of.
export function codeOf(text) {
  return text.split("\n").filter((line) => !/^\s*%/.test(line)).join("").replace(/\s+/g, "");
}

// The lines of *text* that are not dot-commands (.plan, .ontology ...), which end what ``.describe`` is given.
export function withoutCommands(text) {
  return text.split("\n").filter((line) => !/^\s*\.[A-Za-z]/.test(line)).join("\n").trim();
}
