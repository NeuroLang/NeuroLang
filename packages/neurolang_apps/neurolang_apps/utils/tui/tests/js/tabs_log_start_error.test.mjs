import assert from "node:assert/strict";
import test from "node:test";
import { answerLabel, tabAfter } from "../../../../../../../doc/_static/repl/tabs.js";
import { errorOffset, failureHeadline, logSummary } from "../../../../../../../doc/_static/repl/log_view.js";
import { explainStartError } from "../../../../../../../doc/_static/repl/start_error.js";

test("the arrow keys move between the shown tabs, round", () => {
  const tabs = ["table", "brain"];
  assert.equal(tabAfter(tabs, "table", "ArrowRight"), "brain");
  assert.equal(tabAfter(tabs, "brain", "ArrowRight"), "table");
  assert.equal(tabAfter(tabs, "table", "ArrowLeft"), "brain");
  assert.equal(tabAfter(tabs, "brain", "Home"), "table");
  assert.equal(tabAfter(tabs, "table", "End"), "brain");
  assert.equal(tabAfter(tabs, "table", "a"), null);
  assert.equal(tabAfter(["table"], "table", "ArrowRight"), "table");
});

test("an answer's tab is its query's name and its number of rows", () => {
  assert.equal(answerLabel({ title: "terms", total: 12 }, 0), "terms · 12");
  assert.equal(answerLabel({ title: "regions_front", total: 1 }, 1), "regions_front · 1");
  assert.equal(answerLabel({ title: "", total: 0 }, 2), "Answer 3 · 0");
});

test("a folded log is its last line", () => {
  assert.equal(logSummary("Running query...\n516 rows\nQuery completed in 1.76 s\n\n"), "Query completed in 1.76 s");
  assert.equal(logSummary(" \n"), "");
});

test("a failure is headed by the engine's error title, not by the progress line", () => {
  const undefinedSymbol = "Running query...\nnote: predicate nonexistent has no facts or rules\nUndefined symbol — symbol not found\n  Error: Symbol not found nonexistent";
  assert.equal(failureHeadline(undefinedSymbol), "Undefined symbol — symbol not found");
  const didYouMean = "Running query...\nnote: predicate persn has no facts or rules — did you mean person?\nArity mismatch — wrong number of arguments\n  Error: x";
  assert.equal(failureHeadline(didYouMean), "Arity mismatch — wrong number of arguments");
  assert.equal(failureHeadline("Traceback (most recent call last):\n  File x\nValueError: boom"), "ValueError: boom");
  assert.equal(failureHeadline("The assistant needs your own API key."), "The assistant needs your own API key.");
  assert.equal(failureHeadline("Running query...\nError: uniformity is not available in the browser\n0 rows\nQuery completed in 0.1 s"), "Error: uniformity is not available in the browser");
  assert.equal(failureHeadline("Running query...\nQuery interrupted"), "Query interrupted");
  assert.equal(failureHeadline(""), "");
});

test("a parse error's location is an offset in the query", () => {
  const log = "Datalog parse error — unexpected end of input\n  Location: line 2, column 3\n";
  assert.equal(errorOffset(log, "ans(x) :-\n  p(x"), 12);
  assert.equal(errorOffset(log, "ans(x) :-\n  "), 12);
  assert.equal(errorOffset(log, "one line"), null);
  assert.equal(errorOffset("Datalog parse error — x\n  Location: line 1, column 19", "ans(x) :- person(x"), 18); // the text that ran, trimmed
  assert.equal(errorOffset("Datalog parse error — x\n  Location: line 1, column 17", "a(x) :- person(x, n)\n.head 1\nans(x) :- a(x) &"), null); // a dot-command: lines count from a chunk
  assert.equal(errorOffset("Datalog parse error — x\n  Location: line 1, column 34", 'ans(x) :- person(x, "🧠", n) & n > '), 34); // code points, not UTF-16 units
  assert.equal(errorOffset("Location: line 0, column 3", "ans(x)"), null);
  assert.equal(errorOffset("Location: line 1, column 0", "ans(x)"), null);
  assert.equal(errorOffset("Undefined symbol — symbol not found", "ans(x) :- p(x)"), null);
});

test("a start failure is told in plain words, with the message kept", () => {
  const missing = explainStartError("Unexpected token '<', \"<!DOCTYPE \"... is not valid JSON");
  assert.match(missing.summary, /not found on the server/);
  assert.match(missing.detail, /DOCTYPE/);
  assert.match(explainStartError("Failed to fetch").summary, /could not download/);
  assert.match(explainStartError("out of memory").summary, /memory/);
  const taken = explainStartError("RuntimeError: All 2 places for guests are taken. Come back later.");
  assert.equal(taken.summary, "All 2 places for guests are taken. Come back later.");
  assert.match(explainStartError("RuntimeError: A guest has at most 2 sessions, one for each tab: close one.").summary, /^A guest has at most 2 sessions/);
  assert.match(explainStartError(undefined).summary, /could not start/);
});
