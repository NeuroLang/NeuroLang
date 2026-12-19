import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { codeOf, ruleAt, ruleOf, rules, withoutCommands } from "../../../../../../../doc/_static/repl/rules.js";

const source = readFileSync(new URL("../../../../../../../doc/_static/repl/rules.js", import.meta.url), "utf8");
const CONTINUATIONS = JSON.parse(/const CONTINUATIONS = (\[.*?\]);/.exec(source)[1]);

const code = [
  "mentions(s, t) :- tfidf(s, t, v), v > 0.05",
  "ans(r, t) :-",
  "    activated(r, s),",
  "    mentions(s, t)",
  "",
  "p(x, PROB) :- q(x, (y,",
  "  z))",
  ".load foo(a)",
].join("\n");

test("a rule goes on over its lines, and the commands are no rule", () => {
  assert.deepEqual(rules(code).map(({ name, start, end }) => [name, code.slice(start, end).split("\n").length]), [
    ["mentions", 1], ["ans", 3], ["p", 2],
  ]);
});

test("the rule a caret is in is found by its head", () => {
  assert.equal(ruleAt(code, 3), "mentions");
  assert.equal(ruleAt(code, code.indexOf("activated")), "ans");
  assert.equal(ruleAt(code, code.indexOf("z))")), "p");
  assert.equal(ruleAt(code, code.indexOf(".load")), null);
});

test("the rule of a predicate is found, or none", () => {
  const rule = ruleOf(code, "ans");
  assert.equal(code.slice(rule.start, rule.end), "ans(r, t) :-\n    activated(r, s),\n    mentions(s, t)");
  assert.equal(ruleOf(code, "tfidf"), null);
});

test("a rule has the comment lines above it", () => {
  const text = "% the studies, that mention pain,\n% with a weight\nmentions(s) :- tfidf(s, t, v)\n\nans(s) :- mentions(s)";
  assert.deepEqual(rules(text).map(({ name, comment }) => [name, comment]), [
    ["mentions", "the studies, that mention pain, with a weight"], ["ans", ""],
  ]);
});

test("brackets in strings and comment lines, and the line endings of the grammar, are read as the rules are", () => {
  const names = (text) => rules(text).map(({ name }) => name);
  assert.deepEqual(names('ans(s) :- mentions(s, "pain (acute")\nq(x) :- p(x)'), ["ans", "q"]);
  assert.deepEqual(names("ans(x) :- p(x)\n% note (\nq(x) :- p(x)"), ["ans", "q"]);
  assert.deepEqual(names("ans(x) \u2190\np(x)"), ["ans"]);
  for (const ending of CONTINUATIONS) {
    assert.deepEqual(names(`p(x) ${ending}\nb(x)`), ["p"], ending);
  }
  assert.deepEqual(names("p(x) :- a(x) //\nb(x)"), ["p", "b"]);
});

test("a comment after a continuation, an indented new statement and a blank line in brackets follow statements.py", () => {
  const names = (text) => rules(text).map(({ name }) => name);
  assert.deepEqual(names("p(x) :- a(x), % why\nb(x)\nq(x) :- p(x)"), ["p", "q"]);
  assert.deepEqual(names("p(x) :- a(x)\n  q(x) :- p(x)"), ["p", "q"]);
  assert.deepEqual(names("p(x) :- a(x,\n\nq(x) :- p(x)"), ["p", "q"]);
});

test("the nth rule of a predicate with several rules is found", () => {
  const text = "p(x) :- a(x)\np(x) :- b(x)";
  assert.equal(text.slice(ruleOf(text, "p", 1).start), "p(x) :- b(x)");
  assert.equal(ruleOf(text, "p", 2), null);
});

test("the code of a text leaves out its comment lines and its spaces", () => {
  const described = codeOf("ans(x) :-\n    p(x)");
  assert.equal(codeOf("% what it does\nans(x) :- p(x)\n"), described);
  assert.notEqual(codeOf("ans(x) :- q(x)"), described);
});

test("Describe is given the code of the box, not its dot-commands", () => {
  assert.equal(withoutCommands("ans(x) :- p(x)\n.plan\n .ontology a.ttl\nq(x) :- p(x)"), "ans(x) :- p(x)\nq(x) :- p(x)");
  assert.equal(withoutCommands(".plan"), "");
});
