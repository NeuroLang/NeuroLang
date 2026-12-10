import assert from "node:assert/strict";
import test from "node:test";
import { ruleAt, ruleOf, rules } from "../../../../../../../doc/_static/repl/rules.js";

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
