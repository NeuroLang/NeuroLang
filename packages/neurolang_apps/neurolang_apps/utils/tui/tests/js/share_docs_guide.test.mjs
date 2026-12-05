import assert from "node:assert/strict";
import test from "node:test";
import { TOPICS, boxPredicate, predicateNameAt, topicAt } from "../../../../../../../doc/_static/repl/docs.js";
import { setWords } from "../../../../../../../doc/_static/repl/highlight.js";
import { Trail, matches, predicateText, usedByIndex } from "../../../../../../../doc/_static/repl/guide.js";
import { decodeShare, encodeShare } from "../../../../../../../doc/_static/repl/share.js";

test("a shared query comes back as it was, accents, newlines and all", () => {
  const code = "% étude\nans(s) :- mentions(s, 'douleur')\n";
  assert.deepEqual(decodeShare(`#${encodeShare(code, "squall")}`), { code, mode: "squall" });
  assert.deepEqual(decodeShare(encodeShare(code)), { code, mode: "datalog" });
});

test("a long query is shared whole", () => {
  const code = "p(x) :- q(x, 'é')\n".repeat(5000);
  assert.equal(decodeShare(encodeShare(code)).code, code);
});

test("what is not a shared query is not one", () => {
  assert.equal(decodeShare(""), null);
  assert.equal(decodeShare("#other=1"), null);
  assert.equal(decodeShare("#q=!!not-base64!!"), null);
  assert.equal(decodeShare("#q=_w"), null); // bytes that are not UTF-8
});

test("the fragment keeps the query out of the address's path and query", () => {
  assert.doesNotMatch(encodeShare("ans(s) :- p(s)"), /[#?/]/);
});

test("the keyword under the cursor tells where it is documented", () => {
  const text = "ans(s) :- PROB[a(s)] = p";
  assert.equal(topicAt(text, text.indexOf("PROB") + 2).word, "PROB");
  assert.equal(topicAt(text, text.indexOf("PROB") + 4).word, "PROB"); // at its end
  assert.match(topicAt(text, 1).url, /the-query-predicate-ans$/);
  assert.match(topicAt(text, text.indexOf(":-")).url, /tutorial_datalog\.html#rules/);
  assert.equal(topicAt(text, text.indexOf("a(s)")), null);
  assert.equal(topicAt("", 0), null);
});

test("it finds the cursor on a later line, and in SQUALL", () => {
  const text = "q(x) :- r(x)\nans(x) :- ~q(x)";
  assert.equal(topicAt(text, text.indexOf("~") + 1).word, "~");
  setWords({ squall_keywords: ["obtain", "every"] });
  const squall = "obtain every Study";
  assert.match(topicAt(squall, 3, true).url, /tutorial_squall\.html$/);
  assert.equal(topicAt(squall, squall.indexOf("Study") + 2, true), null);
});

test("predicates match by the words of their name, signature, kind or description", () => {
  const p = { name: "mentions", signature: "mentions(study, term)", kind: "derived", description: "Studies mentioning a term" };
  assert.ok(matches(p, ""));
  assert.ok(matches(p, "MENTION term"));
  assert.ok(matches(p, "derived studies"));
  assert.ok(!matches(p, "voxel"));
  assert.equal(predicateText(p, false), "mentions(");
  assert.equal(predicateText(p, true), "mentions");
  assert.ok(Object.keys(TOPICS).includes("PROB"));
});

test("the links of the rules go back and forward as a history does", () => {
  const trail = new Trail();
  trail.follow("b", "a"); // from a to b
  trail.follow("c", "b");
  assert.deepEqual(trail.around("c"), { back: "b", forward: null });
  assert.equal(trail.around("a"), null); // only where the trail is
  assert.equal(trail.step(-1), "b");
  assert.deepEqual(trail.around("b"), { back: "a", forward: "c" });
  assert.equal(trail.step(-1), "a");
  assert.equal(trail.step(-1), null); // the start
  assert.equal(trail.step(1), "b");
  trail.follow("d", "b"); // another way from b: c is forgotten
  assert.deepEqual(trail.around("d"), { back: "b", forward: null });
  assert.equal(trail.step(1), null);
  trail.follow("z", "x"); // from a documentation the trail was not at: it starts again
  assert.deepEqual(trail.around("z"), { back: "x", forward: null });
});

test("the predicate under the caret is the word applied there", () => {
  const text = "ans(l) :- labels(l, n), (n > 1)\nlimb(x) :- labels(x, y)";
  assert.equal(predicateNameAt(text, text.indexOf("labels") + 2), "labels");
  assert.equal(predicateNameAt(text, text.indexOf("labels") + 6), "labels"); // at its end
  assert.equal(predicateNameAt(text, text.lastIndexOf("labels") + 1), "labels"); // on the next line
  assert.equal(predicateNameAt(text, 1), null); // a keyword
  assert.equal(predicateNameAt(text, text.indexOf("n >") + 1), null);
  assert.equal(predicateNameAt(text, 3, true), null); // SQUALL has none
});

test("the rules of the box define a predicate that is not run yet", () => {
  const text = "% rules\nlimb(l) :-\n    schaefer(l, r),\n    (l > 3)\n\nlimb(l) :- tian(l, r)\nans(l) :- limb(l)";
  const limb = boxPredicate(text, "limb");
  assert.equal(limb.kind, "in the box");
  assert.equal(limb.signature, "limb(l)");
  assert.equal(limb.rules.length, 2);
  assert.match(limb.rules[0], /^limb\(l\) :-\n {4}schaefer/);
  assert.equal(boxPredicate(text, "schaefer"), null); // used, not defined
  assert.equal(boxPredicate(text, "li.b"), null); // a name is not a pattern
});

test("who uses a predicate is read from the rules of the others", () => {
  const index = usedByIndex([
    { name: "a", rules: ["a(x) :- b(x), ~c(x)", "a(x) :- b(x)"] },
    { name: "b", rules: ["b(x) :- c(x), a(x)"] },
    { name: "c", rules: [] },
  ]);
  assert.deepEqual(index.get("b"), ["a"]);
  assert.deepEqual(index.get("c"), ["a", "b"]);
  assert.deepEqual(index.get("a"), ["b"]);
  assert.equal(index.get("zzz"), undefined);
});
