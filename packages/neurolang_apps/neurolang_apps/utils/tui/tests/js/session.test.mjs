import assert from "node:assert/strict";
import test from "node:test";
import { Session, definesRules, parseSession, replayTexts } from "../../../../../../../doc/_static/repl/session.js";

test("a rule is told from a query by its head", () => {
  assert.equal(definesRules("similar(s) :- study(s), v > 1"), true);
  assert.equal(definesRules("ans(s) :- study(s)"), false);
  assert.equal(definesRules("a(x) ← b(x)\nans(x) :- a(x)"), true);
  assert.equal(definesRules("q(x, PROB) :- r(x)"), true);
  assert.equal(definesRules("% a(x) is a comment\nans(x) :- r(x)"), false);
});

test("the session keeps what was run, not the commands, and is bounded", () => {
  const session = new Session();
  session.add("  a(x) :- b(x)  ");
  session.add(".help");
  session.add("   ");
  session.add(".load scores.csv s"); // an uploaded file, loaded again
  assert.deepEqual(session.entries, [{ text: "a(x) :- b(x)" }, { text: ".load scores.csv s" }]);
  assert.deepEqual(replayTexts(session.entries), ["a(x) :- b(x)", ".load scores.csv s"]);
  session.add(".image 'my z.nii.gz' --name image"); // an uploaded image, shown and decoded again
  assert.deepEqual(replayTexts(session.entries).at(-1), ".image 'my z.nii.gz' --name image");
  session.add(".ontology staff.ttl --individuals"); // an uploaded ontology, loaded again
  assert.deepEqual(replayTexts(session.entries).at(-1), ".ontology staff.ttl --individuals");
  session.add('.document(scores, "The scores of my lab.")'); // its description, for the assistant
  assert.deepEqual(replayTexts(session.entries).at(-1), '.document(scores, "The scores of my lab.")');
  for (let i = 0; i < 600; i += 1) session.add(`r${i}(x) :- b(x)`);
  assert.equal(session.entries.length, 500);
  assert.equal(session.entries.at(-1).text, "r599(x) :- b(x)");
});

test("only the rules are run again", () => {
  const entries = [{ text: "a(x) :- b(x)" }, { text: "ans(x) :- a(x)" }, { text: "c(x) :- a(x)" }];
  assert.deepEqual(replayTexts(entries, { clear: true }), [".clear", "a(x) :- b(x)", "c(x) :- a(x)"]);
  assert.deepEqual(replayTexts([]), []);
  assert.deepEqual(replayTexts([{ text: "ans(x) :- a(x)" }]), []);
});

test("a saved session is read back, and a wrong file says why", () => {
  const session = new Session();
  session.add("a(x) :- b(x)");
  const saved = session.serialise("ans(x) :- a(x)");
  assert.deepEqual(parseSession(saved), { entries: [{ text: "a(x) :- b(x)" }], box: "ans(x) :- a(x)" });
  assert.throws(() => parseSession("nope"), /not JSON/);
  assert.throws(() => parseSession("{}"), /not a saved NeuroLang session/);
  assert.throws(() => parseSession(JSON.stringify({ format: "neurolang-repl-session", version: 1, entries: [{ text: 1 }] })), /not valid/);
});
