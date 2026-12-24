import assert from "node:assert/strict";
import test from "node:test";
import { asksPlan, frameHeight, locateRequest, rulesNoted, selectMessage, themeMessage, themed } from "../../../../../../../doc/_static/repl/frames.js";

test("a page takes the theme of the REPL on its html tag", () => {
  const page = '<!DOCTYPE html>\n<html lang="en"><head><title>x</title></head><body><html>kept</body></html>';
  assert.equal(
    themed(page, "light"),
    '<!DOCTYPE html>\n<html lang="en" data-theme="light"><head><title>x</title></head><body><html>kept</body></html>',
  );
  assert.ok(themed("<html><body></body></html>", "dark").startsWith('<html data-theme="dark">'));
});

test("a page that has a theme is given the new one, and an unknown theme is dark", () => {
  const page = '<html lang="en" data-theme="light"><body></body></html>';
  assert.equal(themed(page, "dark"), '<html lang="en" data-theme="dark"><body></body></html>');
  assert.ok(themed(page, '"><script>').startsWith('<html lang="en" data-theme="dark">'));
});

test("the message of a theme", () => {
  assert.deepEqual(themeMessage("light"), { type: "neurolang-theme", theme: "light" });
  assert.deepEqual(themeMessage("sepia"), { type: "neurolang-theme", theme: "dark" });
});

test("the height a page reports is for the frame it comes from", () => {
  const first = { contentWindow: { id: 1 } };
  const second = { contentWindow: { id: 2 } };
  const message = (source, data) => ({ source, data });
  assert.deepEqual(
    frameHeight(message(second.contentWindow, { type: "neurolang-height", height: 612.2 }), [first, second]),
    { frame: second, height: 613 },
  );
});

test("a height that is not from a frame of the page, or is not one, is ignored", () => {
  const frame = { contentWindow: { id: 1 } };
  const from = frame.contentWindow;
  const height = (value) => ({ source: from, data: { type: "neurolang-height", height: value } });
  assert.equal(frameHeight({ source: { id: 9 }, data: { type: "neurolang-height", height: 300 } }, [frame]), null);
  assert.equal(frameHeight({ source: from, data: { type: "other", height: 300 } }, [frame]), null);
  assert.equal(frameHeight({ source: from, data: "neurolang-height" }, [frame]), null);
  assert.equal(frameHeight({ source: from }, [frame]), null);
  for (const value of ["tall", NaN, Infinity, -1, 0, 1e9, null]) assert.equal(frameHeight(height(value), [frame]), null);
});

test("the button of the graph asks for the plan of the query, from a frame of the page only", () => {
  const frame = { contentWindow: { id: 1 } };
  const asks = (source, type = "neurolang-plan") => asksPlan({ source, data: { type } }, [frame]);
  assert.equal(asks(frame.contentWindow), true);
  assert.equal(asks({ id: 9 }), false);
  assert.equal(asks(frame.contentWindow, "neurolang-height"), false);
  assert.equal(asksPlan({ source: frame.contentWindow }, [frame]), false);
});

test("the node the graph selects is looked for in the box, from a frame of the page only", () => {
  const frame = { contentWindow: { id: 1 } };
  const asks = (source, data) => locateRequest({ source, data }, [frame]);
  assert.equal(asks(frame.contentWindow, { type: "neurolang-locate", predicate: "ans" }), "ans");
  assert.equal(asks({ id: 9 }, { type: "neurolang-locate", predicate: "ans" }), null);
  assert.equal(asks(frame.contentWindow, { type: "neurolang-locate", predicate: 3 }), null);
  assert.equal(asks(frame.contentWindow, { type: "neurolang-height", predicate: "ans" }), null);
  assert.deepEqual(selectMessage("ans"), { type: "neurolang-select", id: "ans" });
});

test("the notes of the rules the graph sends are taken from a frame of the page only", () => {
  const frame = { contentWindow: { id: 1 } };
  const sent = (source, data) => rulesNoted({ source, data }, [frame]);
  const notes = { ans: "joined on x" };
  assert.deepEqual(sent(frame.contentWindow, { type: "neurolang-notes", notes }), notes);
  assert.equal(sent({ id: 9 }, { type: "neurolang-notes", notes }), null);
  assert.equal(sent(frame.contentWindow, { type: "neurolang-notes", notes: "x" }), null);
  assert.equal(sent(frame.contentWindow, { type: "other", notes }), null);
});

test("a message selects the node of one predicate, or those of several", () => {
  assert.deepEqual(selectMessage(["a", "b"]), { type: "neurolang-select", ids: ["a", "b"] });
});

test("a plan asks the page to be scrolled to where it starts", async () => {
  const { shownPlace } = await import("../../../../../../../doc/_static/repl/frames.js");
  const frame = { contentWindow: {} };
  const event = (top, source = frame.contentWindow) => ({ source, data: { type: "neurolang-show", top } });
  assert.deepEqual(shownPlace(event(12.5), [frame]), { frame, top: 12.5 });
  assert.equal(shownPlace(event(NaN), [frame]), null);
  assert.equal(shownPlace(event(1, {}), [frame]), null);
});
