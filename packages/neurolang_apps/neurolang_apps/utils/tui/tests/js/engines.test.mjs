import assert from "node:assert/strict";
import test from "node:test";
import { bundleEngines, defaultEngine, engineChoice, withEngine } from "../../../../../../../doc/_static/repl/engines.js";

const bundle = {
  backend: "local", default: "neurosynth",
  engines: {
    neurosynth: { label: "Neurosynth" },
    neurostore: { label: "NeuroStore" },
  },
};
const params = (query) => new URLSearchParams(query);

test("a bundle without engines has the engine neurosynth", () => {
  assert.deepEqual(bundleEngines({}), { neurosynth: { label: "Neurosynth" } });
  assert.equal(defaultEngine({}), "neurosynth");
});

test("the engine asked for is started, else the default", () => {
  assert.deepEqual(engineChoice(params("engine=neurostore"), bundle), { name: "neurostore", full: false });
  assert.deepEqual(engineChoice(params(""), bundle), { name: "neurosynth", full: false });
  assert.deepEqual(engineChoice(params("engine=nowhere"), bundle), { name: "neurosynth", full: false });
});

test("engine=full is the default engine with its analyses", () => {
  assert.deepEqual(engineChoice(params("engine=full"), bundle), { name: "neurosynth", full: true });
});

test("an engine that the bundle left out is not offered", () => {
  const partial = { ...bundle, engines: { neurosynth: bundle.engines.neurosynth } };
  assert.deepEqual(engineChoice(params("engine=neurostore"), partial), { name: "neurosynth", full: false });
});

test("the address keeps the other options and names a non-default engine", () => {
  const next = withEngine(params("other=main"), "neurostore", bundle);
  assert.equal(next.get("engine"), "neurostore");
  assert.equal(next.get("other"), "main");
  const back = withEngine(next, "neurosynth", bundle);
  assert.equal(back.has("engine"), false);
  assert.equal(back.get("other"), "main");
});
