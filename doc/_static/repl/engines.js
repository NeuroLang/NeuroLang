// The engines the page offers, from the bundle (bundle.json), and the one the
// page's address asks for: ?engine=neurostore. `?engine=full` asks for the
// default engine with its precomputed analyses.

// The engines of the bundle, by name, with their label; a bundle without any
// (not loaded) has the one engine, neurosynth.
export function bundleEngines(bundle) {
  if (bundle.engines && Object.keys(bundle.engines).length) {
    return Object.fromEntries(
      Object.entries(bundle.engines).map(([name, entry]) => [name, { ...entry, label: entry.label || name }]),
    );
  }
  return { neurosynth: { label: "Neurosynth" } };
}

export function defaultEngine(bundle) {
  const engines = bundleEngines(bundle);
  return bundle.default in engines ? bundle.default : Object.keys(engines)[0];
}

// The engine to start and whether it is with its precomputed analyses, from
// the page's address *params* (a URLSearchParams) and the *bundle*.
export function engineChoice(params, bundle) {
  const asked = params.get("engine");
  const engines = bundleEngines(bundle);
  const fallback = defaultEngine(bundle);
  if (asked === "full") return { name: fallback, full: true };
  return { name: asked in engines ? asked : fallback, full: false };
}

// *params* with the engine *name* in the address, unless it is the default.
export function withEngine(params, name, bundle) {
  const next = new URLSearchParams(params);
  if (name === defaultEngine(bundle)) next.delete("engine");
  else next.set("engine", name);
  return next;
}
