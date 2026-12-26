import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

// The design of the REPL's page that a later edit could undo without anyone
// seeing it: the contrast of its colours, and what a screen reader finds.
const dir = new URL("../../../../../../../doc/_static/repl/", import.meta.url);
const tokens = readFileSync(new URL("tokens.css", dir), "utf8");
const page = readFileSync(new URL("index.html", dir), "utf8");

// The custom properties of a theme: the dark one is :root, the light one :root[data-theme=light].
const theme = (selector) => {
  const block = tokens.match(new RegExp(`${selector.replace(/[[\]]/g, "\\$&")} \\{([^}]*)\\}`))[1];
  return Object.fromEntries([...block.matchAll(/--([\w-]+):\s*(#[0-9a-f]{6})/gi)].map(([, name, hex]) => [name, hex]));
};
const themes = { dark: theme(":root"), light: theme(":root[data-theme=light]") };

const luminance = (hex) => {
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255)
    .map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};
const contrast = (a, b) => {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
};

for (const [name, colours] of Object.entries(themes)) {
  test(`${name}: the text is read at 4.5:1 on the grounds it sits on`, () => {
    for (const ink of ["text", "muted", "faint", "accent"]) {
      for (const ground of ["panel", "sunken"]) {
        assert.ok(contrast(colours[ink], colours[ground]) >= 4.5, `--${ink} on --${ground}`);
      }
    }
  });

  test(`${name}: the faint text, row numbers and times, is read at 4.5:1 on the hovered and striped grounds too`, () => {
    for (const ground of ["ground", "hover", "row-hover", "zebra"]) {
      assert.ok(contrast(colours.faint, colours[ground]) >= 4.5, `--faint on --${ground}`);
    }
  });

  test(`${name}: the border of a field is seen at 3:1, on the card and on its own fill`, () => {
    for (const ground of ["panel", "sunken"]) {
      assert.ok(contrast(colours.control, colours[ground]) >= 3, `--control on --${ground}`);
    }
  });
}

test("the fields draw their border with --control, and the focus keeps an outline for forced colours", () => {
  assert.match(page, /input, select, textarea \{[^}]*border: 1px solid var\(--control\)/);
  assert.match(page, /\.editor pre, \.editor textarea \{[^}]*border: 1px solid var\(--control\)/);
  assert.match(page, /input:focus, select:focus, textarea:focus \{ outline: 2px solid transparent;/);
});

test("the page has one h1, and the examples a heading", () => {
  assert.equal([...page.matchAll(/<h1[ >]/g)].length, 1);
  assert.match(page, /<summary><h2>Examples and relations<\/h2><\/summary>/);
});

test("the controls are 44px high on a touch screen", () => {
  const coarse = page.match(/@media \(pointer: coarse\) \{([\s\S]*?)\n  \}/)[1];
  for (const control of ["button:not(", "select", ".nav-menu > summary", ".rt-bar .rt-menu > summary", ".agent-obs > summary", "input:not([type=checkbox])", ".topbar nav a", "#key", "#run", "#theme button"]) {
    assert.ok(coarse.includes(control), control);
  }
  assert.match(coarse, /min-height: 44px/);
});

test("the shortcuts that change with the system are marked for the script", () => {
  assert.equal([...page.matchAll(/<kbd class="mod">Ctrl<\/kbd>/g)].length, 1); // Run's: Enter alone asks
});

test("the third theme is the computer's", () => {
  assert.match(page, /data-theme="system" title="Computer" aria-label="Computer"/);
});

test("the menus, open in a narrow screen, do not leave it: Docs opens rightwards, the others in the flow", () => {
  const narrow = page.match(/@media \(max-width: 40rem\) \{([\s\S]*?)\n  \}/)[1];
  assert.match(narrow, /\.nav-menu-items \{ right: auto; left: 0; \}/);
  assert.match(narrow, /\.menu-items, \.rt-menu-items \{ position: static; \}/);
});

test("the log of the assistant is one column the width of its box, so that its lines wrap in it", () => {
  assert.match(page, /\.agent-log \{[^}]*grid-template-columns: minmax\(0, 1fr\)/);
});

// The pages of tools/serve_repl: the login page has the tokens of the REPL's own (the
// others are in server_pages_style.test.mjs).
const serve = new URL("../../../../../../../tools/serve_repl/", import.meta.url);
const login = readFileSync(new URL("login.html", serve), "utf8");
const loginTheme = (selector) => {
  const block = login.match(new RegExp(`${selector.replace(/[[\]]/g, "\\$&")} \\{([^}]*)\\}`))[1];
  return Object.fromEntries([...block.matchAll(/--([\w-]+):\s*(#[0-9a-f]{6})/gi)].map(([, name, hex]) => [name, hex]));
};

for (const [name, selector] of [["dark", ":root"], ["light", ":root[data-theme=light]"]]) {
  test(`the login page's ${name} colours are those of the REPL's tokens`, () => {
    const own = loginTheme(selector);
    for (const [token, value] of Object.entries(own)) {
      if (token in themes[name]) assert.equal(value, themes[name][token], `--${token}`);
    }
    for (const token of ["control", "faint"]) assert.ok(token in own, `--${token}`);
  });
}

test("the fields of the login page draw their border with --control", () => {
  assert.match(login, /input, textarea \{[^}]*border: 1px solid var\(--control\)/);
});

test("the login page's next() keeps the # part of the address it was opened at", () => {
  assert.match(login, /function next\(\) \{[^}]*target\.hash \|\| location\.hash/);
});

// The behaviour of the page's script, read as text (its modules need a browser).
const script = readFileSync(new URL("repl.js", dir), "utf8");
const tableView = readFileSync(new URL("table_view.js", dir), "utf8");

test("a menu closes with Escape, the focus back on its button, and with a click elsewhere", () => {
  assert.match(script, /details\.nav-menu\[open\], details\.menu\[open\], details\.rt-menu\[open\]/);
  assert.match(script, /event\.key !== "Escape"[\s\S]*?querySelector\("summary"\)\.focus\(\)[\s\S]*?menu\.open = false/);
  assert.match(script, /!menu\.contains\(event\.target\)\) menu\.open = false/);
});

test("the result card says Running while a query runs, and the empty text otherwise", () => {
  assert.match(page, /<div class="empty-busy"><h3>Running…<\/h3>/);
  assert.match(page, /<div class="empty-busy">.*as a table\. If it has regions or studies, the Brain tab then shows it on the brain\./);
  assert.match(page, /body\[data-busy\] \.empty-ready > :not\(\.empty-busy\) \{ display: none; \}/);
  assert.match(page, /\.empty-busy \{ display: none; \}/);
});

test("a failure is one line with an icon above its log, which wraps, and is not announced twice", () => {
  assert.match(page, /<p id="failed" hidden><svg class="icon"[^>]*aria-hidden="true"/);
  assert.doesNotMatch(page, /<p id="failed"[^>]*role=/);
  assert.match(page, /#out\.failed pre \{ white-space: pre-wrap;/);
  assert.match(script, /`Failed: \$\{failureHeadline\(log\.textContent\)\}`/);
});

test("the steps of the assistant open when it starts to work, and fold under its answer", () => {
  assert.equal([...script.matchAll(/live\.open = true;/g)].length, 2); // that and the no-answer button's
  assert.match(script, /data\.event === "ask"\) \{\n      live\.open = true;/);
  assert.match(script, /data\.event === "done"\) \{\n      live\.open = false;/);
});

test("an answer is told in the conversation, whole in its last reply, and not again above the query box", () => {
  assert.match(script, /const \{ text, reads, warning \} = wordsOf\(turn\.answer\);/);
  assert.match(script, /open: turn\.open \?\? last/); // the queries of the replies before are folded
  assert.match(script, /showSummary\(data, "", true\);/);
  assert.match(script, /if \(!turns\.length\) summary\.classList\.remove\("told"\);/); // the conversation left, the box has the words
  assert.match(page, /#summary\.told > :is\(strong, #summary-text, #summary-reads, #summary-warning\)[^{]*\{ display: none; \}/);
  assert.doesNotMatch(page, /line-clamp/);
});

test("a disabled menu item says why in text, and the legend's tracks stay on a phone", () => {
  assert.match(tableView, /element\("p", \{ className: "note", textContent: payload\.nifti_reason/);
  assert.match(page, /\.rt-table \.rt-track \{ display: none; \}/);
});

test("a long file name in the uploaded files is cut, not squeezed or scrolled", () => {
  // The name columns share the room that is left, and show an ellipsis; the full name is the cell's tooltip.
  assert.match(page, /#uploaded td:first-child, #uploaded td:nth-child\(4\) \{ width: 50%; max-width: 0; overflow: hidden; text-overflow: ellipsis; \}/);
  assert.doesNotMatch(page, /#uploaded td:first-child \{[^}]*overflow-wrap: anywhere/);
  assert.match(readFileSync(new URL("repl.js", dir), "utf8"), /textContent: text, title: text/);
});

test("an uploaded image has a Decode button that offers its decoding query again", () => {
  const script = readFileSync(new URL("repl.js", dir), "utf8");
  // The upload's answer is kept, also when the session's files are uploaded again, and dropped with the file.
  assert.match(script, /if \(answer\.query\) decodings\.set\(name, answer\); else decodings\.delete\(name\);/);
  assert.match(script, /iconButton\("decode", "Decode", `Decode \$\{name\}`/);
  assert.match(script, /uploads\.delete\(name\); decodings\.delete\(name\);/);
  assert.match(script, /uploads\.clear\(\); decodings\.clear\(\);/);
  // Like the others, the row's buttons are icons with the name as label.
  assert.match(page, /#uploaded td\.upload-actions button \{[^}]*font-size: 0;/);
});

test("the recent endpoints menu takes the width of its column, not that of its longest address", () => {
  assert.match(page, /#endpoint-recent select \{ min-width: 0; width: 100%; \}/);
});

test("the arrow keys reach a greyed tab, which openTab does not select", () => {
  const handler = script.slice(script.indexOf('$("tabs").addEventListener("keydown"'), script.indexOf('$("retry")'));
  assert.match(handler, /filter\(\(tab\) => !\$\(`tab-\${tab}`\)\.hidden\)/);
  assert.doesNotMatch(handler, /aria-disabled/);
  assert.match(handler, /document\.activeElement\.id/);
  assert.match(script, /function openTab\(tab\) \{\n  if \(\$\(`tab-\${tab}`\)\.getAttribute\("aria-disabled"\) === "true"\) return;/);
});
