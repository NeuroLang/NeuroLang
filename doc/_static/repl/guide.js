// The lists of the page that put text in the code box: the examples of the
// engine and its predicates. The page gives the box; these only draw the lists.

import { tokens } from "./highlight.js";

function element(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

// The text a predicate puts in the box: its name, applied (in Datalog).
export const predicateText = (predicate, squall) => (squall ? predicate.name : `${predicate.name}(`);

// Whether *predicate* matches the *filter*, the words of which are all in its name,
// signature, kind or description.
export function matches(predicate, filter) {
  const text = `${predicate.name} ${predicate.signature} ${predicate.kind} ${predicate.description ?? ""}`.toLowerCase();
  return filter.toLowerCase().split(/\s+/).filter(Boolean).every((word) => text.includes(word));
}

// Fill *list* with a button per example, of the *title*; a click gives its text to *pick*.
// The question the box of the assistant suggests: one of *questions* at
// random (random() in [0, 1)), when the box is *current*ly empty and the
// assistant can answer (*ready*); "" otherwise.
export function suggestedQuestion(questions, current, ready, random = Math.random) {
  if (!ready || current.trim() || !questions.length) return "";
  return questions[Math.min(questions.length - 1, Math.floor(random() * questions.length))];
}

// The question the box of the assistant shows as its example when it cannot
// answer: one of *questions* at random, not the *current* one; "" if none.
export function exampleQuestion(questions, current = "", random = Math.random) {
  const others = questions.filter((question) => question !== current);
  return others.length ? others[Math.min(others.length - 1, Math.floor(random() * others.length))] : "";
}

// The *questions* whose text has all the words of *filter*.
export function filterQuestions(questions, filter) {
  const words = filter.toLowerCase().split(/\s+/).filter(Boolean);
  return questions.filter((question) => words.every((word) => question.toLowerCase().includes(word)));
}

// The query that answers *question* in the language *mode*, from
// *queries* ({question: {language: query}}); "" if it has none.
export const queryOf = (queries, question, mode) => queries[question]?.[mode] ?? "";

// The question that *query* answers in the language *mode*, if any of the
// *queries* is it (whatever its spaces); "" otherwise.
export function questionOf(queries, query, mode) {
  const squeeze = (text) => text.replace(/\s+/g, " ").trim();
  const wanted = squeeze(query);
  return Object.keys(queries).find((question) => queries[question][mode] && squeeze(queries[question][mode]) === wanted) ?? "";
}

// The *questions* in runs of the same topic, in order: [{topic, questions}],
// the topic of each question being *topics*[question] ("" if unknown).
export function groupQuestions(questions, topics) {
  const groups = [];
  for (const question of questions) {
    const topic = topics[question] ?? "";
    if (groups.length && groups[groups.length - 1].topic === topic) groups[groups.length - 1].questions.push(question);
    else groups.push({ topic, questions: [question] });
  }
  return groups;
}

// Fill *list* with a heading per topic of the *questions* and a button per
// question; a click gives its text to *pick*.
export function renderGroupedQuestions(list, questions, topics, pick, title) {
  const groups = groupQuestions(questions, topics);
  const rows = [];
  for (const { topic, questions: grouped } of groups) {
    if (topic && groups.length > 1) rows.push(element("li", { className: "guide-group" }, `${topic} · ${grouped.length}`));
    for (const text of grouped) {
      const button = element("button", { type: "button", className: "guide-item", textContent: text, title });
      button.addEventListener("click", () => pick(text));
      rows.push(element("li", {}, button));
    }
  }
  list.replaceChildren(...rows);
}

// The query a first visit starts with: the first of the *examples* of the
// language *mode*, when the *box* is empty and the browser has no history of
// queries run here (*visited*); "" otherwise.
export function startingQuery(examples, mode, { box, visited }) {
  if (box.trim() || visited) return "";
  return examples[mode]?.[0] ?? "";
}

// *shown*(query) is the text of its button, e.g. laid out (layout.js).
export function renderExamples(list, queries, pick, title = "Put this query in the box", shown = (query) => query) {
  list.replaceChildren(...(queries ?? []).map((query) => {
    const button = element("button", { type: "button", className: "guide-item", textContent: shown(query), title });
    button.addEventListener("click", () => pick(query));
    return element("li", {}, button);
  }));
}

const IDENTIFIER = /^[A-Za-z_][A-Za-z0-9_]*$/;
const KIND_TEXT = {
  "in the box": "defined in the code box, not run yet",
  stored: "a table of the engine's data",
  derived: "defined by rules of the engine",
  session: "defined in this session",
};

// The columns of a predicate, one by one, as its declaration gives them: the
// *name* of each, the *sort* of what it holds and its *type*.
export function columnDocs(predicate) {
  return (predicate.arguments ?? []).flatMap((argument) =>
    argument.columns.map((name) => ({ name, sort: argument.sort, type: argument.type })));
}

// A query for every row of *predicate*, in Datalog, or null if its columns, or its name, are not plain.
export function showAllQuery(predicate) {
  const columns = columnDocs(predicate).map((column) => column.name);
  if (!columns.length || !IDENTIFIER.test(predicate.name) || !columns.every((name) => IDENTIFIER.test(name))) return null;
  const variables = columns.join(", ");
  return `ans(${variables}) :- ${predicate.name}(${variables})`;
}

// Whether the *command* matches the *filter*, the words of which are all in its usage or its description.
export function matchesCommand(command, filter) {
  const text = `${command.usage} ${command.description}`.toLowerCase();
  return filter.toLowerCase().split(/\s+/).filter(Boolean).every((word) => text.includes(word));
}

// The documentation panels that are open, by key, for the lists to show them open again when they are drawn again.
const opened = new Set();

// A button that shows or hides the *panel* after it, and says so to a screen reader; the panel of
// *key* stays open when the list is drawn again.
function disclosure(label, panel, key) {
  panel.hidden = !opened.has(key);
  const button = element("button", { type: "button", className: "guide-info", textContent: "ⓘ", title: label });
  button.setAttribute("aria-label", label);
  button.setAttribute("aria-expanded", String(!panel.hidden));
  button.addEventListener("click", () => {
    panel.hidden = !panel.hidden;
    opened[panel.hidden ? "delete" : "add"](key);
    button.setAttribute("aria-expanded", String(!panel.hidden));
  });
  return button;
}

// Open the documentation of the predicate *name* in the lists.
export function openPredicate(name) {
  opened.add(`relation:${name}`);
}

const isOpen = (name) => opened.has(`relation:${name}`);
// The documentations a link opened (not the visitor's button): the next link closes them, so that
// following links does not leave every documentation seen open.
const linkOpened = new Set();
const leave = (name) => { if (name && linkOpened.delete(name)) opened.delete(`relation:${name}`); };
const arrive = (name, wasOpen) => { if (!wasOpen) linkOpened.add(name); };

// The predicates whose rules use each predicate, by name: ``{name: [user, ...]}`` as a Map, sorted.
export function usedByIndex(predicates) {
  const index = new Map();
  for (const predicate of predicates) {
    for (const rule of predicate.rules ?? []) {
      for (const line of rule.split("\n")) {
        for (const [kind, word] of tokens(line)) {
          if (kind === "predicate" && word !== predicate.name) {
            if (!index.has(word)) index.set(word, new Set());
            index.get(word).add(predicate.name);
          }
        }
      }
    }
  }
  return new Map([...index].map(([name, users]) => [name, [...users].sort()]));
}

const MAX_USERS = 12; // the predicates listed as using one, the rest counted

// The way through the documentations by the links of their rules, as a browser's history: *follow* a
// link from a predicate adds the one it leads to after it (the ones forward are forgotten), *step*
// goes back (-1) or forward (1), *around* says which are on each side of a predicate, if it is
// where the trail is.
export class Trail {
  constructor() {
    this.names = [];
    this.at = -1;
  }

  start(name) {
    this.names = [name];
    this.at = 0;
  }

  follow(name, from) {
    if (this.names[this.at] !== from) this.start(from);
    this.names.splice(this.at + 1, Infinity, name);
    this.at += 1;
  }

  // The name now at the trail's place, or null at its end.
  step(direction) {
    const next = this.at + direction;
    if (next < 0 || next >= this.names.length) return null;
    this.at = next;
    return this.names[next];
  }

  around(name) {
    if (this.names[this.at] !== name) return null;
    return { back: this.names[this.at - 1] ?? null, forward: this.names[this.at + 1] ?? null };
  }
}

// The nodes of the Datalog text of a rule, coloured as the box colours it, its predicates that
// *links*.known knows being links that call *links*.open(name, from).
function ruleNodes(text, links, from) {
  const nodes = [];
  text.split("\n").forEach((line, index) => {
    if (index) nodes.push("\n");
    for (const [kind, fragment] of tokens(line)) {
      if (kind === "predicate" && fragment !== from && links?.known(fragment)) {
        nodes.push(element("a", {
          href: "#", className: "tk-predicate rule-link", textContent: fragment, title: `Documentation of ${fragment}`,
          onclick: (event) => { event.preventDefault(); links.open(fragment, from); },
        }));
      } else {
        nodes.push(kind ? element("span", { className: `tk-${kind}`, textContent: fragment }) : fragment);
      }
    }
  });
  return nodes;
}

// What is known of *predicate*: what it holds, its columns and where it comes from; with *links*
// ({known(name), open(name, from), around(name), step(direction), usedBy(name)}), the predicates its
// rules use lead to their documentation, so do those whose rules use it, and buttons go back and
// forward along the trail (see Trail). Its signature comes first, its description (read in full by a
// click, where the page clamps it) after its columns.
export function predicateSummary(predicate, links = null) {
  const columns = columnDocs(predicate);
  const around = links?.around(predicate.name);
  const users = (links?.usedBy(predicate.name) ?? []).filter((name) => links.known(name));
  const description = element("p", {
    className: "description", textContent: predicate.description || "No description yet.", title: "Click to read it all",
  });
  description.addEventListener("click", () => description.classList.toggle("open"));
  return [
    element("p", { className: "note signature" }, element("code", { textContent: predicate.signature }), ` — ${KIND_TEXT[predicate.kind] ?? predicate.kind}`),
    ...(columns.length ? [element("ul", {}, ...columns.map((column) => element("li", {},
      element("code", { textContent: column.name }), ` · ${column.sort}, ${column.type}`)))] : []),
    description,
    ...(predicate.rules?.length ? [element("pre", { className: "rules" }, ...ruleNodes(predicate.rules.join("\n\n"), links, predicate.name))] : []),
    ...(users.length ? [element("p", { className: "note used-by" }, "Used by ", ...users.slice(0, MAX_USERS).flatMap((name, index) => [
      ...(index ? [", "] : []),
      element("a", { href: "#", className: "rule-link", textContent: name, title: `Documentation of ${name}`,
        onclick: (event) => { event.preventDefault(); links.open(name, predicate.name); } })]),
      ...(users.length > MAX_USERS ? [` and ${users.length - MAX_USERS} more`] : []))] : []),
    ...(around && (around.back || around.forward) ? [element("div", { className: "row" },
      ...(around.back ? [element("button", { type: "button", className: "ghost", textContent: `← Back to ${around.back}`, onclick: () => links.step(-1) })] : []),
      ...(around.forward ? [element("button", { type: "button", className: "ghost", textContent: `Forward to ${around.forward} →`, onclick: () => links.step(1) })] : []))] : []),
  ];
}

// Its summary and ways to use it.
function predicateDoc(predicate, squall, { put, replace, links }) {
  const all = squall ? null : showAllQuery(predicate);
  const actions = [
    element("button", { type: "button", className: "ghost", textContent: "Put in the box", onclick: () => put(predicateText(predicate, squall)) }),
    ...(all ? [element("button", { type: "button", className: "ghost", textContent: "Show all its rows", onclick: () => replace(all) })] : []),
  ];
  return element("div", { className: "guide-doc" }, ...predicateSummary(predicate, links), element("div", { className: "row" }, ...actions));
}

export const guideTrail = new Trail(); // the documentations of the guide gone through by links

// Fill *list* with the predicates that match *filter*, each with its documentation under a button; a
// click on the predicate gives its text to *pick*, and the buttons of its documentation use *replace* to
// put a whole query in the box. The predicates of a rule in a documentation are links that call
// *navigate*(name), if given, with buttons back and forward along the links followed.
export function renderPredicates(list, predicates, filter, pick, squall = false, limit = 200, replace = pick, navigate = null) {
  const shown = predicates.filter((predicate) => matches(predicate, filter));
  const names = new Set(predicates.map((predicate) => predicate.name));
  const used = usedByIndex(predicates);
  const links = navigate && {
    known: (name) => names.has(name),
    open: (name, from) => {
      const was = isOpen(name);
      leave(from);
      guideTrail.follow(name, from);
      navigate(name);
      arrive(name, was);
    },
    around: (name) => guideTrail.around(name),
    step: (direction) => {
      const left = guideTrail.names[guideTrail.at];
      const name = guideTrail.step(direction);
      if (!name) return;
      const was = isOpen(name);
      leave(left);
      navigate(name);
      arrive(name, was);
    },
    usedBy: (name) => used.get(name) ?? [],
  };
  list.replaceChildren(...shown.slice(0, limit).map((predicate) => {
    const button = element("button", {
      type: "button", className: "guide-item", title: predicate.description || "Put this predicate in the box",
    }, element("code", { textContent: predicate.signature }), element("span", { className: "guide-kind", textContent: predicate.kind }));
    button.addEventListener("click", () => pick(predicateText(predicate, squall)));
    const doc = predicateDoc(predicate, squall, { put: pick, replace, links });
    const item = element("li", {}, button, disclosure(`Documentation of ${predicate.name}`, doc, `relation:${predicate.name}`), doc);
    item.dataset.predicate = predicate.name;
    return item;
  }));
  if (shown.length > limit) list.append(element("li", { className: "note", textContent: `…and ${shown.length - limit} more: filter them.` }));
  return shown.length;
}

// Fill *list* with the commands that match *filter*, each with what it does under a button; a click on
// one gives its name to *pick*, and *help*(topic) runs ``.help topic``.
export function renderCommands(list, commands, filter, pick, help) {
  const shown = commands.filter((command) => matchesCommand(command, filter));
  list.replaceChildren(...shown.map((command) => {
    const button = element("button", { type: "button", className: "guide-item", title: command.description },
      element("code", { textContent: command.usage }));
    button.addEventListener("click", () => pick(command.name));
    const doc = element("div", { className: "guide-doc" },
      element("p", { textContent: command.description }),
      ...(command.details && command.details !== command.description ? [element("p", { className: "note", textContent: command.details })] : []),
      ...(command.topic ? [element("button", { type: "button", className: "ghost", textContent: `Full help: .help ${command.topic}`, onclick: () => help(command.topic) })] : []));
    return element("li", {}, button, disclosure(`Documentation of ${command.name}`, doc, `command:${command.name}`), doc);
  }));
  return shown.length;
}
