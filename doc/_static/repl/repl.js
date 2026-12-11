// The page of the in-browser REPL: a box for the AI assistant, a box for
// the code, and the result as a table or in the brain viewer. It shows what
// worker.js answers.
import { SETTINGS } from "./settings.js";
import { History } from "./history.js";
import { AskedHistory } from "./asked.js";
import { EndpointHistory, endpointLabel } from "./endpoint_history.js";
import { LlmSettings } from "./llm_settings.js";
import { answerTabs, imageButtons, renderTable } from "./table_view.js";
import { networkViews } from "./network_view.js";
import { removedUploads, uploadRows, uploadsSummary } from "./uploads.js";
import { constructTriples, endpointFileName, limitedQuery, liveCommand, withDescription } from "./sparql.js";
import { AgentLog, noAnswer, renderAgentLog, tickWaiting } from "./agent_view.js";
import { DOCS_URL, PAGES, topicAt } from "./docs.js";
import { Editor } from "./editor.js";
import { keepHistory } from "./undo.js";
import { layoutQuery } from "./layout.js";
import { exampleQuestion, renderGroupedQuestions, queryOf, questionOf, filterQuestions, renderCommands, renderExamples, renderPredicates, predicateSummary, openPredicate, matches, Trail, startingQuery, suggestedQuestion } from "./guide.js";
import { highlightNodes, loadWords } from "./highlight.js";
import { decodeShare, encodeShare } from "./share.js";
import { TEMPLATES, availableTemplates, buildQuery } from "./builder.js";
import { followUps } from "./follow_up.js";
import { errorOffset, failureHeadline, logSummary } from "./log_view.js";
import { explainStartError } from "./start_error.js";
import { Session, parseSession, replayTexts, withoutUploads } from "./session.js";
import { PmcLookup } from "./study_links.js";
import { asksPlan, frameHeight, locateRequest, rulesNoted, selectMessage, themeMessage, themed } from "./frames.js";
import { codeOf, ruleAt, ruleOf, rules } from "./rules.js";
import { tabAfter } from "./tabs.js";
import { bundleEngines, engineChoice, withEngine } from "./engines.js";
import { tabSession } from "./tab_session.js";

const $ = (id) => document.getElementById(id);
const [statusBox, out, input, question, history_] = ["status", "out", "input", "question", "history"].map($);
const llmForm = $("llm");
const results = $("results");
const TABS = ["table", "network", "brain", "graph"]; // the tabs of the results, in order
const DEFAULT_REPO = "NeuroLang/NeuroLang";
const busyControls = [input, question, $("run"), $("ask-run"), $("view"), $("explain"), $("refine-run"), $("session-open"), $("upload"), $("endpoint"), $("endpoint-load")];
// The viewer shown is of an earlier result once a query gives a new one, or
// there is none yet: selecting its tab then views the last result (.view).
let viewerStale = false;
// The brain shows a result if a table of it has regions, voxels or a network of
// them. Otherwise its tab and button stay, greyed, and say why.
let brainShowable = false;
const NO_BRAIN = "Nothing to show in the brain: it needs a result with regions, voxels, coordinates or streamlines.";
const VIEW_TITLE = $("view").title;
// The controls stay in the tab order, greyed with aria-disabled, so that the
// reason (a hidden note they are described by, and their title) can be reached.
function showBrainControls() {
  for (const id of ["tab-brain", "view"]) {
    if (brainShowable) $(id).removeAttribute("aria-disabled");
    else $(id).setAttribute("aria-disabled", "true");
  }
  $("view").disabled = document.body.hasAttribute("data-busy");
  $("tab-brain").title = !brainShowable ? NO_BRAIN : viewerStale ? "View the last result in the brain" : "";
  $("view").title = brainShowable ? VIEW_TITLE : NO_BRAIN;
  $("no-brain").textContent = brainShowable ? "" : NO_BRAIN;
}
const editor = new Editor(input, $("mirror"));
// Undo and redo that keep what the page writes in the boxes (undo.js).
keepHistory(input);
keepHistory(question);
// A query the page puts in the box, laid out for its width: a long rule a line
// per atom of its body (layout.js). What the visitor typed is kept as it is.
const laidOut = (text) => layoutQuery(text, editor.columns());
const putQuery = (text) => { editor.value = laidOut(text); };
function formatQuery() {
  const text = laidOut(editor.value);
  if (text !== editor.value) editor.value = text;
  input.focus();
}
loadWords().then(() => editor.refresh()); // the words of the grammars, from highlight.json

const store = (kind) => {
  try {
    return window[kind];
  } catch {
    return null; // refused, e.g. in a private window
  }
};
const history = new History(store("localStorage"));
// The questions asked to the assistant, each with the query it gave.
const asked = new AskedHistory(store("localStorage"));
const endpointHistory = new EndpointHistory(store("localStorage"));
let asking = null; // the question being answered, and its language
const llmSettings = new LlmSettings(store("localStorage"), store("sessionStorage"));
let worker = null;
let providers = []; // those of the AI assistant, from the worker
// What the page downloads (bundle.json): the engines it offers, chosen with
// the select of the header or ?engine=NAME.
let bundle = {};
const engineSelect = $("engine");

// The work of the AI assistant, shown as it comes from the worker.
const agentLog = new AgentLog();
const live = $("live");
const liveLog = $("live-log");
// What the query the assistant wrote does, above the box it is in: the model's
// explanation, and the query read back in English, with the check's doubts.
// Out of steps, the query is no final answer: the explanation, which says so, is a warning.
const summary = $("summary");
function hideSummary() {
  summary.hidden = true;
  $("summary-rules").replaceChildren();
}
// The commands that keep the summary above the box: the assistant's, and the plan (the describe command puts a new one).
// Describe sends the text of the box under its command, to describe it.
const isDescribe = (text) => text === SETTINGS.summary.describe_command || text.startsWith(`${SETTINGS.summary.describe_command}\n`);
const keepsSummary = (text) => /^\.(ask|llm)/.test(text) || text === SETTINGS.graph.plan_command || isDescribe(text);
// The commands of the assistant: a failure of one leaves the last result as it was.
const ofAssistant = (text) => /^\.(ask|llm|explain|refine)\b/.test(text) || isDescribe(text);
const explainLabel = $("explain").textContent;
let described = ""; // the code the summary was written for, its comment lines and spaces left out
let sentences = []; // the sentences of the summary, { text, rules: [names] }, each a button
function showSummary({ valid, explanation, sentences: said, back_translation: reads, verified, verification, out_of_steps: out, query }, question = "") {
  if (!valid || !(explanation || reads || question)) return hideSummary();
  $("summary-question").textContent = question ? `Asked: ${question}` : "";
  sentences = out ? [] : said ?? [];
  if (sentences.length) $("summary-text").replaceChildren(...sentences.flatMap(sentenceButton));
  else $("summary-text").textContent = out ? "" : explanation ?? "";
  $("summary-reads").textContent = reads ? `Reads back as: ${reads}` : "";
  $("summary-about").textContent = `${SETTINGS.summary.caveat} ${SETTINGS.summary.rules_hint}`;
  described = codeOf(query ?? editor.value);
  $("summary-warning").textContent = out ? explanation : verified === false ? `The check found that the query may not answer the question: ${verification}` : "";
  summary.hidden = false;
  showRules();
}

// Rating the last query, or the assistant's answer: "Yes" sends it at once,
// "No" asks what was wrong first. Shown only where answers can be rated
// (feedback.json), after a query or an answer, not after other commands.
let canRate = false;
const rate = $("rate");
const rateButtons = ["rate-good", "rate-bad", "rate-send"].map($);
function hideRating() {
  rate.hidden = true;
  $("rate-note").textContent = "";
  $("rate-comment").value = "";
  $("rate-comment").hidden = $("rate-send").hidden = true;
  rateButtons.forEach((button) => (button.disabled = false));
}
function showRating() {
  rate.hidden = !canRate;
}
function sendRating(verdict) {
  rateButtons.forEach((button) => (button.disabled = true));
  $("rate-note").textContent = "Sending…";
  worker.postMessage({ type: "rate", verdict, comment: $("rate-comment").value.trim() });
}
$("rate-good").addEventListener("click", () => sendRating("good"));
$("rate-bad").addEventListener("click", () => {
  $("rate-comment").hidden = $("rate-send").hidden = false;
  $("rate-comment").focus();
});
$("rate-send").addEventListener("click", () => sendRating("bad"));
$("rate-comment").addEventListener("keydown", (event) => {
  if (event.key !== "Enter") return;
  event.preventDefault();
  sendRating("bad");
});

function showAgent() {
  live.hidden = false;
  live.classList.toggle("running", agentLog.running);
  $("live-summary").textContent = agentLog.count ? `Assistant steps (${agentLog.count})` : "Assistant steps";
  const renderQuery = (text) => {
    const fragment = document.createDocumentFragment();
    fragment.append(...highlightNodes(text));
    return fragment;
  };
  renderAgentLog(agentLog, liveLog, { renderQuery });
  if (agentLog.running) liveLog.scrollTop = liveLog.scrollHeight;
}

// A long step shows how long it has lasted, so that a slow one does not look stuck.
const step = { message: "", since: 0 };
const setStatus = (message, state = "") => {
  Object.assign(step, { message, since: Date.now() });
  Object.assign(statusBox, { textContent: message, className: state });
};
setInterval(() => {
  const seconds = Math.round((Date.now() - step.since) / 1000);
  if (statusBox.className === "busy" && seconds >= 2) statusBox.textContent = `${step.message} (${seconds} s)`;
  tickWaiting(liveLog);
}, 1000);
const html = (markup) => Object.assign(document.createElement("div"), { innerHTML: markup }); // rich escapes its text
const setBusy = (busy) => {
  document.body.toggleAttribute("data-busy", busy);
  busyControls.forEach((control) => (control.disabled = busy));
  showBrainControls();
  if (!busy) {
    $("explain").textContent = explainLabel;
    $("stop").hidden = true;
    input.focus();
  }
};

// The tables of the last result, for the downloads of the brain tab, which
// shows a result that .view may have taken from an earlier reply.
let lastTables = [];

// The file of a result: the worker makes it, the page offers it to be saved.
function requestDownload(block, kind, value = "") {
  setBusy(true);
  setStatus("Preparing the file…", "busy");
  worker.postMessage({ type: "download", block, kind, value });
}

function saveFile({ name, mime, bytes }) {
  const link = Object.assign(document.createElement("a"), { href: URL.createObjectURL(new Blob([bytes], { type: mime })), download: name });
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

// The documentation: its pages in the menu, and what the keyword under the cursor is.
const link = (href, text) => Object.assign(document.createElement("a"), { href, target: "_blank", rel: "noopener", textContent: text });
$("docs-links").replaceChildren(...PAGES.map(([label, page]) => link(DOCS_URL + page, label)));

function showHint() {
  const topic = topicAt(input.value, input.selectionStart);
  $("hint").replaceChildren(
    ...(topic ? [Object.assign(document.createElement("code"), { textContent: topic.word }), ` ${topic.text} · `, link(topic.url, "documentation ↗")] : []),
  );
}
["keyup", "click", "focus"].forEach((type) => input.addEventListener(type, showHint));

// A balloon with the documentation of the predicate the pointer rests on, as the guide gives it.
const balloon = Object.assign(document.createElement("div"), { className: "balloon", hidden: true });
balloon.setAttribute("role", "tooltip");
document.body.append(balloon);
let balloonOf = null; // the name of the predicate shown or about to be
let balloonTimer = 0;
let balloonLeaving = 0; // the pointer left the predicate: the balloon goes unless it comes to it
const balloonTrail = new Trail(); // the predicates the balloon went through by links of rules
const balloonLinks = {
  known: (name) => guide.predicates.some((p) => p.name === name),
  open: (name, from) => { balloonTrail.follow(name, from); showBalloonOf(name); },
  around: (name) => balloonTrail.around(name),
  step: (direction) => { const name = balloonTrail.step(direction); if (name) showBalloonOf(name); },
};

function hideBalloon() {
  clearTimeout(balloonTimer);
  clearTimeout(balloonLeaving);
  balloonOf = null;
  balloon.hidden = true;
}

// The balloon follows a link of a rule: the predicate *name*'s documentation, in the same place.
function showBalloonOf(name) {
  const predicate = guide.predicates.find((candidate) => candidate.name === name);
  if (!predicate || !balloonRect) return;
  balloonOf = name;
  showBalloon(predicate, balloonRect);
}

let balloonRect = null; // where the balloon is anchored: the box of the predicate it began on

function showBalloon(predicate, rect) {
  balloonRect = rect;
  balloon.replaceChildren(...predicateSummary(predicate, balloonLinks));
  balloon.hidden = false;
  const room = 8;
  const left = Math.max(room, Math.min(rect.left, innerWidth - balloon.offsetWidth - room));
  const below = rect.bottom + 4;
  const top = below + balloon.offsetHeight + room > innerHeight && rect.top > balloon.offsetHeight + room ? rect.top - balloon.offsetHeight - 4 : below;
  Object.assign(balloon.style, { left: `${left}px`, top: `${top}px` });
}

editor.hover = (found) => {
  if (!found && !balloon.hidden) {  // left the predicate: the balloon may be reached
    clearTimeout(balloonLeaving);
    balloonLeaving = setTimeout(hideBalloon, SETTINGS.editor.hover_leave_ms);
    return;
  }
  if (found?.name === balloonOf) {
    clearTimeout(balloonLeaving);
    return;
  }
  hideBalloon();
  const predicate = found && guide.predicates.find((candidate) => candidate.name === found.name);
  if (!predicate) return;
  balloonTrail.start(found.name);  // a new trail
  balloonOf = found.name;
  balloonTimer = setTimeout(() => showBalloon(predicate, found.rect), SETTINGS.editor.hover_delay_ms);
};
balloon.addEventListener("mousedown", (event) => event.preventDefault()); // the box keeps its focus, which a blur would end the balloon with
balloon.addEventListener("mouseenter", () => clearTimeout(balloonLeaving));
balloon.addEventListener("mouseleave", () => {
  clearTimeout(balloonLeaving);
  balloonLeaving = setTimeout(hideBalloon, SETTINGS.editor.hover_leave_ms);
});
["input", "keydown", "scroll", "blur"].forEach((type) => input.addEventListener(type, hideBalloon));

// Both boxes get an example: the question in English, and its query,
// when the bank of the assistant has one.
function pickQuestion(text) {
  question.value = text;
  const query = queryOf(guide.questionQueries, text);
  if (query) {
    putQuery(query);
    hideSummary();
  }
  question.focus();
}

// The questions and examples of the engine and its predicates, which put their text in a box.
let guide = { examples: {}, questions: [], moreQuestions: [], questionQueries: {}, questionTopics: {}, predicates: [], commands: [] };
// The documentation of the predicate *name* in the guide, open and in view: where a link of a
// rule, or the buttons back and forward, lead. The filter is cleared if it hides it.
function showPredicateDoc(name) {
  const target = guide.predicates.find((predicate) => predicate.name === name);
  if (!target) return;
  openPredicate(name);
  $("guide").open = true;
  const filter = $("guide-filter");
  if (filter.value && !matches(target, filter.value)) filter.value = "";
  const find = () => [...$("guide-relations").children].find((item) => item.dataset.predicate === name);
  showGuide();
  if (!find()) {  // beyond the predicates listed: the filter keeps it alone
    filter.value = name;
    showGuide();
  }
  const item = find();
  item?.scrollIntoView({ block: "center", behavior: "smooth" });
  item?.classList.add("flash");
  setTimeout(() => item?.classList.remove("flash"), 1500);
}

function showGuide() {
  if (!$("guide").open) return;
  $("guide-questions-box").hidden = !guide.questions.length;
  const putQuestion = (text) => pickQuestion(text);
  renderExamples($("guide-questions"), guide.questions, putQuestion, "Put this question in the box of the assistant");
  const more = filterQuestions(guide.moreQuestions, $("guide-more-filter").value);
  $("guide-more-box").hidden = !guide.moreQuestions.length;
  $("guide-more-count").textContent = `${guide.moreQuestions.length} more, of the assistant's examples`;
  $("guide-more-status").textContent = more.length === guide.moreQuestions.length ? "" : more.length ? `${more.length} of ${guide.moreQuestions.length} questions` : "No question has all these words.";
  renderGroupedQuestions($("guide-more"), more, guide.questionTopics, putQuestion, "Put this question in the box of the assistant");
  const list = $("guide-examples");
  const width = Math.max(30, Math.floor((list.clientWidth - 24) / 7.5)); // 12.5px monospace
  renderExamples(list, guide.examples.datalog, (query) => {
    putQuery(query);
    // the question this query answers, when the assistant's bank has it
    const asked = questionOf(guide.questionQueries, query);
    if (asked) question.value = asked;
    hideSummary();
    input.focus();
  }, undefined, (query) => (!list.clientWidth ? query : layoutQuery(query, width)));
  renderPredicates($("guide-relations"), guide.predicates, $("guide-filter").value, (text) => editor.insert(text), SETTINGS.guide.relations_shown, (query) => {
    putQuery(query);
    hideSummary();
    input.focus();
  }, showPredicateDoc);
  renderCommands($("guide-commands"), guide.commands, $("guide-filter").value, (name) => editor.insert(name), (topic) => run(`.help ${topic}`));
  showBuilder();
}
// The form of the common questions: those the engine has the predicates of, in Datalog.
const builder = $("builder");
function showBuilder() {
  const templates = availableTemplates(guide.predicates.map((predicate) => predicate.name));
  builder.hidden = !templates.length;
  if (builder.hidden) return;
  const select = $("builder-template");
  const key = templates.map((template) => template.id).join();
  if (select.dataset.key === key) return; // the fields keep what was typed in them
  select.dataset.key = key;
  select.replaceChildren(...templates.map((template) => new Option(template.label, template.id)));
  showFields();
}
function showFields() {
  const template = TEMPLATES.find((t) => t.id === $("builder-template").value);
  $("builder-error").textContent = "";
  $("builder-fields").replaceChildren(...template.fields.map((field) => Object.assign(document.createElement("input"), {
    name: field.name, placeholder: field.placeholder, value: field.value ?? "", spellcheck: false, autocomplete: "off",
    ariaLabel: field.label, title: field.label,
  })));
}
$("builder-template").addEventListener("change", showFields);
builder.addEventListener("submit", (event) => {
  event.preventDefault();
  const template = TEMPLATES.find((t) => t.id === $("builder-template").value);
  try {
    const query = buildQuery(template, Object.fromEntries(new FormData(builder)));
    putQuery(query);
    hideSummary();
    input.focus();
    $("builder-error").textContent = "";
  } catch (error) {
    $("builder-error").textContent = error.message;
  }
});
$("guide").addEventListener("toggle", showGuide);
$("guide-queries").addEventListener("toggle", showGuide); // the examples are laid out for the width of their list
$("guide-filter").addEventListener("input", showGuide);
$("guide-more-filter").addEventListener("input", showGuide);
// Another example question in the box of the assistant, whatever it holds.
$("guide-shuffle").addEventListener("click", () => {
  const pick = exampleQuestion([...guide.questions, ...guide.moreQuestions], question.value);
  if (!pick) return;
  pickQuestion(pick);
  suggested = pick;
  question.select();
});

// A query shared as a link is put in the box, not run.
function restoreShared() {
  const shared = decodeShare(location.hash);
  if (!shared) return;
  editor.value = shared.code;
}

// An answer of the assistant with no query, *missing* (noAnswer), to the
// *asked* question: said where the question is, why, and what to try; null
// hides it.
let missingQuery = "";
function showNoAnswer(missing, asked = "") {
  $("no-answer").hidden = !missing;
  if (!missing) return;
  $("no-answer-question").textContent = asked;
  $("no-answer-reason").textContent = missing.reason;
  Object.assign($("no-answer-said"), { textContent: missing.said ? `In its words: ${missing.said}` : "", hidden: !missing.said });
  missingQuery = missing.query;
  $("no-answer-query").hidden = !missing.query;
  $("no-answer-box").textContent = input.value.trim()
    ? "The query box still holds the query that was there before; the result shown is not an answer to this question."
    : "";
  $("no-answer-edit").dataset.question = asked;
}
$("no-answer-edit").addEventListener("click", (event) => {
  question.value = event.currentTarget.dataset.question || question.value;
  question.focus();
  question.select();
});
$("no-answer-query").addEventListener("click", () => {
  putQuery(missingQuery);
  hideSummary();
  input.focus();
});
$("no-answer-steps").addEventListener("click", () => {
  live.hidden = false;
  live.open = true;
  live.scrollIntoView({ behavior: "smooth", block: "nearest" });
});
$("no-answer-examples").addEventListener("click", () => {
  $("guide").open = true;
  showGuide();
  $("guide").scrollIntoView({ behavior: "smooth", block: "start" });
});

// The past questions, the newest first, each with the query it gave: to put
// that query back in the box, in its language, or to ask the question again.
function showAsked() {
  const entries = asked.newest();
  $("asked").hidden = !entries.length;
  $("asked-summary").textContent = `Past questions (${entries.length})`;
  const when = (at) => new Date(at).toLocaleString([], { dateStyle: "short", timeStyle: "short" });
  $("asked-list").replaceChildren(...entries.slice(0, SETTINGS.history.questions_shown).map((entry) => {
    const item = document.createElement("li");
    const text = Object.assign(document.createElement("p"), { className: "asked-question", textContent: entry.question });
    const shown = entry.valid && entry.query
      ? Object.assign(document.createElement("pre"), { className: "asked-query" })
      : Object.assign(document.createElement("p"), { className: "asked-none", textContent: "No valid query came of it." });
    if (shown.tagName === "PRE") shown.append(...highlightNodes(layoutQuery(entry.query, SETTINGS.history.question_width)));
    const actions = Object.assign(document.createElement("div"), { className: "asked-actions" });
    if (entry.valid && entry.query) {
      actions.append(Object.assign(document.createElement("button"), {
        type: "button", textContent: "Use this query", title: "Put this query in the box, with what the assistant said of it",
        onclick: () => useAsked(entry),
      }));
    }
    actions.append(
      Object.assign(document.createElement("button"), {
        type: "button", className: "quiet", textContent: "Ask again", title: "Put this question in the box of the assistant",
        onclick: () => { question.value = entry.question; question.focus(); },
      }),
      Object.assign(document.createElement("time"), { dateTime: new Date(entry.at).toISOString(), textContent: when(entry.at) }),
    );
    item.append(text, shown, actions);
    return item;
  }));
}

// The query of a past question back in the box, with its summary.
function useAsked(entry) {
  putQuery(entry.query);
  showSummary({ valid: true, explanation: entry.explanation, out_of_steps: entry.out_of_steps }, entry.question);
  input.focus();
}

function showHistory() {
  history_.replaceChildren(new Option("History", ""), ...[...history.entries].reverse().map((e) => new Option(e.replace(/\s+/g, " ").slice(0, 90), e)));
}

// Show *what* in the results, in the tab *tab*.
function show(tab, ...nodes) {
  $(tab).replaceChildren(...nodes);
  $(`tab-${tab}`).hidden = false;
  results.classList.add("has");
  selectTab(tab);
}

// The tab shown of the results, as the tab list tells it.
function selectTab(tab) {
  results.dataset.tab = tab;
  for (const name of TABS) {
    $(`tab-${name}`).setAttribute("aria-selected", name === tab);
    $(`tab-${name}`).tabIndex = name === tab ? 0 : -1; // arrows move the focus, also to a greyed tab
  }
}

// A failed start, in plain words, with the technical message folded.
function fail(message) {
  const { summary, detail } = explainStartError(message);
  setStatus("The REPL could not start.", "error");
  $("fatal-text").textContent = summary;
  $("fatal-detail").textContent = detail;
  $("fatal").hidden = false;
  $("boot").hidden = true;
}

// The AI assistant: the form, and the key given to the worker.
const choices = () => {
  const data = Object.fromEntries(new FormData(llmForm));
  return { provider: data.provider, model: data.model.trim(), baseUrl: (data.baseUrl ?? "").trim(), effort: data.effort ?? "", key: data.key.trim(), remember: llmForm.elements.remember.checked };
};

function showProvider() {
  const preset = providers.find((p) => p.id === llmForm.elements.provider.value);
  llmForm.elements.model.placeholder = preset?.model || "model";
  llmForm.elements.baseUrl.hidden = !preset || Boolean(preset.base_url);
  llmForm.elements.baseUrl.required = !llmForm.elements.baseUrl.hidden;
}

// The assistant can answer: a key is in use, or the REPL has one.
let assistantReady = false;
// The example question put in the box, while it is left as it is.
let suggested = "";

// An example question of the engine, at random, in the box of the
// assistant, when the box is empty and the assistant can answer.
function suggestQuestion() {
  const pool = [...guide.questions, ...guide.moreQuestions];
  const pick = suggestedQuestion(pool, question.value, assistantReady);
  if (pick) {
    suggested = question.value = pick;
    return;
  }
  // The assistant cannot answer, or the box has text: the example is the
  // box's hint, in grey.
  const example = exampleQuestion(pool);
  askPlaceholder = example ? `Ask in English, e.g. ${example}` : DEFAULT_ASK;
  placeAsk();
}

// Whether the page gives a key of its own, rather than the server's, and
// whether the user may (a server of users may forbid it).
let pageKey = false;
let ownKeyAllowed = true;

// The menu of the assistants the user may choose among (theirs and their
// groups'), when they have more than one: the choice is the account page's,
// and it answers in every open page at once.
function chooseAssistant(assistants, chosen) {
  const menu = $("assistant-choice");
  menu.hidden = assistants.length < 2 || !bundle.users;
  menu.replaceChildren(...assistants.map((a) => Object.assign(new Option(a.label, a.id), { selected: a.id === chosen })));
}

$("assistant-choice").addEventListener("change", async (event) => {
  const menu = event.target;
  menu.disabled = true;
  try {
    const response = await fetch("/account/api/llm-choice", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: menu.value }) });
    if (!response.ok) fail((await response.json()).error ?? "The assistant could not be chosen.");
  } finally {
    menu.disabled = false;
  }
});

// What the server's assistant is: *ready* to answer (the key of the user's
// account, their group or the server), and whether the user may give their
// own key; a key the page gives stays in use.
function serverAssistant(ready, ownKey, assistants = [], chosen = "") {
  ownKeyAllowed = ownKey;
  chooseAssistant(assistants, chosen);
  $("key").hidden = $("llm-details").hidden = !ownKey;
  if (!ownKey) {
    pageKey = $("llm-details").open = false;
    $("llm-summary").textContent = "bring your own API key";
    $("key").textContent = "API key";
  }
  if (pageKey) return;
  assistantReady = Boolean(ready);
  Object.assign($("ask-run"), { title: ready ? "" : "Add an API key to use the assistant" }).classList.toggle("ghost", !ready);
  $("explain").hidden = !ready;
  $("refine-run").hidden = !ready;
  $("ask-note").hidden = false;
  if (ready) {
    $("ask-note").textContent = `Asking uses the AI assistant ${ownKey ? "set for you on this server, unless you give your own API key" : "your admin set for you"}.`;
    suggestQuestion();
  } else if (bundle.users) {
    $("ask-note").textContent = ownKey
      ? "Asking needs an API key from an AI provider: click API key, or save one on your Account page."
      : "Asking needs an AI assistant, which your admin has not set for you.";
  }
}

function useKey() {
  pageKey = true;
  assistantReady = true;
  suggestQuestion();
  $("llm-error").hidden = true;
  const chosen = choices();
  worker.postMessage({ type: "llm", ...chosen });
  Object.assign($("ask-run"), { title: "" }).classList.remove("ghost");
  $("llm-summary").textContent = `${providers.find((p) => p.id === chosen.provider)?.label ?? chosen.provider}, key in use`;
  $("key").textContent = "API key ✓";
  $("ask-note").hidden = true;
  $("explain").hidden = false;
  $("refine-run").hidden = false;
}

function setProviders(list) {
  providers = list;
  const saved = llmSettings.load();
  const { elements } = llmForm;
  elements.provider.replaceChildren(...list.map((p) => new Option(p.label, p.id)));
  if (list.some((p) => p.id === saved.provider)) elements.provider.value = saved.provider;
  Object.assign(elements.model, { value: saved.model });
  Object.assign(elements.baseUrl, { value: saved.baseUrl });
  elements.effort.value = saved.effort;
  Object.assign(elements.key, { value: saved.key });
  elements.remember.checked = saved.remember;
  elements.provider.disabled = !list.length;
  llmForm.querySelector("button").disabled = !list.length;
  showProvider();
  $("llm-summary").textContent = list.length ? "bring your own API key" : "not in this version of NeuroLang";
  if (list.length && saved.key && ownKeyAllowed) useKey();
}

// Offer the engines of the bundle: a select, when there are several.
async function loadEngines() {
  try {
    bundle = await (await fetch("bundle.json", { cache: "no-store" })).json();
  } catch {
    bundle = {}; // the worker tells that the bundle is missing
  }
  // The records of a SPARQL endpoint's load: the admin console's, over settings.yaml.
  Object.assign(SETTINGS.sparql, bundle.sparql);
  offerPresets();
  $("endpoint-live").parentElement.hidden = bundle.backend !== "local"; // only a server asks live
  Object.assign($("endpoint-records"), { value: SETTINGS.sparql.records, max: SETTINGS.sparql.max_records });
  $("endpoint-query").value ||= SETTINGS.sparql.default_query; // shown, so the query that runs is the one seen
  const engines = Object.entries(bundleEngines(bundle));
  engineSelect.replaceChildren(
    ...engines.map(([name, entry]) => Object.assign(document.createElement("option"), { value: name, textContent: entry.label })),
  );
  engineSelect.hidden = engines.length < 2;
}

// The id of this tab's session, on a server that keeps one per tab, once found.
let tabId = null;

// The version to run, from the page's address: ?repo=OWNER/NAME&ref=BRANCH,
// and the engine: ?engine=NAME.
function start({ restore = null } = {}) {
  lastTables = [];
  if (!restore) session.replace([]); // a new engine has none of the rules
  rerun = null; // a stop, a restart, end what ran again
  worker?.terminate();
  const params = new URLSearchParams(location.search);
  const [repo, ref] = [params.get("repo") || DEFAULT_REPO, params.get("ref") || ""];
  const { name: engine, full } = engineChoice(params, bundle);
  engineSelect.value = engine;
  $("credits").href = `credits.html#${engine}`;
  Object.assign(version.elements.repo, { value: repo });
  Object.assign(version.elements.ref, { value: ref });
  $("version-summary").textContent =
    bundle.backend === "local" ? "the Python of this machine" : ref ? `${repo} at ${ref}` : "the build of this page";
  out.replaceChildren();
  out.classList.remove("quiet");
  results.classList.remove("has");
  $("table").replaceChildren();
  $("brain").replaceChildren();
  $("tab-brain").hidden = true;
  brainShowable = false;
  showBrainControls();
  $("network").replaceChildren();
  $("tab-network").hidden = true;
  selectTab("table");
  $("fatal").hidden = $("failed").hidden = true;
  $("boot").hidden = false;
  agentLog.reset();
  live.hidden = true;
  setStatus("Starting…", "busy");
  setBusy(true);
  input.disabled = false; // the query can be written while the engine loads
  // A page served with NeuroLang in the Python of this machine
  // (neurolang-repl-serve --local) has it answer, not Pyodide: its
  // assistant is that of the machine's configuration, unless a key is given.
  const local = bundle.backend === "local";
  // A server of users (--users): who is logged in, their account, logging out.
  $("account").hidden = $("logout").hidden = !bundle.users;
  if (bundle.users) {
    fetch("/account/api/me").then((response) => response.ok && response.json()).then((me) => {
      if (me?.name) $("account").textContent = me.orcid_name || me.name; // the name ORCID gives
      if (me?.guest) $("account").removeAttribute("href"); // a guest has no account
    }).catch(() => {});
  }
  worker = new Worker(local ? "local_worker.js" : "worker.js", { type: "module" });
  if (local) {
    $("ask-note").textContent =
      "Asking uses the AI assistant configured on this machine, as neurolang-query does, or the API key you give.";
  }
  worker.onerror = (event) => fail(event.message || "the browser ended its worker, perhaps out of memory");
  worker.onmessage = ({ data }) => {
    if (data.type === "reply" && replaying) replayStep(data);
    else workerMessages[data.type]?.(data, restore);
  };
  const message = { type: "start", repo, ref, full, engine };
  if (!local) return worker.postMessage(message);
  // The server keeps a session per tab: this tab's, unless restarted since.
  const current = worker;
  tabId ??= tabSession(store("sessionStorage"));
  tabId.then((session) => worker === current && current.postMessage({ ...message, session }));
}

// What the page does with each kind of message of the worker; *restore* is what a stop gave to give back.
const workerMessages = {
  // The assistant of the user changed on the server (their account page, an admin).
  assistant: (data) => serverAssistant(data.ready, data.ownKey !== false, data.assistants, data.chosen),
  // The login expired: the login page, then back here.
  login: () => location.assign(`/login?next=${encodeURIComponent(location.pathname + location.search)}`),
  status: (data) => setStatus(data.message, "busy"),
  error: (data) => {
    afterReply = null; // what was to run after is not
    fail(data.message);
  },
  ready: (data, restore) => {
    setStatus("Ready.");
    $("boot").hidden = true;
    $("banner").replaceChildren(html(data.banner));
    ownKeyAllowed = data.ownKey !== false; // before a saved key is sent
    setProviders(data.providers ?? []);
    if ("assistant" in data) serverAssistant(data.assistant, ownKeyAllowed, data.assistants, data.chosen);
    canRate = Boolean(data.canRate);
    if (data.ratingNote) $("rate-disclosure").textContent = data.ratingNote;
    // This server logs what the user runs (--activity-db).
    $("log-note").textContent = data.logNote ?? "";
    $("log-note").hidden = !data.logNote;
    guide = { examples: data.examples ?? {}, questions: data.questions ?? [], moreQuestions: data.moreQuestions ?? [], questionQueries: data.questionQueries ?? {}, questionTopics: data.questionTopics ?? {}, predicates: data.predicates ?? [], commands: data.commands ?? [] };
    suggestQuestion();
    if (!input.value && !decodeShare(location.hash)) guideForStart = $("guide").open = true; // examples to start from
    $("guide-queries").open = !guide.questions.length; // the queries, when there is no question to start from
    showGuide();
    if (restore) return replay(restore);
    setBusy(false);
    restoreShared();
    // A first visit has a query to run in the box, not an empty one.
    const first = decodeShare(location.hash) ? "" : startingQuery(guide.examples, { box: input.value, visited: history.entries.length > 0 });
    if (first) putQuery(first);
  },
  uploaded: (data) => uploaded?.(data),
  file: (data) => {
    setBusy(false);
    if (data.error) return setStatus(`The file could not be made: ${data.error}`, "error");
    saveFile(data);
    setStatus("Ready.");
  },
  agent: (data) => {
    agentLog.apply(data);
    showAgent();
    if (data.event === "ask") {
      live.open = true; // the steps are seen while they come; closed by the user, they stay closed
      showNoAnswer(null);
      asking = { question: data.question ?? "", language: data.language ?? "datalog" };
      hideSummary();
      hideRating();
    }
    if (data.event === "done") {
      showNoAnswer(noAnswer(data), asking?.question);
      showSummary(data, asking?.question);
      if (asking) showRating();
      if (asking) asked.add({ ...asking, query: data.query ?? "", valid: data.valid, explanation: data.explanation, out_of_steps: data.out_of_steps });
      asking = null;
      showAsked();
    }
  },
  rated: (data) => {
    $("rate-note").textContent = data.message;
    $("rate-note").focus();
    if (!data.ok) rateButtons.forEach((button) => (button.disabled = false));
    else $("rate-comment").hidden = $("rate-send").hidden = true;
  },
  llm: (data) => {
    if (!data.ok) Object.assign($("llm-error"), { textContent: data.message, hidden: false });
  },
  // The server ended this tab's session (unused for long, room for another, a query too long): its rules
  // come back, as after a stop, then what was run runs again. Ended again while they come back, or at once
  // after, it is told, not looped.
  ended: (data) => {
    if (replaying || rerun !== null) {
      replaying = rerun = null;
      return workerMessages.reply({ failed: true, viewers: [], tables: [], html: `<pre>${data.message.replace(/&/g, "&amp;").replace(/</g, "&lt;")}</pre>` });
    }
    const entries = session.entries.map((entry) => ({ ...entry }));
    setStatus("The server had ended this session: its rules come back, then this runs again…", "busy");
    start({ restore: { entries, box: editor.value, then: data.text } });
  },
  reply: (data) => {
    rerun = null;
    if (quietRun) {
      const { before, after } = quietRun;
      quietRun = null;
      before?.(data);
      applyReply(data);
      setStatus(data.failed ? "Ready (the last statement failed)." : "Ready.", data.failed ? "warn" : "");
      setBusy(false);
      after?.(data);
      return replied(data);
    }
    setStatus(data.failed ? "Ready (the last statement failed)." : "Ready.", data.failed ? "warn" : "");
    if (!data.failed) session.add(lastRun);
    if (!data.failed && lastEndpoint) {
      endpointHistory.add(lastEndpoint);
      showEndpoints();
    }
    const log = html(data.html);
    showLog(log, !data.failed && Boolean(data.tables?.length), Boolean(data.failed));
    if (data.notice) out.append(html(data.notice)); // what the server tells beside the result
    if (data.ratable) showRating();
    applyReply(data);
    // A failure without a table hides the last result, not to be taken for its own; one of the assistant's leaves it.
    if (data.failed && !data.tables?.length && !ofAssistant(lastRun.trim())) results.classList.remove("has");
    if (data.tables?.length) showTables(data);
    showGraph(data);
    if (data.viewers?.length) showViewer(data.viewers.at(-1));
    else if (data.tables?.length) {
      markViewerStale(data.tables);
      if (!data.failed && wantsBrain(data.tables)) viewInBrain();
    }
    else if (/^\.view\b/.test(lastRun.trim())) dropViewer(); // the view failed: its output says why
    setBusy(false);
    if (data.failed) pointAtError(log.textContent);
    // On a narrow screen the result is under the query: it is brought into view.
    if (stacked.matches && !$("no-answer").hidden) $("no-answer").scrollIntoView({ behavior: "smooth", block: "start" });
    else if (stacked.matches && (data.tables?.length || data.graph || data.failed)) $("result-title").scrollIntoView({ behavior: "smooth", block: "start" });
    replied(data);
  },
};

// The buttons of a row of the uploads: an icon and a word each.
const UPLOAD_ICONS = {
  download: '<path d="M12 4v11M7 10l5 5 5-5M5 20h14"/>',
  // a brain with a spark: the image is decoded into the concepts it resembles
  decode: '<path d="M9.5 5a3 3 0 0 0-5.3 1.9A3.6 3.6 0 0 0 2.7 12a3.6 3.6 0 0 0 1.4 5.2A3.2 3.2 0 0 0 9.5 19.3V5"/><path d="M9.5 5a3 3 0 0 1 4.2-1.5M16.3 9a3.6 3.6 0 0 1 .5 5.5 3.6 3.6 0 0 1-1.7 2.7 3.2 3.2 0 0 1-5.6 2.1"/><path d="M5.2 11.5h2.3M9.5 14c1.5 0 2.6-.8 3.2-2.2"/><path fill="currentColor" stroke-width="1" d="M19.6 1.2c.4 2.2 1.1 2.9 3.2 3.3-2.1.4-2.8 1.1-3.2 3.3-.4-2.2-1.1-2.9-3.3-3.3 2.2-.4 2.9-1.1 3.3-3.3z"/>',
  rename: '<path d="M4 20h4L19 9a2.8 2.8 0 0 0-4-4L4 16v4zM13.5 6.5l4 4"/>',
  remove: '<path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/>',
  // a bundle of streamlines whose ends are in regions of the atlas: indexed, each is labelled by them
  index: '<rect x="2" y="15" width="6" height="6" rx="1.5" fill="currentColor" stroke="none"/><rect x="16" y="3" width="6" height="6" rx="1.5" fill="currentColor" stroke="none"/><path d="M5 15C5 9 13 13 16 7"/><path d="M8 17c4 0 6-6 10-8" opacity=".75"/><path d="M5 12c1-4 6-3 9-6" opacity=".5"/>',
};
function iconButton(kind, text, label, action) {
  const button = Object.assign(document.createElement("button"), {
    type: "button", className: `upload-${kind}`, title: label,
  });
  button.setAttribute("aria-label", label);
  button.setAttribute("aria-describedby", "uploaded-note");
  button.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">${UPLOAD_ICONS[kind]}</svg>`;
  button.append(text);
  button.addEventListener("click", action);
  return button;
}
// Remove the uploaded file *name* from the session, quietly: its panel
// says so, with an Undo, and the focus goes to the next file's Remove.
function removeUpload(name) {
  const bytes = uploads.get(name);
  const entries = session.entries.map((entry) => ({ ...entry }));
  const rows = [...$("uploaded-list").rows];
  const at = rows.findIndex((row) => row.cells[0].textContent === name);
  run(`.uploads remove '${name}'`, { quiet: { after: (data) => {
    if (data.failed) return setUploadsStatus(plainText(data.html), null, true);
    setUploadsStatus(plainText(data.html), bytes && (() => restoreUpload(name, bytes, entries)));
    const removes = $("uploaded-list").querySelectorAll("button.upload-remove");
    (removes[Math.min(at, removes.length - 1)] ?? $("uploaded-summary")).focus();
  } } });
}
// Rename the relation *relation* loaded from an uploaded file, as the user
// names it: the assistant, and the page, know it by that name.
function renameRelation(relation) {
  const name = window.prompt(`Rename ${relation} as:`, relation)?.trim();
  if (!name || name === relation) return;
  const text = `.rename ${relation} ${name}`;
  run(text, { quiet: { after: (data) => {
    if (!data.failed) session.add(text); // replayed after the file is loaded again
    setUploadsStatus(plainText(data.html), null, data.failed);
  } } });
}
// Undo a removal: the session brings the file back, and the page its bytes
// and the statements loading it.
function restoreUpload(name, bytes, entries) {
  run(`.uploads restore '${name}'`, { quiet: {
    before: (data) => {
      if (data.failed) return;
      uploads.set(name, bytes);
      session.replace(entries);
    },
    after: (data) => {
      setUploadsStatus(plainText(data.html), null, data.failed);
      $("uploaded-summary").focus();
    },
  } });
}
// The line of the uploads panel telling what was done, with an Undo.
function setUploadsStatus(text, undo = null, failed = false) {
  const line = $("uploads-status");
  line.replaceChildren(text);
  line.classList.toggle("agent-bad", failed);
  if (undo) {
    const button = Object.assign(document.createElement("button"), { type: "button", textContent: "Undo" });
    button.addEventListener("click", undo);
    line.append(" ", button);
  }
  line.hidden = !text;
}
const plainText = (markup) => Object.assign(document.createElement("div"), { innerHTML: markup }).textContent.trim();

// The type of an uploaded file, for its download.
function uploadMime(name) {
  if (/\.gz$/i.test(name)) return "application/gzip";
  if (/\.csv$/i.test(name)) return "text/csv";
  if (/\.tsv$/i.test(name)) return "text/tab-separated-values";
  return "application/octet-stream";
}

// The files uploaded in the session, as the latest reply tells them: hidden
// without any.
function showUploads(listed) {
  const summary = uploadsSummary(listed);
  $("uploaded").hidden = !summary;
  $("uploaded-summary").textContent = summary;
  $("uploaded-list").replaceChildren(...uploadRows(listed).map((cells, n) => {
    const file = listed.files[n];
    const row = document.createElement("tr");
    for (const text of cells) row.append(Object.assign(document.createElement("td"), { textContent: text, title: text }));
    const name = cells[0];
    const actions = document.createElement("td");
    actions.className = "upload-actions";
    if (!file.engine && uploads.has(name)) { // the page has its bytes (it uploaded it)
      actions.append(iconButton("download", "Download", `Download ${name}`,
        () => saveFile({ name, mime: uploadMime(name), bytes: uploads.get(name) })));
    }
    const decoding = decodings.get(name); // an image: its decoding query may be offered again
    if (decoding) {
      actions.append(iconButton("decode", "Decode", `Decode ${name}`, () => {
        offerDecoding(name, decoding.query, decoding.kind, decoding.threshold, decoding.cortex_query, decoding.relation, decoding.radius, decoding.index);
        $("decode-offer").scrollIntoView({ block: "nearest" });
      }));
    }
    // A tractogram, on an engine of tractography: one is indexed at a time.
    if (file.index) {
      actions.append(iconButton("index", "Index", file.engine
        ? `Index the engine's tractogram ${name} again, for the rules of the bundles`
        : `Index ${name} for the rules of the bundles, in place of the tractogram indexed`,
        () => indexTractogram(name, file.index, file.engine)));
    } else if (file.indexed) {
      const button = iconButton("index", "Indexed", `${name} is the tractogram the rules of the bundles select from, as ${file.indexed}`, () => {});
      button.disabled = true;
      actions.append(button);
    }
    for (const relation of file.engine ? [] : file.loaded) {
      actions.append(iconButton("rename", "Rename", `Rename ${relation}, loaded from ${name}`, () => renameRelation(relation)));
    }
    // The engine's tractogram is listed to be indexed again, never removed;
    // nor an ontology loaded, which stays in the session (.clear unloads it).
    if (!file.engine && file.ontology === undefined) actions.append(iconButton("remove", "Remove", `Remove ${name}`, () => removeUpload(name)));
    row.append(actions);
    return row;
  }));
}

// What a reply changes in the page besides its output: the predicates, the language, and the box.
function applyReply(data) {
  if (data.uploads) {
    // A file the session no longer has (.uploads remove) is not uploaded,
    // nor loaded, again when the session is given back.
    const removed = removedUploads([...uploads.keys()], data.uploads);
    for (const name of removed) { uploads.delete(name); decodings.delete(name); }
    if (removed.length) session.replace(withoutUploads(session.entries, removed));
    showUploads(data.uploads);
  }
  if (data.predicates) guide.predicates = data.predicates;
  showGuide();
  if (data.prompt) putQuery(data.prompt); // what the assistant wrote
  else editor.refresh();
}

// The tables of a reply, each with the queries that go on from it when it is the only one;
// those of a program with several queries (ans[name]) in a tab each.
function showTables({ tables, prompt }) {
  lastTables = tables;
  // A result is a relation to go on from only if the query that made it is known.
  const query = prompt || (lastRun.trim().startsWith(".") ? "" : lastRun);
  const render = (table) => renderTable(table, {
    download: requestDownload,
    pmc,
    followUps: tables.length === 1 ? (payload) => followUps(payload, query, { peaks: hasPeaks() }) : null,
    use: goOn,
  });
  if (tables.length > 1) show("table", answerTabs(tables, render));
  else show("table", ...tables.map(render));
  showNetwork(tables);
}

// The network of the answers whose rows are edges (concept_1, concept_2,
// weight), in the network tab; an answer that is none hides that of the last.
function showNetwork(tables) {
  const view = networkViews(tables);
  $("network").replaceChildren(...(view ? [view] : []));
  $("tab-network").hidden = !view;
}

// The brain viewer page of a reply, in the brain tab, with the buttons of the images of the tables.
function showViewer(page) {
  const viewer = Object.assign(document.createElement("iframe"), { sandbox: "allow-scripts", srcdoc: themed(page, theme()), title: "NeuroLang brain viewer" });
  show("brain", ...[imageButtons(lastTables, requestDownload), viewer].filter(Boolean));
  brainShowable = true;
  setViewerStale(false);
}

// A result with regions, voxels or a network of them opens in the brain by itself, if the visitor
// has not turned it off (the More menu), unless it is empty or very large.
const AUTO_BRAIN = "neurolang-repl-auto-brain";
const autoBrain = $("auto-brain");
autoBrain.checked = (store("localStorage")?.getItem(AUTO_BRAIN) ?? String(SETTINGS.viewer.auto)) !== "false";
autoBrain.addEventListener("change", () => store("localStorage")?.setItem(AUTO_BRAIN, String(autoBrain.checked)));
const wantsBrain = (tables) => autoBrain.checked
  && tables.some((table) => table.viewable && table.total > 0 && table.total <= SETTINGS.viewer.auto_max_rows);

// View the last result in the brain tab without a word in the log: if the viewer cannot, the table stays.
function viewInBrain() {
  run(".view", { quiet: { after: (reply) => {
    if (!reply.failed && reply.viewers?.length) showViewer(reply.viewers.at(-1));
  } } });
}

function setViewerStale(stale) {
  viewerStale = stale;
  showBrainControls();
}
// A result with a table that is viewable can be tried in the brain: its tab is there, and views it.
function markViewerStale(tables) {
  brainShowable = tables.some((table) => table.viewable);
  $("tab-brain").hidden = false;
  setViewerStale(true);
}

// No viewer: that of an earlier result is not to be taken for the last one's.
function dropViewer() {
  $("brain").replaceChildren();
  brainShowable = Boolean(lastTables?.some((table) => table.viewable)); // the log says why the view failed
  setViewerStale(brainShowable);
  if (results.dataset.tab === "brain") selectTab("table");
}

// Open the tab *tab* of the results: the brain tab of an earlier result views the last one.
function openTab(tab) {
  if ($(`tab-${tab}`).getAttribute("aria-disabled") === "true") return;
  if (tab === "brain" && viewerStale && !$("run").disabled) return run(".view");
  selectTab(tab);
}

let graphUrl = null; // the address of the page of the graph shown

// The pages in frames, the brain viewer and the graph: they are as tall as
// they say, so that they have no scrollbars within the page, and have its theme.
const resultFrames = () => [...document.querySelectorAll("#brain iframe, #graph iframe")];
const theme = () => document.documentElement.dataset.theme;
// The graph, the plans and the code of a query are one thing seen three ways: a node of the graph (or the
// plan of its rule) selects its rule in the box, and the caret in a rule selects its node.
let located = null; // the predicate the graph and the box last agreed on
let rulesNote = {}; // what the graph says of each rule, for those that have no comment of their own

// A sentence of the summary as a button, followed by a space: it selects the rules it talks about in the box,
// the list of rules and the graph.
function sentenceButton({ text, rules: names }, index) {
  const button = Object.assign(document.createElement("button"), { type: "button", textContent: text });
  button.dataset.sentence = index;
  button.addEventListener("click", () => {
    if (names.length) locate(names[0], names, index);
    else markRule([], index);
    if (names.length) document.querySelector("#graph iframe")?.contentWindow.postMessage(selectMessage(names), "*");
  });
  return [button, " "];
}

// The rules of the box in words, under the summary: the comment lines above each (the assistant writes them),
// else what the graph notes of how the rule combines its atoms. Selecting one shows it in the box and the graph.
function showRules() {
  if (summary.hidden) return;
  const stale = codeOf(editor.value) !== described; // the query is no longer the one the words are of
  $("summary-stale").textContent = stale ? SETTINGS.summary.stale : "";
  $("summary-text").classList.toggle("stale", stale);
  markSentences();
  $("summary-rules").replaceChildren(...rules(editor.value).map(({ name, comment }) => {
    const said = comment || (Object.hasOwn(rulesNote, name) ? rulesNote[name] : "");
    const text = said ? Object.assign(document.createElement("span"), { textContent: said, className: comment ? "" : "automatic", title: comment ? "" : "Worded by NeuroLang from the rule: the assistant gave no description of it" }) : "";
    const button = Object.assign(document.createElement("button"), { type: "button" });
    button.dataset.name = name;
    markCurrent(button, marked.includes(name));
    button.append(text, Object.assign(document.createElement("code"), { textContent: name }));
    button.addEventListener("click", () => {
      locate(name);
      document.querySelector("#graph iframe")?.contentWindow.postMessage(selectMessage(name), "*");
    });
    const item = document.createElement("li");
    item.append(button);
    return item;
  }));
}
editor.changed = showRules;
function markCurrent(button, on) {
  if (on) button.setAttribute("aria-current", "true");
  else button.removeAttribute("aria-current");
}
let marked = []; // the rules marked in the list, and the sentence marked: the one selected, else those that talk of them
let markedSentence = null;
function markSentences() {
  for (const button of $("summary-text").querySelectorAll("button")) {
    const index = Number(button.dataset.sentence);
    markCurrent(button, markedSentence === null ? sentences[index].rules.some((name) => marked.includes(name)) : index === markedSentence);
  }
}
// Marks the rules *names* in the list, and the *sentence* selected, or else the sentences that talk of them.
function markRule(names, sentence = null) {
  marked = [].concat(names);
  markedSentence = sentence;
  for (const button of $("summary-rules").querySelectorAll("button")) markCurrent(button, marked.includes(button.dataset.name));
  markSentences();
}
function locate(name, names = [name], sentence = null) {
  located = name;
  markRule(names, sentence);
  const rule = ruleOf(editor.value, name);
  if (!rule) return;
  input.setSelectionRange(rule.start, rule.end); // the focus stays where it is: the list, or the graph
}
["keyup", "click"].forEach((type) => input.addEventListener(type, () => {
  const name = ruleAt(editor.value, input.selectionStart);
  if (!name || name === located) return;
  located = name;
  markRule(name);
  document.querySelector("#graph iframe")?.contentWindow.postMessage(selectMessage(name), "*");
}));
window.addEventListener("message", (event) => {
  const name = locateRequest(event, resultFrames());
  if (name) return locate(name);
  const noted = rulesNoted(event, resultFrames());
  if (noted) {
    rulesNote = noted;
    return showRules();
  }
  if (asksPlan(event, resultFrames())) {
    if (!document.body.hasAttribute("data-busy")) run(SETTINGS.graph.plan_command);
    return;
  }
  const asked = frameHeight(event, resultFrames());
  if (!asked) return;
  const { frame, height } = asked;
  frame.style.height = `${height + frame.offsetHeight - frame.clientHeight}px`; // its border too
});

// The graph of the query a reply ran, in the graph tab, shown when the reply
// has no table (.graph); a query that has no graph hides that of the last one.
function showGraph({ graph, tables }) {
  const shown = tables?.length > 0;
  if (!graph) {
    if (shown) {
      $("tab-graph").hidden = true;
      rulesNote = {};
      showRules();
    }
    return;
  }
  rulesNote = {}; // the notes of the graph of the last query are not those of this one
  located = null; // nothing is selected in a new graph
  marked = [];
  markedSentence = null;
  const page = Object.assign(document.createElement("iframe"), { sandbox: "allow-scripts", srcdoc: themed(graph, theme()), title: "Graph of the query" });
  // The graph is often wider than the page: it can open in a tab of its own.
  if (graphUrl) URL.revokeObjectURL(graphUrl);
  graphUrl = URL.createObjectURL(new Blob([themed(graph, theme())], { type: "text/html" }));
  const open = Object.assign(document.createElement("a"), { href: graphUrl, target: "_blank", rel: "noopener", textContent: "Open the graph in a new tab" });
  const nodes = [Object.assign(document.createElement("p"), { className: "note" }), page];
  nodes[0].append(open);
  if (shown) {
    $("graph").replaceChildren(...nodes);
    $("tab-graph").hidden = false;
  } else show("graph", ...nodes);
  showRules();
}

// The caret goes where the log says that the query is wrong, if it is the query that ran.
function pointAtError(log) {
  if (lastRun !== editor.value.trim()) return;
  const lead = editor.value.length - editor.value.trimStart().length; // run() trims the text
  const at = errorOffset(log, lastRun);
  if (at !== null) input.setSelectionRange(at + lead, at + lead);
}

// The log of a query, under its last line, which folds it: folded when the
// query gave a table, open otherwise.
function showLog(log, fold, failed = false) {
  const last = logSummary(log.textContent);
  $("failed").hidden = !failed; // a failure says so above its log, which wraps
  $("failed-text").textContent = failed ? `Failed: ${failureHeadline(log.textContent)}` : "";
  out.classList.toggle("failed", failed);
  out.classList.toggle("quiet", Boolean(last) && !failed); // a failure's log is not folded: it says why
  if (failed && !log.textContent.trim().includes("\n")) return out.replaceChildren(); // one line: it is the one above
  if (!last || failed) return out.replaceChildren(log);
  const details = Object.assign(document.createElement("details"), { open: !fold });
  details.append(Object.assign(document.createElement("summary"), { textContent: last }), log);
  out.replaceChildren(details);
}

// The query that goes on from a result takes the place of what is in the box, the caret at its end.
// Whether the engine has the peaks the studies report, from which a result of studies is mapped.
const hasPeaks = () => guide.predicates.some((predicate) => predicate.name === "peak_reported");
const pmc = new PmcLookup(); // the PubMed Central records of the studies shown, from Europe PMC
let lastRun = ""; // what was last submitted
let lastEndpoint = null; // the load of the endpoint form it was, if one
// The guide the page opened for a first visit, to close at the first run so
// that the result is not pushed below it; one opened by hand stays open.
let guideForStart = false;
const session = new Session();
let replaying = null; // the statements being run again, silently, and how many failed
let rerun = null; // what runs again once the rules of a session the server ended are back
function goOn(text) {
  putQuery(text);
  hideSummary();
  input.focus();
  input.setSelectionRange(editor.value.length, editor.value.length);
  input.scrollIntoView({ block: "nearest", behavior: "smooth" }); // on a phone the box is above the result
  setStatus("The query is in the box: Run runs it.");
}

// Run again, one after the other, the statements that give back a session's rules.
// The files uploaded in this tab (.load NAME), by name: a session started
// anew has none, so they are sent again before its statements are restored.
const uploads = new Map();
const decodings = new Map(); // the answer of the upload of each image that can be decoded
let uploaded = null; // resolves on the worker's answer to an upload

function sendUpload(name, bytes) {
  return new Promise((resolve) => {
    uploaded = (answer) => { // an image that can be decoded keeps what its Decode button offers
      if (answer.query) decodings.set(name, answer); else decodings.delete(name);
      resolve(answer);
    };
    worker.postMessage({ type: "upload", name, bytes: bytes.slice() });
  });
}

async function replay({ entries, box, then }, { clear = false } = {}) {
  replaying = { queue: replayTexts(entries, { clear }), total: 0, failed: 0, box, then };
  replaying.total = replaying.queue.length;
  setBusy(true);
  for (const [name, bytes] of uploads) {
    setStatus(`Uploading ${name} again…`, "busy");
    await sendUpload(name, bytes);
  }
  replayNext();
}

function replayNext() {
  const text = replaying.queue.shift();
  if (text === undefined) {
    const { failed, box, then } = replaying;
    replaying = null;
    editor.refresh();
    if (box) editor.value = box;
    setStatus(failed ? `Ready. ${failed} statement${failed === 1 ? "" : "s"} of the session did not run again.` : "Ready: the rules of the session are back.");
    setBusy(false);
    if (then) run((rerun = then)); // what the session's end interrupted
    return;
  }
  setStatus(`Restoring the rules of the session (${replaying.total - replaying.queue.length} of ${replaying.total})…`, "busy");
  worker.postMessage({ text });
}

function replayStep(data) {
  if (data.failed) replaying.failed += 1;
  replayNext();
}

// A run of the page's own (Remove, Undo), *quiet*: its reply changes the
// uploads and says what it did in their panel, not the output nor the
// results being read; ``before`` and ``after`` take the reply.
let quietRun = null;
// What runs once the statement running replies (whenReady), given the reply.
let afterReply = null;
function whenReady(action) {
  if ($("run").disabled) afterReply = action;
  else action();
}
function replied(data) {
  const next = afterReply;
  afterReply = null;
  next?.(data);
}
// *endpoint* is the endpoint form's load this statement makes: kept in its history if the statement succeeds.
function run(text, { remember = false, quiet = null, keepOffer = false, endpoint = null } = {}) {
  text = text.trim();
  if (!text) return setStatus("Type a query first, or pick an example below.", "warn");
  if (quiet) {
    quietRun = quiet;
    setBusy(true);
    setStatus("Running…", "busy");
    worker.postMessage({ text });
    return;
  }
  setUploadsStatus(""); // what was undoable is so no longer
  if (!keepOffer && $("decode-offer-back") && !$("decode-offer-back").hidden) closeDecodingOffer();
  if (remember) {
    history.add(text);
    showHistory();
  }
  setBusy(true);
  $("stop").hidden = false;
  $("failed").hidden = true;
  lastRun = text;
  if (rerun === null) lastEndpoint = endpoint; // the run again of an ended session is the same load
  if (guideForStart) guideForStart = $("guide").open = false;
  setStatus("Running…", "busy");
  if (isDescribe(text)) $("explain").textContent = SETTINGS.summary.describing;
  if (!keepsSummary(text)) {
    hideSummary();
    showNoAnswer(null); // a query of one's own: the notice is of the past
  }
  hideRating();
  worker.postMessage({ text });
}

// The shortcuts say ⌘ on Apple's systems, where it is the key that asks and runs.
if (/mac|iphone|ipad/i.test(navigator.userAgentData?.platform ?? navigator.platform)) {
  for (const key of document.querySelectorAll("kbd.mod")) key.textContent = "⌘";
}

// The theme: light, dark or the computer's, which the page's head applied.
const THEME = "neurolang-repl-theme";
const system = matchMedia("(prefers-color-scheme: light)");
const themeButtons = [...document.querySelectorAll("#theme button")];
function applyTheme(choice) {
  const light = choice === "light" || (choice === "system" && system.matches);
  document.documentElement.dataset.theme = light ? "light" : "dark";
  document.documentElement.dataset.themeChoice = choice;
  themeButtons.forEach((button) => button.setAttribute("aria-pressed", button.dataset.theme === choice));
  for (const frame of resultFrames()) frame.contentWindow?.postMessage(themeMessage(theme()), "*");
}
const chosen = () => store("localStorage")?.getItem(THEME) || "system";
for (const button of themeButtons) {
  button.addEventListener("click", () => {
    store("localStorage")?.setItem(THEME, button.dataset.theme);
    applyTheme(button.dataset.theme);
  });
}
system.addEventListener("change", () => applyTheme(chosen()));
applyTheme(chosen());

// The question box is narrow on a phone: its example is left out there.
const DEFAULT_ASK = question.placeholder;
let askPlaceholder = DEFAULT_ASK;
const narrow = matchMedia("(max-width: 40rem)");
// The panes of the page side by side (index.html), or one under the other.
const stacked = matchMedia("(max-width: 71.99rem)");
const placeAsk = () => (question.placeholder = narrow.matches ? "Ask in English…" : askPlaceholder);
narrow.addEventListener("change", placeAsk);
placeAsk();

const version = $("version");
$("code").addEventListener("submit", (event) => {
  event.preventDefault();
  run(input.value, { remember: true });
});
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    run(input.value, { remember: true });
  } else if (event.altKey && event.shiftKey && event.code === "KeyF") {
    event.preventDefault();
    formatQuery();
  }
});
// A dot-command is a line: the lines of the question are joined.
const ask = (options = "") => {
  const text = question.value.trim().replace(/\s*\n\s*/g, " ");
  if (!text) return;
  if (!assistantReady && !$("key").hidden) return openKey(); // without an assistant, Ask goes to the key
  run(`.ask ${options}${text}`);
};
// Refine changes the last query, with what happened to it, for the question.
$("refine-run").addEventListener("click", () => ask("--refine "));
$("ask").addEventListener("submit", (event) => {
  event.preventDefault();
  ask();
});
// The example question is selected when the box is entered: typing
// replaces it, Ask asks it.
question.addEventListener("focus", () => {
  if (suggested && question.value === suggested) question.select();
});
question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    ask();
  }
});
$("share").addEventListener("click", async (event) => {
  const url = `${location.origin}${location.pathname}${location.search}#${encodeShare(editor.value)}`;
  window.history.replaceState(null, "", url);
  if (await copied(url, "Copy this link")) {
    event.target.textContent = "Copied";
    setTimeout(() => { event.target.textContent = "Copy link"; }, 1200);
  }
});
// Put *text* on the clipboard; without one (e.g. at an unsecured address) a
// dialog, titled *title*, offers it to copy.
async function copied(text, title) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    window.prompt(title, text);
    return false;
  }
}
// The copy buttons of the boxes, which work while a box waits for a reply.
for (const [id, box] of [["copy-query", input], ["copy-question", question]]) {
  const button = $(id);
  const label = button.title;
  button.addEventListener("click", async () => {
    if (!box.value || !(await copied(box.value, label))) return;
    button.classList.add("copied");
    button.title = button.ariaLabel = "Copied";
    setTimeout(() => {
      button.classList.remove("copied");
      button.title = button.ariaLabel = label;
    }, 1200);
  });
}
function openKey() {
  $("llm-details").open = true;
  llmForm.elements.key.focus();
}
$("key").addEventListener("click", () => {
  const details = $("llm-details");
  if (details.open) details.open = false;
  else openKey();
});
$("view").addEventListener("click", () => {
  if ($("view").getAttribute("aria-disabled") !== "true") run(".view");
});
$("format").addEventListener("click", () => {
  formatQuery();
  $("format").closest("details").open = false;
});
$("explain").addEventListener("click", () => {
  const text = editor.value.trim();
  run(text ? `${SETTINGS.summary.describe_command}\n${text}` : SETTINGS.summary.describe_command);
});
// A menu (Docs, More, the Download of a table) closes with Escape, which gives the focus back to its
// button, and with a click anywhere else.
const openMenus = () => document.querySelectorAll("details.nav-menu[open], details.menu[open], details.rt-menu[open]");
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  for (const menu of openMenus()) {
    if (menu.contains(document.activeElement)) menu.querySelector("summary").focus();
    menu.open = false;
  }
});
document.addEventListener("click", (event) => {
  for (const menu of openMenus()) if (!menu.contains(event.target)) menu.open = false;
});
history_.addEventListener("change", () => {
  if (history_.value) {
    editor.value = history_.value;
    hideSummary();
  }
  history_.value = "";
  input.focus();
});
for (const tab of TABS) $(`tab-${tab}`).addEventListener("click", () => openTab(tab));
$("tabs").addEventListener("keydown", (event) => {
  const shown = TABS.filter((tab) => !$(`tab-${tab}`).hidden);
  const next = tabAfter(shown, document.activeElement.id.replace("tab-", ""), event.key);
  if (!next) return;
  event.preventDefault();
  $(`tab-${next}`).focus(); // a greyed tab takes the focus, openTab does not select it
  openTab(next);
});
$("retry").addEventListener("click", start);
llmForm.elements.provider.addEventListener("change", showProvider);
llmForm.addEventListener("submit", (event) => {
  event.preventDefault();
  llmSettings.save(choices());
  useKey();
  $("llm-details").open = false;
});
$("llm-forget").addEventListener("click", () => {
  llmSettings.forget();
  Object.assign(llmForm.elements.key, { value: "" });
  llmForm.elements.remember.checked = false;
  worker.postMessage({ type: "llm", key: "" });
  pageKey = false;
  assistantReady = false;
  if (suggested && question.value === suggested) question.value = "";
  suggested = "";
  Object.assign($("ask-run"), { title: "Add an API key to use the assistant" }).classList.add("ghost");
  $("llm-error").hidden = true;
  $("llm-summary").textContent = "bring your own API key";
  $("key").textContent = "API key";
  $("ask-note").hidden = false;
  $("explain").hidden = true;
  $("refine-run").hidden = true;
});
$("restart").addEventListener("click", () => {
  uploads.clear(); decodings.clear(); // a fresh session: without the rules, nor the files uploaded
  closeDecodingOffer();
  showUploads(null);
  start();
});
// The next user of this browser does not have this one's key.
$("logout").addEventListener("click", () => llmSettings.forget());
$("stop").addEventListener("click", () => {
  const entries = session.entries.map((entry) => ({ ...entry }));
  worker.terminate();
  setStatus("Stopped. The engine restarts, with the rules of the session (its data are kept by the browser)…", "busy");
  start({ restore: { entries, box: editor.value } });
});
$("session-save").addEventListener("click", () => {
  saveFile({ name: "neurolang-session.json", mime: "application/json", bytes: session.serialise(editor.value) });
});
$("upload").addEventListener("click", () => $("upload-file").click());
$("upload-file").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  event.target.value = "";
  if (file) uploadBytes(file.name, new Uint8Array(await file.arrayBuffer()));
});
// Upload the file *name* of the bytes *bytes* to the session, and run the
// statement loading it.
async function uploadBytes(name, bytes, endpoint = null) {
  setBusy(true);
  setStatus(`Uploading ${name}…`, "busy");
  const answer = await sendUpload(name, bytes);
  if (answer.error) {
    setBusy(false);
    return setStatus(`${name} was not uploaded: ${answer.error}`, "error");
  }
  uploads.set(answer.name, bytes);
  run(withDescription(answer.statement, endpoint?.description ?? ""), { remember: true, endpoint });
  // An image comes with the query decoding it: the visitor is asked
  // whether it goes in the box, where it replaces what they wrote.
  if (answer.query || answer.index) offerDecoding(answer.name, answer.query, answer.kind, answer.threshold, answer.cortex_query, answer.relation, answer.radius, answer.index);
  $("uploaded").open = true; // the file is listed, with its buttons
}

// The triples of a SPARQL endpoint: the page asks it, as the server fetches
// no address (neurolang.confine), and uploads them as an ontology file.
const endpointForm = $("endpoint-form");
let endpointAsk = null; // the AbortController of the question being asked
const showEndpointForm = (shown) => {
  endpointForm.hidden = !shown;
  $("endpoint").setAttribute("aria-expanded", String(shown));
  if (shown) $("endpoint-url").focus();
  else $("endpoint").focus();
};
$("endpoint").addEventListener("click", () => showEndpointForm(endpointForm.hidden));
$("endpoint-cancel").addEventListener("click", () => {
  endpointAsk?.abort();
  showEndpointForm(false);
});
endpointForm.addEventListener("keydown", (event) => {
  if (event.key === "Escape") $("endpoint-cancel").click();
});
$("endpoint-live").addEventListener("change", (event) => {
  const live = event.target.checked;
  $("endpoint-name").disabled = live; // a live load uploads no file
  $("endpoint-query").required = live; // a live load has no default query
  // nor a copy to limit: the server's max_rows caps the rows of its relations
  $("endpoint-records").disabled = live;
  $("endpoint-records").parentElement.hidden = live;
});
// The recent endpoints: one chosen refills the form, for its Load button.
const ENDPOINT_FIELDS = ["url", "query", "name", "records", "description"];
const recentEndpoints = $("endpoint-recent-menu");
function showEndpoints() {
  const entries = endpointHistory.newest();
  recentEndpoints.replaceChildren(recentEndpoints.options[0], ...entries.map((entry, index) => new Option(endpointLabel(entry), index)));
  $("endpoint-recent").hidden = !entries.length;
  $("endpoint-forget").disabled = true;
}
// Fill the form with *entry*, a recent endpoint or a preset (which has no file name nor records).
function fillEndpointForm(entry) {
  for (const field of ENDPOINT_FIELDS) $(`endpoint-${field}`).value = entry[field] ?? "";
  $("endpoint-query").value ||= SETTINGS.sparql.default_query; // an entry kept before the box showed it
  $("endpoint-records").value ||= SETTINGS.sparql.records; // a live entry keeps none
  $("endpoint-live").checked = entry.live && !$("endpoint-live").parentElement.hidden; // a page that asks no live has the box hidden
  $("endpoint-live").dispatchEvent(new Event("change"));
}
recentEndpoints.addEventListener("change", () => {
  $("endpoint-forget").disabled = !recentEndpoints.value;
  const entry = endpointHistory.newest()[recentEndpoints.value];
  if (entry) fillEndpointForm(entry);
});
// The presets: those of the server's list (the admin console's, in bundle.json) if it gives one, else those of settings.yaml.
// One chosen fills the form the same way.
let presets = [];
const presetMenu = $("endpoint-preset-menu");
function offerPresets() {
  presets = bundle.presets ?? Object.values(SETTINGS.sparql.presets);
  presetMenu.replaceChildren(presetMenu.options[0], ...presets.map((preset, index) => new Option(preset.label, index)));
  presetMenu.parentElement.hidden = !presets.length;
}
presetMenu.addEventListener("change", () => {
  if (presetMenu.value) fillEndpointForm(presets[presetMenu.value]);
});
$("endpoint-forget").addEventListener("click", () => {
  endpointHistory.forget(endpointHistory.newest()[recentEndpoints.value]);
  showEndpoints();
  (endpointHistory.entries.length ? recentEndpoints : $("endpoint-url")).focus();
});
showEndpoints();
endpointForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (document.body.hasAttribute("data-busy")) return;
  const [url, query, stem, records, description] = ENDPOINT_FIELDS.map((field) => $(`endpoint-${field}`).value.trim());
  const loaded = { url, query, name: stem, records, description, live: $("endpoint-live").checked };
  if (loaded.live) {
    try {
      const command = liveCommand(url, query, description);
      showEndpointForm(false);
      run(command, { remember: true, endpoint: loaded });
    } catch (error) {
      setStatus(`${url} gave no triples: ${error.message}`, "error");
    }
    return;
  }
  const asked = limitedQuery(query || SETTINGS.sparql.default_query, Number(records));
  setBusy(true);
  setStatus(`Asking ${url}…`, "busy");
  endpointAsk = new AbortController();
  try {
    const { bytes, extension } = await constructTriples(url, asked, endpointAsk.signal);
    const name = endpointFileName(url, extension, asked, stem);
    if (uploads.has(name)) throw new Error(`${name} is already uploaded: give another file name, or remove it first`);
    showEndpointForm(false);
    await uploadBytes(name, bytes, loaded);
  } catch (error) {
    setBusy(false);
    setStatus(`${url} gave no triples: ${error.message}`, "error");
  } finally {
    endpointAsk = null;
  }
});

// The offer to put the query decoding an uploaded image in the box, and,
// once taken, to bring back the query it replaced, until the next run. A
// map of values is decoded as z-scores or as a mask from its threshold:
// it is loaded again so (.image --zscore or --mask); a tractogram is
// decoded on the voxels near the ends of its streamlines. Only the cortex
// takes the query choosing the voxel in the cortex (--cortex).
let decodingQuery = "";
let cortexQuery = "";
let replacedQuery = "";
let decodedMap = ""; // the map of values to load again, decoded so
let decodedRelation = ""; // the relation it is loaded as
function offerDecoding(name, query, kind, threshold = 3.1, cortex = "", relation = "image", radius = 3, index = "") {
  decodingQuery = query;
  decodedRelation = relation;
  cortexQuery = cortex;
  $("decode-offer-cortex").checked = false;
  $("decode-offer-cortex-label").hidden = !cortex;
  decodedMap = kind === "map" ? name : "";
  const what = kind === "map"
    ? `${name} is uploaded, a map of values. A query can decode it, ranking the concepts of the Cognitive Atlas by how much more often their studies hit the image, a comment explaining each line. As z-scores, each voxel weighs the probability that it is active; as a mask, its voxels from ${threshold} weigh the same.`
    : kind === "tractogram"
    ? `${name} is uploaded, a tractogram. A query can decode the voxels within ${radius} mm of the ends of its streamlines: it ranks the concepts of the Cognitive Atlas by how much more often their studies hit them, a comment explaining each line.`
    : `${name} is uploaded. A query can decode it: it ranks the concepts of the Cognitive Atlas by how much more often their studies hit the image, a comment explaining each line.`;
  const where = cortex ? " Only the cortex decodes the voxels of the image in the cortex alone." : "";
  const indexed = index ? " Index, on its row of the uploaded files, puts its streamlines in place of the engine's tractogram, for the rules of the bundles (uf(x, \"left\")…) to select them." : "";
  $("decode-offer-text").textContent = (query ? what + where + (editor.value.trim() ? " It replaces the query in the box." : "") : `${name} is uploaded, a tractogram.`) + indexed;
  $("decode-offer-yes").textContent = kind === "map" ? "Decode as z-scores" : "Run the decoding query";
  $("decode-offer-mask").textContent = `Decode as a mask (from ${threshold})`;
  $("decode-offer-mask").hidden = kind !== "map";
  $("decode-offer-yes").hidden = !query;
  $("decode-offer-no").hidden = false;
  $("decode-offer-back").hidden = true;
  $("decode-offer").hidden = false;
}
function closeDecodingOffer() {
  $("decode-offer").hidden = true;
  decodingQuery = cortexQuery = replacedQuery = decodedMap = "";
}
// Index the uploaded tractogram *name* in place of the engine's (the
// statements of its row), and say how its streamlines are queried.
function indexTractogram(name, statements, engine = false) {
  const ident = /index_tracts\("([^"]+)"/.exec(statements)?.[1] ?? name;
  whenReady(() => run(statements, { remember: true, keepOffer: true }));
  setUploadsStatus(engine
    ? `The engine's tractogram ${ident} is indexed again: the rules of the bundles select its streamlines.`
    : `${name} is indexed as the tractogram ${ident}, in place of the one indexed before: the rules of the bundles select its streamlines, e.g. ans(x) :- uf(x, "left"), and .view draws them.`);
}
// Put the decoding query in the box and run it, a map loaded again as
// *flag* says first; once the statement running (the upload's .image)
// has replied.
function insertDecoding(flag) {
  const cortex = cortexQuery && $("decode-offer-cortex").checked;
  const query = cortex ? cortexQuery : decodingQuery;
  const reload = decodedMap && `.image '${decodedMap}' --name ${decodedRelation} ${flag}${cortex ? " --cortex" : ""}`;
  const decode = () => run(query, { remember: true, keepOffer: true });
  whenReady(() => {
    if (!reload) return decode();
    afterReply = (data) => data.failed || decode();
    run(reload, { remember: true, keepOffer: true });
  });
  replacedQuery = editor.value;
  putQuery(query);
  if (!replacedQuery.trim()) {
    closeDecodingOffer();
  } else {
    $("decode-offer-text").textContent = "The decoding query is in the box, in place of the query that was there, and runs.";
    $("decode-offer-yes").hidden = $("decode-offer-mask").hidden = $("decode-offer-no").hidden = true;
    $("decode-offer-cortex-label").hidden = true;
    $("decode-offer-back").hidden = false;
  }
  input.focus();
}
$("decode-offer-yes").addEventListener("click", () => insertDecoding("--zscore"));
$("decode-offer-mask").addEventListener("click", () => insertDecoding("--mask"));
$("decode-offer-no").addEventListener("click", closeDecodingOffer);
$("decode-offer-back").addEventListener("click", () => {
  editor.value = replacedQuery;
  closeDecodingOffer();
  input.focus();
});
$("session-open").addEventListener("click", () => $("session-file").click());
$("session-file").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  event.target.value = "";
  if (!file) return;
  try {
    const opened = parseSession(await file.text());
    session.replace(opened.entries);
    replay(opened, { clear: true });
  } catch (error) {
    out.classList.remove("quiet");
    out.replaceChildren(Object.assign(document.createElement("pre"), { textContent: error.message }));
  }
});
version.addEventListener("submit", (event) => {
  event.preventDefault();
  const params = new URLSearchParams();
  const { repo, ref } = Object.fromEntries(new FormData(version));
  const engine = new URLSearchParams(location.search).get("engine");
  if (engine) params.set("engine", engine);
  if (ref.trim()) {
    params.set("ref", ref.trim());
    if (repo.trim() !== DEFAULT_REPO) params.set("repo", repo.trim());
  }
  window.history.replaceState(null, "", params.size ? `?${params}` : location.pathname);
  start();
});
engineSelect.addEventListener("change", () => {
  const params = withEngine(new URLSearchParams(location.search), engineSelect.value, bundle);
  window.history.replaceState(null, "", params.size ? `?${params}` : location.pathname);
  start();
});
showHistory();
showAsked();
loadEngines().then(() => start());
