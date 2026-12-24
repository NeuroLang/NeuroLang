// The pages shown in frames of the results (the brain viewer, the graph of a
// query) are sandboxed: they cannot read the theme of this page, nor can this
// page read how tall they are. They are told the theme, in their html tag when
// they are made and in a message when it changes, and say their height in a
// message (see static/frame_hooks.js), which the frame is made as tall as.

const THEMES = ["light", "dark"];
const MOST = 20000; // the tallest a page may ask its frame to be, in pixels

const theme = (name) => (THEMES.includes(name) ? name : "dark");

// The HTML *page* with the theme *name* on its html tag.
export function themed(page, name) {
  return page.replace(/<html(\s[^>]*)?>/i, (tag, attributes = "") => {
    const others = attributes.replace(/\sdata-theme="[^"]*"/, "");
    return `<html${others} data-theme="${theme(name)}">`;
  });
}

// What a frame is sent when the theme changes.
export const themeMessage = (name) => ({ type: "neurolang-theme", theme: theme(name) });

// The frame of *frames* a message *event* of its page asks to be made as tall
// as it says, and that height; null for any other message, and for a page
// with no height, that of a page in a tab that is not shown.
export function frameHeight(event, frames) {
  const data = event.data;
  if (data?.type !== "neurolang-height") return null;
  const frame = frames.find((candidate) => candidate.contentWindow === event.source);
  const height = typeof data.height === "number" ? data.height : NaN;
  if (!frame || !Number.isFinite(height) || height <= 0 || height > MOST) return null;
  return { frame, height: Math.ceil(height) };
}

// Whether a message *event* is the button of the graph of a query, in one of the graph's *frames*, asking
// the page for the plan of the query, how it was evaluated.
export function asksPlan(event, frames) {
  return event.data?.type === "neurolang-plan" && frames.some((frame) => frame.contentWindow === event.source);
}

// The predicate a message *event* of one of the *frames* (the graph of a query) asks to find in the code
// box, one the page selected, or "" when it selected none; null for any other message.
export function locateRequest(event, frames) {
  const data = event.data;
  const asked = data?.type === "neurolang-locate" && typeof data.predicate === "string";
  return asked && frames.some((frame) => frame.contentWindow === event.source) ? data.predicate : null;
}

// What the page of the graph says of its rules, a message *event* of one of the *frames*:
// { predicate: note }, the notes it makes of how each rule combines its atoms; null for any other message.
export function rulesNoted(event, frames) {
  const notes = event.data?.type === "neurolang-notes" ? event.data.notes : null;
  const fromFrame = frames.some((frame) => frame.contentWindow === event.source);
  return fromFrame && notes && typeof notes === "object" ? notes : null;
}

// What a frame is sent to select the node of the predicate *name*, the one the caret of the code box is in,
// or, given a list of names, all their nodes.
export const selectMessage = (name) => (Array.isArray(name) ? { type: "neurolang-select", ids: name } : { type: "neurolang-select", id: name });

// The frame of *frames* a message *event* of its page asks to be scrolled to,
// and how far down the page that is; null for any other message.
export function shownPlace(event, frames) {
  if (event.data?.type !== "neurolang-show" || !Number.isFinite(event.data.top)) return null;
  const frame = frames.find((candidate) => candidate.contentWindow === event.source);
  return frame ? { frame, top: Math.max(0, event.data.top) } : null;
}
