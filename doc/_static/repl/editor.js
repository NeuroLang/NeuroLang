// The code box with syntax colouring: the textarea is transparent, over a
// <pre> showing the same text coloured (highlight.js). Both have the same
// font, padding and wrapping; the box grows with its text, so that they never
// scroll apart.
import { SETTINGS } from "./settings.js";
import { highlightNodes } from "./highlight.js";

const MAX_HEIGHT = SETTINGS.editor.max_height_px; // beyond it the box scrolls, and the colours follow

const MARK = "located-rule"; // styled by ::highlight() in index.html

export class Editor {
  constructor(textarea, mirror) {
    this.textarea = textarea;
    this.mirror = mirror;
    textarea.addEventListener("input", () => this.refresh());
    textarea.addEventListener("scroll", () => this.follow());
    new ResizeObserver(() => this.fit()).observe(textarea);
    // The pointer is over the textarea, which is over the coloured text: the
    // predicate it is on is found by the boxes of the coloured text.
    this.hover = () => {};
    this.changed = () => {}; // called with the text, once coloured
    textarea.addEventListener("mousemove", (event) => this.hover(this.predicateAt(event.clientX, event.clientY)));
    textarea.addEventListener("mouseleave", () => this.hover(null));
  }

  // The {name, rect} of the predicate under the point (x, y) of the window, or null.
  predicateAt(x, y) {
    for (const span of this.mirror.querySelectorAll(".tk-predicate")) {
      for (const rect of span.getClientRects()) {
        if (x >= rect.left && x <= rect.right && y >= rect.top && y <= rect.bottom) return { name: span.textContent, rect };
      }
    }
    return null;
  }

  get value() {
    return this.textarea.value;
  }

  // Put *text* in the box, as the visitor's typing would.
  set value(text) {
    this.textarea.value = text;
    this.refresh();
  }

  // Put *text* where the caret is, replacing what is selected, and keep the focus.
  insert(text) {
    const { textarea } = this;
    textarea.setRangeText(text, textarea.selectionStart, textarea.selectionEnd, "end");
    textarea.focus();
    this.refresh();
  }

  // Marks *span*, {start, end} of the text, in the coloured text, and scrolls to
  // it: the selection of a textarea without the focus is not painted. null: none.
  mark(span) {
    globalThis.CSS?.highlights?.delete(MARK);
    if (!span || !globalThis.CSS?.highlights) return;
    const walker = document.createTreeWalker(this.mirror, NodeFilter.SHOW_TEXT);
    const range = document.createRange();
    let at = 0;
    let started = false;
    for (let node = walker.nextNode(); node; at += node.length, node = walker.nextNode()) {
      if (!started && span.start < at + node.length) {
        range.setStart(node, span.start - at);
        started = true;
      }
      if (started && span.end <= at + node.length) {
        range.setEnd(node, span.end - at);
        CSS.highlights.set(MARK, new Highlight(range));
        const box = this.mirror.getBoundingClientRect();
        const found = range.getBoundingClientRect();
        if (found.top < box.top || found.bottom > box.bottom) {
          this.textarea.scrollTop += found.top - box.top;
          this.follow();
        }
        return;
      }
    }
  }

  // Colour the text again, e.g. after a change of language, and fit the box to it.
  refresh() {
    const text = this.textarea.value;
    this.mark(null); // its text is replaced
    // A last empty line has no height in a <pre>: a space gives it one.
    this.mirror.replaceChildren(...highlightNodes(text), text.endsWith("\n") ? " " : "");
    this.fit();
    this.changed(text);
  }

  fit() {
    const { textarea } = this;
    textarea.style.height = "auto";
    textarea.style.height = `${Math.min(textarea.scrollHeight + 2, MAX_HEIGHT)}px`;
    this.follow();
  }

  follow() {
    this.mirror.scrollTop = this.textarea.scrollTop;
  }

  // How many characters a line of the box holds (60 while it is not shown).
  columns() {
    const { textarea } = this;
    const style = getComputedStyle(textarea);
    const context = (this.canvas ??= document.createElement("canvas")).getContext("2d");
    context.font = `${style.fontSize} ${style.fontFamily}`;
    const room = textarea.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    const width = context.measureText("0").width;
    return room > 0 && width > 0 ? Math.max(20, Math.floor(room / width) - 1) : 60;
  }
}
