"""stored_items.json: the stored programs that read only the eight tables of the altered databases.

NeuroLang now separates the parts of its bracket predicates with // alone: the stored programs that wrote | after the
counted or summed term are rewritten by ``current``, which also puts a bare disjunction in the brackets in parentheses,
as the language now asks, and changes nothing else.
"""
import collections
import json
import re
from pathlib import Path

H = Path(__file__).resolve().parent
COUNTED = re.compile(r"((?:PROB\[\s*COUNT\([^()]*\)\s*[<>=!]+\s*\d+)|(?:EXPECT\[\s*(?:COUNT\([^()]*\)|[\w.]+)))\s*\|")


def split(text, sep):
    """*text* cut at the separators that are outside of every bracket and quote."""
    parts, depth, quote, last, i = [], 0, None, 0, 0
    while i < len(text):
        c = text[i]
        if quote:
            quote = None if c == quote else quote
        elif c in "'\"":
            quote = c
        elif c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
        elif depth == 0 and text.startswith(sep, i):
            parts.append(text[last:i])
            last = i = i + len(sep)
            continue
        i += 1
    return parts + [text[last:]]


def parenthesised(text):
    out, pos = "", 0
    for m in re.finditer(r"\b(?:PROB|EXPECT)\[", text):
        if m.end() < pos:
            continue
        depth, end = 1, m.end()
        while depth:
            depth += {"[": 1, "]": -1}.get(text[end], 0)
            end += 1
        inner = "//".join(f"({p.strip()})" if len(split(p, "|")) > 1 else p for p in split(text[m.end():end - 1], "//"))
        out += text[pos:m.end()] + inner + "]"
        pos = end
    return out + text[pos:]


def current(text):
    return parenthesised(COUNTED.sub(r"\1 //", text))


items = [{"key": f"{o['id']}|{a}|{j}", "lang": a, "text": current(p["text"]) if a == "neurolang" else p["text"]}
         for o in json.load(open(H / "candidates.json")) for a, ps in o["programs"].items()
         for j, p in enumerate(ps) if not p["wide"]]
if __name__ == "__main__":
    json.dump(items, open(H / "stored_items.json", "w"), indent=0)
    print(collections.Counter(i["lang"] for i in items))
