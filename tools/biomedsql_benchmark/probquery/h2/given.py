"""NeuroLang programs with one meaning of ``//``: "given". A mechanical rewrite of the older forms, which changes nothing else.

    PROB[COUNT(x) >= k // a // c]  ->  PROB[COUNT(x; a) >= k // c]
    EXPECT[COUNT(x) // a // c]     ->  EXPECT[COUNT(x; a) // c]
    EXPECT[f // a // c]            ->  EXPECT[f; a // c]

``build.py`` applies it to the text of every item, and the labels are runs of the rewritten text.
"""
import re

COUNT = re.compile(r"\s*COUNT\(([^();]*)\)(\s*(?:[<>=!]=|<|>)\s*\d+)?\s*$")


def closing(text, start):
    """The position of the bracket that closes the one before *start*; quoted words and IRIs are skipped."""
    depth, k = 1, start
    while True:
        skip = re.compile(r"'[^']*'|\"[^\"]*\"|<https?://[^>]*>").match(text, k)
        if skip:
            k = skip.end()
            continue
        depth += (text[k] in "[({") - (text[k] in "])}")
        if not depth:
            return k
        k += 1


def parts(text):
    """The parts of *text* between the ``//`` outside of brackets, quoted words and IRIs."""
    out, last, k = [], 0, 0
    while k < len(text):
        skip = re.compile(r"'[^']*'|\"[^\"]*\"|<https?://[^>]*>").match(text, k)
        if skip:
            k = skip.end()
        elif text[k] in "[({":
            k = closing(text, k + 1) + 1
        elif text.startswith("//", k):
            out.append(text[last:k])
            last = k = k + 2
        else:
            k += 1
    return out + [text[last:]]


def inside(keyword, body):
    p, out = parts(body), []
    if len(p) == 1 or keyword == "PROB" and not any(c and c[2] for c in map(COUNT.match, p)):
        return body
    while p:
        head = p.pop(0)
        count = COUNT.match(head)
        if count and p and bool(count[2]) == (keyword == "PROB"):
            lead = head[:len(head) - len(head.lstrip())]
            out.append(f"{lead}COUNT({count[1]}; {p.pop(0).strip()}){count[2] or ''}")
        elif keyword.startswith("EXPECT") and not out:
            out.append(f"{head.rstrip()}; {p.pop(0).strip()}")
        else:
            out.append(head.strip())
    tail = body[len(body.rstrip()):]
    return " // ".join(out) + tail


def given(text):
    out, last = [], 0
    for m in re.finditer(r"\b(PROB|EXPECT|EXPECT_NORM)\[", text):
        end = closing(text, m.end())
        out += [text[last:m.end()], inside(m[1], text[m.end():end])]
        last = end
    return "".join(out) + text[last:]
