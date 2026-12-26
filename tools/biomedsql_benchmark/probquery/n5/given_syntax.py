"""Amendment 26: a text with the forms of the earlier amendments, in the syntax where // always means "given".

    PROB[COUNT(x) >= k // a // b]  ->  PROB[COUNT(x; a) >= k // b]
    EXPECT[f // a // b]            ->  EXPECT[f; a // b]          (EXPECT_NORM alike)
    EXPECT[COUNT(x) // a // b]     ->  EXPECT[COUNT(x; a) // b]

A text already in the new forms is left as it is.
"""
import re

OPEN = re.compile(r"\b(PROB|EXPECT_NORM|EXPECT)\[")
CMP = r"(?:>=|<=|==|!=|<|>|θ)"
COUNTED = re.compile(rf"^(\s*)COUNT\(([^();]*)\)(\s*{CMP}\s*\S+)\s*$", re.S)
SWAPPED = re.compile(rf"^(\s*\S+\s*{CMP}\s*)COUNT\(([^();]*)\)\s*$", re.S)
ALONE = re.compile(r"^(\s*)COUNT\(([^();]*)\)\s*$", re.S)


def split(text, sep):
    """*text* cut at each *sep* outside of parentheses and brackets."""
    parts, depth, last, i = [], 0, 0, 0
    while i < len(text):
        if text[i] in "([":
            depth += 1
        elif text[i] in ")]":
            depth -= 1
        elif depth == 0 and text.startswith(sep, i):
            parts.append(text[last:i])
            i = last = i + len(sep)
            continue
        i += 1
    return parts + [text[last:]]


def with_event(parts):
    """*parts* after moving the event, the second one, into the count of the first."""
    m, event = COUNTED.match(parts[0]), parts[1].strip() if len(parts) > 1 else None
    if m and event:
        return [f"{m[1]}COUNT({m[2]}; {event}){m[3]} "] + parts[2:]
    m = SWAPPED.match(parts[0])
    if m and event:
        return [f"{m[1]}COUNT({m[2]}; {event}) "] + parts[2:]
    return parts


def inside(construct, text):
    parts = split(text, "//")
    if construct == "PROB":
        parts = with_event(parts)
        parts = parts[:1] + (with_event(parts[1:]) if len(parts) > 1 else [])
    elif len(parts) > 1 and len(split(parts[0], ";")) == 1:
        m = ALONE.match(parts[0])
        if m:
            parts = [f"{m[1]}COUNT({m[2]}; {parts[1].strip()}) "] + parts[2:]
        elif not re.match(r"\s*COUNT\(", parts[0]):
            parts = [parts[0].rstrip() + ";" + parts[1]] + parts[2:]
    return "//".join(parts).rstrip()


def given(text):
    out, i = "", 0
    while m := OPEN.search(text, i):
        depth, j = 1, m.end()
        while j < len(text) and depth:
            depth += {"[": 1, "]": -1}.get(text[j], 0)
            j += 1
        out += text[i:m.end()] + inside(m[1], given(text[m.end():j - 1])) + "]"
        i = j
    return out + text[i:]


def test():
    for old, new in (
        ("PROB[COUNT(x) >= 2 // a(x) // b(y)] = p", "PROB[COUNT(x; a(x)) >= 2 // b(y)] = p"),
        ("PROB[COUNT(x) >= 2 // a(x)] = p", "PROB[COUNT(x; a(x)) >= 2] = p"),
        ("PROB[2 <= COUNT(x) // exists(y; a(x, y))] = p", "PROB[2 <= COUNT(x; exists(y; a(x, y)))] = p"),
        ("PROB[COUNT(x) >= 2 // a(x) // COUNT(x) >= 1 // a(x)]", "PROB[COUNT(x; a(x)) >= 2 // COUNT(x; a(x)) >= 1]"),
        ("EXPECT[f // a(x) // b(y)] = e", "EXPECT[f; a(x) // b(y)] = e"),
        ("EXPECT[COUNT(x) // a(x, y) // b(y)] = e", "EXPECT[COUNT(x; a(x, y)) // b(y)] = e"),
        ("PROB[a(x) // b(y)] = p", "PROB[a(x) // b(y)] = p"),
    ):
        assert given(old) == new, (given(old), new)
        assert given(new) == new, (given(new), new)


if __name__ == "__main__":
    test()
    print("given_syntax: ok")
