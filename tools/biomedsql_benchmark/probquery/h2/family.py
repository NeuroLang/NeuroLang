"""Rewrite a program for another question of the same template: its constants, and nothing else, are replaced."""
import re
from urllib.parse import quote

DIS = {"AD", "PD", "PSP", "ALS", "LBD", "FTD"}


def forms(v):
    """How a constant appears in a program: quoted, or as the IRI of a MeSH heading."""
    return ["'" + v.replace("'", "''") + "'", "'" + v + "'", '"' + v + '"', "mesh/" + quote(v, safe=",") + ">"]


def transplant(text, old, new):
    """*text* with the parameters *old* replaced by *new* at once, or None if a parameter of *old* is absent."""
    table = {}
    for k in old:
        found = False
        for a, b in zip(forms(old[k]), forms(new[k])):
            if a in text:
                table[a] = b
                found = True
        if not found:
            return None
    # a comment or an alias may still name an old entity
    out = re.sub("|".join(map(re.escape, sorted(table, key=len, reverse=True))), lambda m: table[m.group()], text)
    left = [v for v in old.values() if v not in DIS and v not in new.values() and re.search(re.escape(v), out)]
    return None if left else out
