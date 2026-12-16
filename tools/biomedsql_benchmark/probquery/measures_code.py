"""Measures of the program an answer is read from (PROTOCOL.md, amendment
11): IS, the instance-specific constants it holds, and M5, the probability
rules it applies by hand; for Python also Halstead and McCabe (radon) and the
"one expression over a query" share.

    uv run --no-sync --with duckdb --with radon python measures_code.py RESULTS.jsonl [...]
    uv run --no-sync --with duckdb --with radon python measures_code.py --sample LANG N SEED FILE [...]

The program: S4, the submitted code (``final_code``); S1, the final SQL
(``final_query``, the last query that ran); S2, the final Datalog program
(``final_query``). No answer, no program: the record is left out of the
shares (they are shares of the answers given).

IS counts the literals of the program that are neither in the question nor
generic:
* a number other than 0 and 1 and the numbers of the question (its digits
  and its number words, one to twenty), not counting the digits of a
  rounding (the second argument of round/ROUND), a LIMIT, an ORDER BY or
  GROUP BY (positions) or a format specification;
* a string naming a value (in SQL and Datalog, every quoted string; in
  Python, a string compared with something, in a list, tuple, set or dict,
  or given to isin) that is not in the question (case-insensitive) and is
  not a table or column name, 'True', 'False' or ''.
SQL inside a Python program (a string or f-string holding SELECT ... FROM)
is measured as SQL and added. IS_num is the variant counting numbers only.

M5 counts, on the syntax tree (Python: ``ast``; SQL: DuckDB's
``json_serialize_sql``; Datalog: the text outside the brackets of PROB,
EXPECT and the other constructs, by regular expressions):
* complement: 1 - x (x not a number);
* product: x * y (neither a number), PRODUCT(...), prod(...), x *= y,
  EXP(SUM(LN(...)));
* power: x ** n, POWER/POW(x, n) (x not a number);
* noisy-or: a complement of a product or a power, 1 - prod(1 - p) (counted
  besides its complement and product);
* expectation sum: SUM(x)/sum(x) of a non-constant, x += y (y not a number);
* inclusion-exclusion: a + b - (an expression holding a product);
* conditioning: x / y (neither a number).
"""

import ast
import json
import re
import sys
from collections import Counter

from arms import qfile

KINDS = ("complement", "product", "power", "noisy_or", "expectation_sum",
         "inclusion_exclusion", "conditioning")
NUMBER = re.compile(r"(?<![\w.])(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?(?![\w.])")
WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen "
    "twenty".split())}
SQL_TEXT = re.compile(r"\bselect\b.*\bfrom\b", re.I | re.S)
GENERIC = {"true", "false", ""}


def _names():
    """Table and column names of the database (generic strings)."""
    from engine import columns

    names = set()
    for table, cols in columns().items():
        names.add(table.lower())
        names |= {c.lower() for c in cols}
    return names | {"prob"}


NAMES = None


def question_numbers(question):
    nums = {float(x) for x in NUMBER.findall(question)} | {0.0, 1.0}
    nums |= {float(WORDS[w]) for w in re.findall(r"[a-z]+", question.lower())
             if w in WORDS}
    return nums


class Context:
    """The question's allowed numbers and words, and the counts."""

    def __init__(self, question):
        global NAMES
        if NAMES is None:
            NAMES = _names()
        self.numbers = question_numbers(question)
        self.text = question.lower()
        self.m5 = Counter()
        self.is_num, self.is_str = [], []
        self.queries = 0

    def number(self, value):
        try:
            v = abs(float(value))
        except (TypeError, ValueError):
            return
        if v not in self.numbers:
            self.is_num.append(value)

    def string(self, value):
        s = str(value).strip().lower()
        if s in GENERIC or s in NAMES or s in self.text:
            return
        self.is_str.append(value)

    def result(self):
        return {"m5": sum(self.m5.values()), **{k: self.m5[k] for k in KINDS},
                "is": len(self.is_num) + len(self.is_str),
                "is_num": len(self.is_num), "is_values": (self.is_num
                                                          + self.is_str)[:8],
                "queries": self.queries}


# ---------------------------------------------------------------- SQL

def _sql_tree(sql):
    import duckdb

    con = duckdb.connect()
    try:
        out = json.loads(con.execute("SELECT json_serialize_sql(?)",
                                     [sql]).fetchall()[0][0])
    finally:
        con.close()
    return None if out.get("error") else out


def _args(node):
    if "arguments" in node:
        return [a["expression"] if isinstance(a, dict) and "expression" in a
                else a for a in node["arguments"]]
    return node.get("children") or []


def _const(node):
    return isinstance(node, dict) and node.get("class") == "CONSTANT"


def _literal(node):
    lit = node.get("literal") or {}
    if lit:
        return lit.get("kind", ""), lit.get("text")
    value = node.get("value") or {}
    return str((value.get("type") or {}).get("id", "")), value.get("value")


def _is_number_kind(kind):
    return any(k in kind.upper() for k in
               ("INT", "DECIMAL", "DOUBLE", "FLOAT", "NUMERIC", "HUGE"))


def _contains(node, names):
    """Whether the SQL subtree holds a function of *names*."""
    if isinstance(node, dict):
        if node.get("class") == "FUNCTION" and \
                node.get("function_name", "").lower() in names:
            return True
        return any(_contains(v, names) for v in node.values())
    if isinstance(node, list):
        return any(_contains(v, names) for v in node)
    return False


def _sql_walk(node, ctx, skip=False):
    if isinstance(node, list):
        for v in node:
            _sql_walk(v, ctx, skip)
        return
    if not isinstance(node, dict):
        return
    if node.get("type") in ("LIMIT_MODIFIER", "ORDER_MODIFIER"):
        return
    if _const(node):
        kind, text = _literal(node)
        if text is None or skip:
            return
        if _is_number_kind(kind):
            ctx.number(text)
        elif "VARCHAR" in kind.upper() or "STRING" in kind.upper():
            ctx.string(text)
        return
    if node.get("class") == "FUNCTION":
        name = node.get("function_name", "").lower()
        args = _args(node)
        if len(args) == 2:
            a, b = args
            if name == "-" and _const(a) and _literal(a)[1] in ("1", "1.0"):
                if not _const(b):
                    ctx.m5["complement"] += 1
                    if _contains(b, {"*", "product", "pow", "power", "**",
                                     "^"}):
                        ctx.m5["noisy_or"] += 1
            if name == "-" and isinstance(a, dict) and \
                    a.get("function_name") == "+" and _contains(b, {"*"}):
                ctx.m5["inclusion_exclusion"] += 1
            if name == "*" and not _const(a) and not _const(b):
                ctx.m5["product"] += 1
            if name in ("pow", "power", "**", "^") and not _const(a):
                ctx.m5["power"] += 1
            if name == "/" and not _const(a) and not _const(b):
                ctx.m5["conditioning"] += 1
        if name == "product":
            ctx.m5["product"] += 1
        if name == "exp" and _contains(args, {"sum"}) and \
                _contains(args, {"ln", "log"}):
            ctx.m5["product"] += 1
        if name in ("sum", "fsum") and args and not all(map(_const, args)):
            ctx.m5["expectation_sum"] += 1
        for i, arg in enumerate(args):
            _sql_walk(arg, ctx, skip or (name == "round" and i == 1))
        for key, value in node.items():
            if key not in ("arguments", "children"):
                _sql_walk(value, ctx, skip)
        return
    for key, value in node.items():
        if key != "group_expressions":
            _sql_walk(value, ctx, skip)


def sql_into(sql, ctx):
    tree = _sql_tree(sql)
    if tree is None:
        # Unparsable (an f-string's holes): its numeric literals only.
        from classify_sql import literals

        for x in literals(sql):
            ctx.number(x)
        ctx.queries += 1
        return False
    ctx.queries += len(tree.get("statements", [])) or 1
    _sql_walk(tree, ctx)
    return True


def sql_measures(sql, question):
    ctx = Context(question)
    ok = sql_into(sql, ctx)
    return ctx.result() | {"parsed": ok}


# ------------------------------------------------------------- Python

def _is_num(node):
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        node = node.operand
    return isinstance(node, ast.Constant) and \
        isinstance(node.value, (int, float)) and \
        not isinstance(node.value, bool)


def _one(node):
    return _is_num(node) and float(node.value) == 1.0


def _call_name(node):
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else \
        f.id if isinstance(f, ast.Name) else ""


def _holds(node, kinds):
    """Whether the Python subtree holds a product, a power or prod()."""
    for n in ast.walk(node):
        if isinstance(n, ast.BinOp) and isinstance(n.op, kinds):
            return True
        if isinstance(n, ast.Call) and _call_name(n) in ("prod", "product",
                                                          "pow", "power"):
            return True
    return False


ENTITY_CALLS = {"isin", "contains", "startswith", "endswith"}


def python_measures(code, question):
    ctx = Context(question)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ctx.result() | {"parsed": False}
    skip, entity = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FormattedValue) and node.format_spec:
            skip |= {id(n) for n in ast.walk(node.format_spec)}
        if isinstance(node, ast.Call) and _call_name(node) == "round" and \
                len(node.args) > 1:
            skip |= {id(n) for n in ast.walk(node.args[1])}
        if isinstance(node, ast.Compare):
            entity |= {id(n) for c in [node.left] + node.comparators
                       for n in ast.walk(c)}
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            entity |= {id(n) for n in node.elts}
        if isinstance(node, ast.Dict):
            entity |= {id(n) for n in node.keys if n is not None}
            entity |= {id(n) for n in node.values}
        if isinstance(node, ast.Call) and _call_name(node) in ENTITY_CALLS:
            entity |= {id(n) for a in node.args for n in ast.walk(a)}
    sql_parts = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            text = "".join(v.value if isinstance(v, ast.Constant) else "?"
                           for v in node.values)
            if SQL_TEXT.search(text):
                sql_into(text, ctx)
                sql_parts |= {id(n) for n in ast.walk(node)}
    for node in ast.walk(tree):
        if id(node) in sql_parts:
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if SQL_TEXT.search(node.value):
                sql_into(node.value, ctx)
            elif id(node) in entity:
                ctx.string(node.value)
        elif _is_num(node) and isinstance(node, ast.Constant) and \
                id(node) not in skip:
            ctx.number(node.value)
        elif isinstance(node, ast.BinOp):
            a, b, op = node.left, node.right, node.op
            if isinstance(op, ast.Sub) and _one(a) and not _is_num(b):
                ctx.m5["complement"] += 1
                if _holds(b, (ast.Mult, ast.Pow)):
                    ctx.m5["noisy_or"] += 1
            if isinstance(op, ast.Sub) and isinstance(a, ast.BinOp) and \
                    isinstance(a.op, ast.Add) and _holds(b, (ast.Mult,)):
                ctx.m5["inclusion_exclusion"] += 1
            if isinstance(op, ast.Mult) and not _is_num(a) and \
                    not _is_num(b):
                ctx.m5["product"] += 1
            if isinstance(op, ast.Pow) and not _is_num(a):
                ctx.m5["power"] += 1
            if isinstance(op, ast.Div) and not _is_num(a) and \
                    not _is_num(b):
                ctx.m5["conditioning"] += 1
        elif isinstance(node, ast.AugAssign) and not _is_num(node.value):
            if isinstance(node.op, ast.Mult):
                ctx.m5["product"] += 1
            if isinstance(node.op, ast.Add):
                ctx.m5["expectation_sum"] += 1
            if isinstance(node.op, ast.Div):
                ctx.m5["conditioning"] += 1
        elif isinstance(node, ast.Call):
            name = _call_name(node)
            if name in ("prod", "product") or (
                    name == "reduce" and "mul" in ast.dump(node)):
                ctx.m5["product"] += 1
            if name in ("pow", "power") and node.args and \
                    not _is_num(node.args[0]):
                ctx.m5["power"] += 1
            if name in ("sum", "fsum", "nansum") and not (
                    node.args and all(_is_num(a) for a in node.args)):
                ctx.m5["expectation_sum"] += 1
    return ctx.result() | {"parsed": True} | radon_measures(code)


def radon_measures(code):
    """Halstead volume and effort (radon.metrics.h_visit) and McCabe's
    complexity (radon: the module's own plus its functions', as
    cc_visit's blocks leave out code outside functions)."""
    from radon.complexity import ComplexityVisitor
    from radon.metrics import h_visit

    try:
        h = h_visit(code).total
        cc = ComplexityVisitor.from_code(code).total_complexity
    except (SyntaxError, ValueError):
        return {}
    return {"halstead_volume": h.volume, "halstead_effort": h.effort,
            "mccabe": cc}


# ------------------------------------------------------------ Datalog

IRI = re.compile(r"<[A-Za-z][\w+.-]*:[^<>\s]*>")
CONSTRUCTS = re.compile(r"\b(?:PROB|MARG|EXPECT_NORM|EXPECT|REL_RISK)\s*\[")
DL_COMPLEMENT = re.compile(r"(?<![\w.])1(?:\.0*)?\s*-\s*(?=[A-Za-z_(])")
DL_PRODUCT = re.compile(
    r"(?:(?<![\d.\w])[A-Za-z_]\w*|\))\s*\*(?!\*)\s*(?=[A-Za-z_(])")
DL_POWER = re.compile(r"(?:[A-Za-z_]\w*|\))\s*\*\*|\bpow\s*\(")
DL_DIV = re.compile(r"(?:(?<![\d.\w])[A-Za-z_]\w*|\))\s*/(?!/)\s*"
                    r"(?=[A-Za-z_(])")
DL_SUM = re.compile(r"\bsum\s*\(", re.I)
DL_INCL = re.compile(r"\+[^,;:\n]*-[^,;:\n]*\*")


def _strip_constructs(program):
    """The program with the brackets of each construct emptied."""
    out, i = [], 0
    for m in CONSTRUCTS.finditer(program):
        if m.start() < i:
            continue
        out.append(program[i:m.end()])
        depth, j = 1, m.end()
        while j < len(program) and depth:
            depth += {"[": 1, "]": -1}.get(program[j], 0)
            j += 1
        out.append("]")
        i = j
    out.append(program[i:])
    return "".join(out)


def datalog_measures(program, question):
    ctx = Context(question)
    # An IRI (<scheme:...>) is a name, not arithmetic: its "/" and the digits
    # of its %20 are neither a division nor a number.
    program = IRI.sub("<>", program)
    strings = re.findall(r"'([^']*)'|\"([^\"]*)\"", program)
    for a, b in strings:
        ctx.string(a or b)
    bare = re.sub(r"'[^']*'|\"[^\"]*\"", "''", program)
    for x in NUMBER.findall(bare):
        ctx.number(x)
    outside = _strip_constructs(bare)
    for m in DL_COMPLEMENT.finditer(outside):
        ctx.m5["complement"] += 1
        rest = outside[m.end():]
        if rest.startswith("("):
            depth, j = 0, 0
            for j, ch in enumerate(rest):
                depth += {"(": 1, ")": -1}.get(ch, 0)
                if depth == 0:
                    break
            if "*" in rest[:j]:
                ctx.m5["noisy_or"] += 1
    ctx.m5["product"] += len(DL_PRODUCT.findall(outside))
    ctx.m5["power"] += len(DL_POWER.findall(outside))
    ctx.m5["conditioning"] += len(DL_DIV.findall(outside))
    ctx.m5["expectation_sum"] += len(DL_SUM.findall(outside))
    ctx.m5["inclusion_exclusion"] += len(DL_INCL.findall(outside))
    ctx.queries = len(CONSTRUCTS.findall(program))
    return ctx.result() | {"parsed": True}


# ------------------------------------------------------------ records

def language(record):
    return {"S4": "python", "S1": "sql", "S2": "datalog"}[record["arm"]]


def program(record):
    return record.get("final_code") if record["arm"] == "S4" \
        else record.get("final_query")


def measure(record, question):
    """The measures of *record*'s program, or None (no answer or no
    program)."""
    code = program(record)
    if record.get("answer") is None or not code:
        return None
    lang = language(record)
    m = {"python": python_measures, "sql": sql_measures,
         "datalog": datalog_measures}[lang](code, question)
    m["one_expression"] = (m["queries"] == 1 and m["m5"] <= 1
                           and m["is"] == 0) if lang == "python" else None
    return m


def questions():
    data = json.load(open(qfile("questions")))
    return {q["id"]: q["question"] for q in data}


def summary(rows):
    """Shares and means over the measured records *rows*."""
    n = len(rows)
    if not n:
        return {"n": 0}
    share = lambda f: sum(map(f, rows)) / n
    out = {"n": n, "m5>0": share(lambda m: m["m5"] > 0),
           "is>0": share(lambda m: m["is"] > 0),
           "m5=0&is=0": share(lambda m: m["m5"] == 0 and m["is"] == 0),
           "is_num>0": share(lambda m: m["is_num"] > 0),
           "mean m5": share(lambda m: m["m5"]),
           "mean is": share(lambda m: m["is"])}
    for k in KINDS:
        out[f"has {k}"] = share(lambda m, k=k: m[k] > 0)
    if rows[0].get("one_expression") is not None:
        out["one_expression"] = share(lambda m: m["one_expression"])
        for k in ("halstead_volume", "halstead_effort", "mccabe"):
            vals = [m[k] for m in rows if k in m]
            out[f"mean {k}"] = sum(vals) / len(vals) if vals else None
    return out


def main(paths):
    qs = questions()
    for path in paths:
        recs = [json.loads(line) for line in open(path)]
        rows = [m for r in recs if (m := measure(r, qs[r["id"]]))]
        s = summary(rows)
        print(f"{path}: {len(recs)} records, " + ", ".join(
            f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
            for k, v in s.items()))


def sample(lang, n, seed, paths):
    """Print *n* programs of *lang* drawn with *seed* from *paths*, without
    their measures, for the hand check."""
    import random

    qs = questions()
    pool = []
    for path in paths:
        for line in open(path):
            r = json.loads(line)
            if r.get("answer") is not None and program(r) and \
                    language(r) == lang:
                pool.append((path, r))
    random.Random(seed).shuffle(pool)
    for k, (path, r) in enumerate(pool[:n]):
        print(f"### {k} {path} {r['id']}\n# Q: {qs[r['id']]}\n{program(r)}\n")


if __name__ == "__main__":
    if sys.argv[1] == "--sample":
        sample(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:])
    else:
        main(sys.argv[1:])
