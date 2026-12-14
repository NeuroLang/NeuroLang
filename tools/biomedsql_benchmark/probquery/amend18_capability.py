"""Capability table of Amendment 18. Reads only results/amend18_check_lifted.txt,
amend18_check_provsql.txt, amend18_stop1.txt. Writes results/amend18_capability.{txt,tex}."""
import re, sys
from pathlib import Path
R = Path("/Users/bot/Neurolang-neurosymbolic-probe/tools/biomedsql_benchmark/probquery/results")
OUT = R
T = [f"H{i}" for i in range(1, 21)]
lev = {m.group(1): m.group(2).replace(" ", "") for m in
       re.finditer(r"^(H\d+)  levers \[([\d, ]+)\]", (R/"amend18_stop1.txt").read_text(), re.M)}
def parse(f, kinds):
    d = {t: {"ok": 0, "wrong": 0, "refused": 0, "timeout": 0, "other": 0, "none": 0, "n": 0, "reasons": set()} for t in T}
    for ln in (R/f).read_text().splitlines():
        m = re.match(r"^(H\d+)-\d+: (.*)$", ln)
        if not m: continue
        t, rest = m.groups(); x = d[t]; x["n"] += 1
        if rest.startswith("no program"): x["none"] += 1
        elif rest.startswith("ok"):
            a = re.match(r"ok ([\d.]+) gold ([\d.]+)", rest)
            x["ok" if abs(float(a[1]) - float(a[2])) <= 1e-3 else "wrong"] += 1
        elif rest.startswith("REFUSED"):
            x["refused"] += 1; x["reasons"].add(rest.split()[1].rstrip(":"))
        elif "QueryCanceled" in rest: x["timeout"] += 1
        else: x["other"] += 1
    return d
L = parse("amend18_check_lifted.txt", None); P = parse("amend18_check_provsql.txt", None)
def lcell(x):
    if x["none"] == x["n"]: return "none"
    if x["refused"] == x["n"]: return "refused"
    if x["ok"] == x["n"]: return "answered"
    return "mixed"
def pcell(x):
    if x["none"] == x["n"]: return "none"
    if x["ok"] == x["n"]: return "answered"
    return "answered, %d timeout" % x["timeout"]
rows = []
for t in T:
    l, p = L[t], P[t]
    st = "C" if l["none"] == l["n"] and p["none"] == p["n"] else ("A" if l["ok"] > 0 else "B")
    cl = f"{l['ok']}/{l['n']}" if l["none"] == 0 else "--"
    cp = f"{p['ok']}/{p['n']}" if p["none"] == 0 else "--"
    # correct against gold: no wrong; "yes" if every returned answer matches gold
    wrong = l["wrong"] + p["wrong"]
    corr = "n/a" if st == "C" else ("yes (all returned)" if wrong == 0 else "NO")
    rows.append((t, lev[t], st, lcell(l), ",".join(sorted(l["reasons"])), cl, pcell(p), cp, corr))
tot = lambda k, d: sum(d[t][k] for t in T)
cnt = {c: sum(1 for r in rows if r[3] == c) for c in ("answered", "refused", "none", "mixed")}
cs = {s: sum(1 for r in rows if r[2] == s) for s in "ABC"}
summ = (f"lifted solvers: answered {cnt['answered']}, refused {cnt['refused']}, no program {cnt['none']}, mixed {cnt['mixed']} (of 20); "
        f"strata A={cs['A']} B={cs['B']} C={cs['C']}; wrong answers: lifted {tot('wrong', L)}, ProvSQL {tot('wrong', P)}; "
        f"ProvSQL timeouts {tot('timeout', P)}, other errors {tot('other', P)}, answered {tot('ok', P)} of {sum(P[t]['n'] for t in T if P[t]['none']==0)}; "
        f"lifted answered {tot('ok', L)} refused {tot('refused', L)} of {sum(L[t]['n'] for t in T if L[t]['none']==0)}")
short = lambda s: s.replace("NonLiftableException", "NonLiftable").replace("NotUnateException", "NotUnate")
# plain text
pt = [f"{'T':4}{'levers':8}{'str':4}{'lifted-NeuroLang ref':22}{'ok':7}{'ProvSQL ref (300 s)':26}{'ok':7}{'vs gold'}"]
for t, lv, st, lc, rs, cl, pc, cp, co in rows:
    pt.append(f"{t:4}{lv:8}{st:4}{(lc + (' ' + short(rs) if rs else '')):22}{cl:7}{pc:26}{cp:7}{co}")
pt += ["", "ok = questions answered and equal to gold (|diff| <= 1e-3) / questions (12 per template); -- = no reference program.", summ]
(OUT/"amend18_capability.txt").write_text("\n".join(pt) + "\n")
# latex
tx = lambda s: s.replace("_", r"\_")
lt = [r"\begin{tabular}{llcllll}", r"\toprule",
      r"Template & Levers & Stratum & Lifted NeuroLang & Answered & ProvSQL & Answered \\", r"\midrule"]
for t, lv, st, lc, rs, cl, pc, cp, co in rows:
    lc2 = lc + (f" ({short(rs)})" if rs else "")
    lt.append(f"{t} & {lv} & {st} & {tx(lc2)} & {cl.replace('--', '---')} & {pc} & {cp.replace('--', '---')} \\\\")
lt += [r"\bottomrule", r"\end{tabular}"]
(OUT/"amend18_capability.tex").write_text("\n".join(lt) + "\n")
print("\n".join(pt)); print(); print("\n".join(lt))
