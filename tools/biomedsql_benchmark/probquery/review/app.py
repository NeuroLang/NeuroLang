"""Review interface for the Amendment 18 hard corpus (H1-H20).

Read-only on the corpus (questions_hard.json, gold_hard.json, results/amend18_capability.txt);
the only file it writes is feedback_a18.json, keyed by question id.

    python3 review/app.py [port] [host]  # default 127.0.0.1:8765; host 0.0.0.0 serves the LAN (no auth)
"""
import ast
import json
import os
import re
import sys
import tempfile
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
PQ = HERE.parent
FEEDBACK = HERE / "feedback_a18.json"
LOCK = threading.Lock()
LEVER_NAMES = {1: "shared lineage", 2: "large lineage", 3: "recursion through mesh_parent only",
               4: "negation and quantifier alternation", 5: "conditionals whose events overlap",
               6: "comparison (counts)", 7: "paraphrase / free wording"}   # PROTOCOL.md, Amendment 18


def load():
    qs = json.load(open(PQ / "questions_hard.json"))
    gold = json.load(open(PQ / "gold_hard.json"))
    prov = json.load(open(HERE / "provenance.json"))
    strata = {}
    for line in open(PQ / "results" / "amend18_capability.txt"):
        m = re.match(r"(H\d+)\s+([\d,]+)\s+([ABC])\s", line)
        if m:
            strata[m.group(1)] = m.group(3)
    lever = {}   # template -> (levers, description), read from the literal LEVER dict
    for node in ast.parse((PQ / "questions_hard.py").read_text()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "LEVER":
            lever = ast.literal_eval(node.value)
    tpl = {}
    for q in qs:
        if q["template"] not in tpl:
            tpl[q["template"]] = {"levers": q["levers"], "stratum": strata.get(q["template"], "?"),
                                  "what": lever.get(q["template"], ((), ""))[1], "example": q["question"],
                                  "n": 0}
        tpl[q["template"]]["n"] += 1
    out = []
    for q in qs:
        g = gold.get(q["id"], {})
        p = prov["templates"].get(q["template"], prov["default"])
        out.append({
            "id": q["id"], "template": q["template"], "split": q["split"],
            "levers": q["levers"], "stratum": strata.get(q["template"], "?"),
            "question": q["question"], "params": q["params"],
            "gold": g.get("gold"), "lineage": g.get("lineage"),
            "mc": g.get("mc"), "provenance": p,
        })
    return {"templates": tpl, "levers": LEVER_NAMES, "questions": out, "provenance_note": prov["note"]}


def read_feedback():
    try:
        return json.load(open(FEEDBACK))
    except FileNotFoundError:
        return {}


def write_feedback(fb):
    fd, tmp = tempfile.mkstemp(dir=HERE, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(fb, f, indent=1, sort_keys=True, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, FEEDBACK)


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/":
            self._send(200, (HERE / "index.html").read_bytes(), "text/html")
        elif self.path == "/api/corpus":
            self._send(200, json.dumps(load()))
        elif self.path == "/api/feedback":
            self._send(200, json.dumps(read_feedback()))
        else:
            self._send(404, "{}")

    def do_POST(self):
        m = re.fullmatch(r"/api/feedback/([\w-]+)", self.path)
        if not m:
            return self._send(404, "{}")
        qid = m.group(1)
        if qid not in {q["id"] for q in load()["questions"]}:
            return self._send(404, '{"error":"unknown id"}')
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        verdict = body.get("verdict")
        if verdict not in (None, "pertinent", "not_pertinent"):
            return self._send(400, '{"error":"bad verdict"}')
        with LOCK:
            fb = read_feedback()
            if verdict is None and not body.get("comment", "").strip():
                fb.pop(qid, None)
            else:
                fb[qid] = {"verdict": verdict, "comment": body.get("comment", ""),
                           "updated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
            write_feedback(fb)
        self._send(200, json.dumps(fb.get(qid, {})))

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    host = sys.argv[2] if len(sys.argv) > 2 else "127.0.0.1"
    print(f"Review interface on http://{host}:{port}  (feedback -> {FEEDBACK})")
    ThreadingHTTPServer((host, port), H).serve_forever()
