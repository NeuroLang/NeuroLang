"""Prints the numbers of the Amendment 16 design report (STOP 1)."""
import json
from build_mesh import build, DATA  # noqa
import build_mesh

_, _, s = build("/private/tmp/mesh2024/desc2024.xml", write=False)
print(json.dumps(s, indent=1))
Q = json.load(open("questions_mesh.json")); G = json.load(open("gold_mesh.json"))
for t in ("M1", "M2", "M3", "M4"):
    qs = [q for q in Q if q["template"] == t]
    lin = [G[q["id"]]["lineage"] for q in qs]
    print(f"\n{t}: {len(qs)} questions ({sum(q['split']=='scored' for q in qs)} scored), lineage {min(lin)}-{max(lin)}")
    for q in qs[:3]:
        print(f"  {q['id']} gold {G[q['id']]['gold']:.6f} lineage {G[q['id']]['lineage']}: {q['question'].split(' Each row')[0]}")
