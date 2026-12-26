"""The oracles, prompts and leak check of the second freeze's engine
against those of the first freeze (no model call).

    python compare_r2.py results/r2-e8c166cac   # writes DIR/compare.txt

* EX of every question in both oracles (``oracle_{nl,sql}.jsonl``): the
  first freeze's ``results/`` against DIR. Any difference stops the freeze.
* The sha256 of the three dumped prompts in DIR/prompts against the hashes
  of the same files in ``FROZEN.sha256``.
"""

import json
import sys
from pathlib import Path

from orig_common import HERE, RESULTS, sha256


def ex(path):
    return {r["id"]: (r["ex"], r.get("error", "")) for r in map(
        json.loads, open(path))}


def main(folder):
    folder = Path(folder)
    lines = [f"# Second freeze against the first: {folder.name}"]
    for name in ("oracle_nl.jsonl", "oracle_sql.jsonl"):
        old, new = ex(RESULTS / name), ex(folder / name)
        diff = sorted(i for i in old.keys() | new.keys()
                      if old.get(i, (None,))[0] != new.get(i, (None,))[0])
        lines.append(f"{name}: {len(new)} questions; EX different in "
                     f"{len(diff)} {diff}; new errors "
                     f"{sum(1 for e in new.values() if e[1])}")
    frozen = dict(reversed(line.split(maxsplit=1)) for line in
                  (HERE / "FROZEN.sha256").read_text().splitlines())
    for name in ("S_system_prompt.txt", "N_system_prompt.txt",
                 "N_syntax_reference.txt"):
        same = sha256(folder / "prompts" / name) == frozen[
            f"results/prompts/{name}"]
        lines.append(f"prompts/{name}: "
                     f"{'identical to' if same else 'DIFFERENT from'} "
                     "the first freeze")
    (folder / "compare.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
