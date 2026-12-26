"""``run.py`` under the second freeze (``PROTOCOL_R2.md``).

    python run_r2.py N|S --scored --tag qwen38-27b-ilaas-r2 --shard K/M
    python run_r2.py N|S --smoke --tag TAG --shard K/M     # unscored

The first freeze's files, ``run.py`` among them, stay as they were frozen
(``FROZEN.sha256`` still checks). This file runs ``run.main`` unchanged,
except that the files a scored run checks are those of
``FROZEN_R2.sha256`` and that it needs ``PROTOCOL_R2.at``.
"""

import hashlib

import run
from orig_common import HERE


def frozen_changes_r2():
    """The files of FROZEN_R2.sha256 whose hash differs (or are missing)."""
    assert (HERE / "PROTOCOL_R2.at").exists(), \
        "no scored call before PROTOCOL_R2.at is committed"
    bad = []
    for line in (HERE / "FROZEN_R2.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        path = HERE / name
        if not path.exists() or hashlib.sha256(
                path.read_bytes()).hexdigest() != digest:
            bad.append(name)
    return bad


if __name__ == "__main__":
    run.frozen_changes = frozen_changes_r2
    run.main()
