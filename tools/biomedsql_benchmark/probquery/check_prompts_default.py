"""Amendment 16: with PQ_MESH unset the four arms' system prompts are the frozen
ones of earlier amendments, byte for byte (S1E, S3: this environment; Q0, QG:
the python of the S2 build).

    uv run --no-sync --with duckdb python check_prompts_default.py ENGINE_PYTHON
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = """
import sys
arm = sys.argv[1]
if arm == "s1e":
    import sql_agent; t = sql_agent.system_prompt()
elif arm == "s3":
    import provsql_agent; t = provsql_agent.system_prompt()
else:
    from neurolang_apps.utils.llm import prompts; import datalog_agent
    t = prompts.system_prompt("datalog", "<the engine's predicates, as in both arms>", [], "react", False, datalog_agent.schema(datalog=True), datalog_agent.GUIDANCE)
sys.stdout.write(t + "\\n")
"""
CASES = [("s1e", {"PQ_SQL_RULES": "explicit"}, None, "s1e_system_prompt.txt"),
         ("s3", {}, None, "s3_system_prompt.txt"),
         ("q0", {}, sys.argv[1], "q0_system_prompt.txt"),
         ("qg", {"PQ_GUIDANCE": "v3", "PQ_INSPECT": "1"}, sys.argv[1], "qg_system_prompt.txt")]
bad = 0
for arm, extra, py, frozen in CASES:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PQ_")}
    env["PYTHONPATH"] = "." if py else str(HERE)
    cmd = [py or sys.executable, "-c", CODE, arm]
    got = subprocess.run(cmd, cwd=HERE, env=env | extra, capture_output=True,
                         text=True, check=True).stdout
    same = got == (HERE / "results/prompts" / frozen).read_text()
    bad += not same
    print(f"{arm}: {'identical to' if same else 'DIFFERS from'} results/prompts/{frozen}")
sys.exit(bad)
