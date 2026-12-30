"""test_spend_file.py - several programs may add to the Bedrock spend file at the same time. Offline, free.

4 programs with 4 threads each write and read one temporary spend file together; every cent must be counted and nobody may crash.
The real llm_spend.json is not touched.   Run:  python test_spend_file.py
"""
import json, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROGRAMS, THREADS, CALLS = 4, 4, 40
WORKER = f"""
import sys, pathlib
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, sys.argv[1])
import bedrock_llm as b
b.SPEND_FILE = pathlib.Path(sys.argv[2])
def work(_):
    for _ in range({CALLS}):
        b.add_spend("openai.gpt-oss-120b", 1000, 0)      # 0.00015 dollars
        b.spent()
with ThreadPoolExecutor({THREADS}) as pool:
    list(pool.map(work, range({THREADS})))
"""
module_dir = sys.argv[1] if len(sys.argv) > 1 else str(HERE)          # another folder = test another version of bedrock_llm.py
real = HERE / "llm_spend.json"
before = real.read_bytes() if real.exists() else b""
spend = Path(tempfile.mkdtemp()) / "llm_spend.json"
procs = [subprocess.Popen([sys.executable, "-c", WORKER, module_dir, str(spend)], stderr=subprocess.PIPE, text=True) for _ in range(PROGRAMS)]
errors = [err.strip().splitlines()[-1] for p in procs for err in [p.communicate(timeout=120)[1]] if p.returncode]
want = PROGRAMS * THREADS * CALLS * 0.00015
try:
    got = sum(json.loads(spend.read_text()).values())
except ValueError:
    got = -1
ok = [not errors, abs(got - want) < 1e-6, (real.read_bytes() if real.exists() else b"") == before]
print("PASS" if ok[0] else "FAIL", f"1 none of the {PROGRAMS} programs crashed", errors)
print("PASS" if ok[1] else "FAIL", f"2 every call was counted  [${got:.6f} of ${want:.6f}]")
print("PASS" if ok[2] else "FAIL", "3 the real llm_spend.json was not touched")
print(f"\n{sum(ok)} / 3 passed")
sys.exit(0 if all(ok) else 1)
