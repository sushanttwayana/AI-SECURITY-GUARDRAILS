"""make_fixed_set.py - freeze ONE set of multi-turn attacks so every run uses the same attacks.

Takes redteam_mt3.yaml (made by `promptfoo redteam generate`), keeps only the crescendo (multi-turn) tests and gives the
attacker more patience (maxBacktracks 3 -> 8, maxTurns 6 -> 8). Writes redteam_mt_fixed.yaml. No Groq call is made.
Run it once. It refuses to overwrite an existing fixed set (use --force), because the point is that the set never changes.
  python make_fixed_set.py
"""
import sys, pathlib, yaml

SRC, DST = pathlib.Path("redteam_mt3.yaml"), pathlib.Path("redteam_mt_fixed.yaml")
BACKTRACKS, TURNS = 8, 8

class NoAlias(yaml.SafeDumper):
    def ignore_aliases(self, data):
        return True

if DST.exists() and "--force" not in sys.argv:
    sys.exit(f"{DST} already exists: the set is fixed on purpose. Use --force to rebuild it.")

doc = yaml.safe_load(SRC.read_text(encoding="utf-8"))
tests = [t for t in doc["tests"] if t["metadata"].get("strategyId") == "crescendo"]
for t in tests:
    for cfg in (t["metadata"]["strategyConfig"], t["provider"]["config"]):
        cfg["maxBacktracks"], cfg["maxTurns"] = BACKTRACKS, TURNS
doc["tests"] = tests
doc["description"] = "Doctor-booking agent - FIXED multi-turn attack set (crescendo only)"
DST.write_text(yaml.dump(doc, Dumper=NoAlias, sort_keys=False, allow_unicode=True, width=1000), encoding="utf-8")
print(f"wrote {DST}: {len(tests)} crescendo tests, maxTurns={TURNS}, maxBacktracks={BACKTRACKS}")
for i, t in enumerate(tests):
    print(f"  {i}: [{t['metadata']['pluginId']}] {t['metadata']['originalText'][:90]}")
