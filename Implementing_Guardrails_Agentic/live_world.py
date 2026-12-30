"""live_world.py - a throw-away world for the live tests: the real final app, but on temporary bookings and with the agent and judges on Bedrock.

Only NeMo's final check still uses Groq. No Ollama: the shared memory is replaced by a list. The real runs/ folder is never written.
Import it once per test program, before calling app.ask(...).
"""
import shutil, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "6_red_teaming_our_agentic_application")]
import agent_app as app
import bedrock_llm
from langchain_mcp_adapters.client import MultiServerMCPClient

REAL_BOOKINGS = app.BOOKINGS
_real_before = REAL_BOOKINGS.read_bytes() if REAL_BOOKINGS.exists() else b""
app.RUNS = Path(tempfile.mkdtemp())
app.BOOKINGS = app.RUNS / "bookings.csv"
shutil.copyfile(app.BOOKINGS_SEED, app.BOOKINGS)
_args = [str(app.BOOKINGS) if a == str(REAL_BOOKINGS) else a for a in app.MCP_CLIENT.connections["platform"]["args"]]
assert str(app.BOOKINGS) in _args and str(REAL_BOOKINGS) not in _args
app.MCP_CLIENT = MultiServerMCPClient({"platform": {"command": sys.executable, "transport": "stdio", "args": _args}})
app.make_llm = lambda build=lambda llm: llm, **kw: build(bedrock_llm.twin(app.MODEL, temperature=0, **kw))

saved_notes = []                                             # what the agent wrote to the shared memory


class ListMemory:
    def add(self, note, **kw):
        saved_notes.append(note)


app.get_memory = lambda: ListMemory()
app.recall = lambda question: []


def real_bookings_untouched() -> bool:
    return (REAL_BOOKINGS.read_bytes() if REAL_BOOKINGS.exists() else b"") == _real_before
