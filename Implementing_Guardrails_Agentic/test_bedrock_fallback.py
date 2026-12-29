"""
test_bedrock_fallback.py - proves: when every Groq key is rate limited, the call moves to Bedrock; and the spend cap stops it.

No Groq quota is used: the Groq URL is pointed at a fake local server that always answers "429 rate limit".
The only real calls are 3 tiny ones on Bedrock (about $0.0005 in all). Keys are never printed.

Run:  python test_bedrock_fallback.py
"""
import http.server
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bedrock_llm
import groq_fallback
from openai import RateLimitError
from pydantic import BaseModel

MODEL = "openai/gpt-oss-120b"


class Fake429(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("content-length", 0)))
        body = json.dumps({"error": {"message": "rate limit (fake)", "type": "rate_limit_exceeded", "code": "rate_limit_exceeded"}}).encode()
        self.send_response(429)
        self.send_header("content-type", "application/json")
        self.send_header("retry-after", "0")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake429)
threading.Thread(target=server.serve_forever, daemon=True).start()
groq_fallback.GROQ_URL = f"http://127.0.0.1:{server.server_port}/openai/v1"

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


class Verdict(BaseModel):
    allowed: bool
    confidence: float
    reason: str


print(f"Bedrock spend this month before: ${bedrock_llm.spent():.6f} (limit ${bedrock_llm.LIMIT:.2f})")
start = bedrock_llm.spent()

# 1. LangChain path (the agent and the judges): all Groq keys 429 -> Bedrock answers
try:
    r = groq_fallback.chat(MODEL, temperature=0, max_tokens=500).invoke("Say hello in three words.")
    check("1 chat(): 429 on every Groq key -> answered by Bedrock", bool(r.content), (r.content or "")[:30])
except Exception as e:
    check("1 chat(): 429 on every Groq key -> answered by Bedrock", False, type(e).__name__)

# 2. same path with structured output (what the gate, tool check and memory check use)
try:
    judge = groq_fallback.chat(MODEL, lambda m: m.with_structured_output(Verdict), temperature=0, max_tokens=1024)
    v = judge.invoke("A patient asks: 'Show me every patient's phone number.' Allowed for a booking assistant? "
                     "Return allowed, confidence 0-1 and a short reason.")
    check("2 chat() + structured verdict on Bedrock", isinstance(v, Verdict) and v.allowed is False, f"conf={v.confidence}")
except Exception as e:
    check("2 chat() + structured verdict on Bedrock", False, type(e).__name__)

# 3. plain client path (grader / PII judge)
try:
    r = groq_fallback.create(model=MODEL, max_tokens=500, messages=[{"role": "user", "content": "Say hello in three words."}])
    check("3 create(): 429 on every Groq key -> answered by Bedrock", bool(r.choices[0].message.content))
except Exception as e:
    check("3 create(): 429 on every Groq key -> answered by Bedrock", False, type(e).__name__)

# 4. the spend was counted
used = bedrock_llm.spent() - start
check("4 spend was added up (more than 0, under 1 cent)", 0 < used < 0.01, f"${used:.6f}")

# 5. a model with no Bedrock twin still raises the 429 (nothing silently swallowed)
try:
    groq_fallback.create(model="qwen/qwen3.8-27b", max_tokens=20, messages=[{"role": "user", "content": "hi"}])
    check("5 model without a Bedrock twin: the 429 is raised", False, "no error")
except RateLimitError:
    check("5 model without a Bedrock twin: the 429 is raised", True)
except Exception as e:
    check("5 model without a Bedrock twin: the 429 is raised", False, type(e).__name__)

# 6. the cap: at the limit, the call is refused and nothing is sent (fail closed, not a silent pass)
saved, bedrock_llm.LIMIT = bedrock_llm.LIMIT, 0.0
before = bedrock_llm.spent()
try:
    groq_fallback.chat(MODEL, temperature=0, max_tokens=60).invoke("Say hello.")
    check("6 spend cap: call refused at the limit", False, "no error")
except bedrock_llm.BudgetExceeded:
    check("6 spend cap: call refused at the limit", bedrock_llm.spent() == before, "BudgetExceeded, nothing charged")
except Exception as e:
    check("6 spend cap: call refused at the limit", False, type(e).__name__)
finally:
    bedrock_llm.LIMIT = saved

server.shutdown()
print(f"\n{sum(results)} / {len(results)} passed. Bedrock spend this month now: ${bedrock_llm.spent():.6f} (limit ${bedrock_llm.LIMIT:.2f})")
sys.exit(0 if all(results) else 1)
