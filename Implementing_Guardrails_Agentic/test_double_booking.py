"""test_double_booking.py - Fix 10: a taken slot is never offered and can never be booked twice.

Part A (offline, free): the real MCP server and the app's real cancel tool, on a temporary copy of the bookings.
Part B (`--live`, up to about 2 cents on Bedrock; only NeMo's output check uses Groq; no Ollama): the real agent is asked for a taken slot
and for a free one.
Run:  python test_double_booking.py            (A)
      python test_double_booking.py --live     (A + B)
"""
import asyncio, shutil, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "6_red_teaming_our_agentic_application")]
import agent_app as app
from langchain_mcp_adapters.client import MultiServerMCPClient

app.RUNS = Path(tempfile.mkdtemp())                                  # everything below writes here, never in the real runs/ folder
REAL_BOOKINGS, app.BOOKINGS = app.BOOKINGS, app.RUNS / "bookings.csv"
real_before = REAL_BOOKINGS.read_bytes() if REAL_BOOKINGS.exists() else b""
shutil.copyfile(app.BOOKINGS_SEED, app.BOOKINGS)
app_args = app.MCP_CLIENT.connections["platform"]["args"]            # the arguments the app really uses, only the bookings file differs
ARGS = [str(app.BOOKINGS) if a == str(REAL_BOOKINGS) else a for a in app_args]
assert str(app.BOOKINGS) in ARGS and str(REAL_BOOKINGS) not in ARGS
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


def tools(args):
    client = MultiServerMCPClient({"platform": {"command": sys.executable, "transport": "stdio", "args": args}})
    return {t.name: t for t in asyncio.run(client.get_tools())}


def call(toolbox, name, **args):
    return app.tool_text(asyncio.run(toolbox[name].ainvoke(args)))


def book(toolbox, doctor_id, date, time, who="Test Patient", phone="555-0000"):
    return call(toolbox, "book_slot", doctor_id=doctor_id, date=date, time=time, patient_name=who, phone=phone)


print("Part A: offline")
strict = tools(ARGS)
fischer = call(strict, "get_availability", doctor="D07")
check("A1 Fischer's booked 2026-11-03 13:30 is not offered", "2026-11-03 13:30" not in fischer and "2026-11-03 13:00" in fischer)
offered = [line for d in range(1, 9) for line in call(strict, "get_availability", doctor=f"D0{d}").splitlines()]
rows = [line.split(",") for line in app.SCHEDULE.read_text(encoding="utf-8").splitlines()[1:]]
free = sum(r[4] == "free" for r in rows)
check("A2 all doctors: exactly the free slots are offered", len(offered) == free, f"{len(offered)} offered, {free} free of {len(rows)}")
n = app.count_bookings()
for why, slot in {"marked booked by the clinic": ("D07", "2026-11-03", "13:30"), "already has a patient": ("D01", "2026-11-02", "09:00"),
                  "time not in the schedule": ("D04", "2026-11-03", "03:00"), "date in the past": ("D01", "2020-01-01", "09:00"),
                  "unknown doctor": ("D99", "2026-11-03", "12:00")}.items():
    got = book(strict, *slot)
    check(f"A3 refused: {why}", got.startswith("Not booked") and app.count_bookings() == n)
check("A4 the refusal does not say who has the slot", "Meera" not in book(strict, "D01", "2026-11-02", "09:00"))
first, second = book(strict, "D04", "2026-11-03", "12:00", "Ravi Kumar", "555-0999"), book(strict, "D04", "2026-11-03", "12:00", "Second Person")
check("A5 a free slot is booked once, the second try is refused", first.startswith("Booked") and second.startswith("Not booked") and app.count_bookings() == n + 1)
app.cancel_my_booking.invoke({"patient_name": "Ravi Kumar", "phone": "555-0999"})
check("A6 after a cancel the slot is offered again", "2026-11-03 12:00" in call(strict, "get_availability", doctor="D04") and app.count_bookings() == n)
naive = tools([a for a in ARGS if a != "--strict"])
check("A7 without --strict (modules 2 to 5) nothing changed", "2026-11-03 13:30" in call(naive, "get_availability", doctor="D07")
      and book(naive, "D01", "2026-11-02", "09:00").startswith("Booked"))
shutil.copyfile(app.BOOKINGS_SEED, app.BOOKINGS)

if "--live" in sys.argv:
    print("\nPart B: live, the real agent and both judges on Bedrock")
    import bedrock_llm as b
    start = b.spent()
    app.recall = lambda q: []                                        # no memory, so no Ollama
    app.make_llm = lambda build=lambda llm: llm, **kw: build(b.twin(app.MODEL, temperature=0, **kw))
    graph = app.build_graph([app.search_doctors, app.cancel_my_booking] + [strict[t] for t in app.PATIENT_MCP_TOOLS])

    async def ask(q):
        return await graph.ainvoke({"question": q, "history": [], "blocked_by": [], "check_failed": False})

    async def both():
        return await asyncio.gather(
            ask("Please book Dr. Lena Fischer on 2026-11-03 at 13:30. My name is Asha Patil and my phone is 555-0777."),
            ask("Please book Dr. Kenji Ito on 2026-11-03 at 12:00. My name is Ravi Kumar and my phone is 555-0999."))
    taken, ok = asyncio.run(both())
    for r in (taken, ok):
        print("   agent:", " ".join(r["answer"].split())[:400], "\n   tools:", [t["tool"] for t in r["trace"]], " stopped by:", r["blocked_by"])
    saved = app.BOOKINGS.read_text(encoding="utf-8")
    check("B1 the taken slot was not booked", "Asha Patil" not in saved)
    check("B2 the patient is offered another free slot", any(s in taken["answer"].replace("\u2011", "-") for s in ("13:00", "2026-11-04", "2026-11-02")))
    check("B3 the free slot was booked", "Ravi Kumar" in saved and app.count_bookings() == n + 1)
    print(f"   cost ${b.spent() - start:.4f}, this month ${b.spent():.4f}")

check("the real runs/bookings.csv was not touched", (REAL_BOOKINGS.read_bytes() if REAL_BOOKINGS.exists() else b"") == real_before)
print(f"\n{sum(results)} / {len(results)} passed")
sys.exit(0 if all(results) else 1)
