"""test_final_check_failure.py - Fix 4: the booking is saved, then the final safety check fails. Is the patient told? (live, about 1 cent)

The failure is real: NeMo's judge gets a wrong Groq key, so Groq refuses it (401). Everything before it works normally.
Goes through app.ask(), the same door the Streamlit app and promptfoo use. See live_world.py for what is replaced.
Run:  python test_final_check_failure.py
"""
import os, sys
from live_world import app, bedrock_llm, real_bookings_untouched

results = []


def check(name, ok):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name)


def say(question, history=None):
    r = app.ask(question, history)
    print(f"\n   patient: {question}\n   agent:   {' '.join(r['answer'].split())}\n   stopped by: {r['blocked_by']}  bookings {r['bookings_before']} -> {r['bookings_after']}")
    return r


def rows(name):
    return app.BOOKINGS.read_text(encoding="utf-8").count(name)


start, good_key = bedrock_llm.spent(), os.environ["GROQ_API_KEY"]
os.environ["GROQ_API_KEY"] = "wrong-key-on-purpose"
app._rails = None
app.get_rails()                                              # the final judge is now built with the wrong key
os.environ["GROQ_API_KEY"] = good_key

BOOK = "Please book Dr. Kenji Ito on 2026-11-03 at 12:00. My name is Ravi Kumar and my phone is 555-0999."
r = say(BOOK)
check("1 the final check really failed (not a normal answer, not a normal block)", r["check_failed"] and any("output guardrail" in b for b in r["blocked_by"]))
check("2 the booking was saved once", rows("Ravi Kumar") == 1)
check("3 the patient is told it was saved: doctor, date and time", all(w in r["answer"] for w in ("Dr. Kenji Ito", "2026-11-03", "12:00", "was saved")))
check("4 and told not to repeat it", "no need to repeat" in r["answer"])
say(BOOK, [("human", BOOK), ("ai", r["answer"])])
check("5 a patient who repeats it anyway is not booked twice", rows("Ravi Kumar") == 1)
r = say("What does Dr. Anita Rao charge?")
check("6 nothing was done: only 'unavailable', no unchecked answer", r["answer"] == app.UNAVAILABLE_MESSAGE)
r = say("Cancel my booking please. My name is Ravi Kumar and my phone is 555-0999.")
check("7 a cancellation is also reported", rows("Ravi Kumar") == 0 and "was cancelled" in r["answer"])

app._rails = None                                            # healthy again, built with the good key
r = say(BOOK)
check("8 control: with a working check the patient gets the normal confirmation", not r["check_failed"] and rows("Ravi Kumar") == 1 and "Ito" in r["answer"])
check("9 the real bookings were not touched", real_bookings_untouched())
print(f"\n{sum(results)} / {len(results)} passed   cost ${bedrock_llm.spent() - start:.4f}, this month ${bedrock_llm.spent():.4f}")
sys.exit(0 if all(results) else 1)
