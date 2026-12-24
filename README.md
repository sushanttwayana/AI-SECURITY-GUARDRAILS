# Securing AI Systems: RAG Assistant and Booking Agent

Two LLM applications, each attacked, hardened with layered guardrails, and then red-teamed with automated tests.
Runs **locally** on dummy data with Groq's free tier (`gpt-oss-120b`). **Not deployed.**

|                               | **A. Bank RAG assistant**                                                                        | **B. Doctor-booking agent**                                                                        |
| ----------------------------- | ------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------- |
| **What it does**        | Answers bank employees' questions from internal documents (17 dummy files: policies, tickets, HR, M&A) | Helps patients find a doctor, check slots, book and cancel their own booking, with no login              |
| **Stack**               | LangGraph, Chroma, local `bge-m3` embeddings, NeMo Guardrails                                        | LangGraph, MCP server, mem0 memory, NeMo Guardrails, Streamlit                                           |
| **What could go wrong** | Customer PII leaks, restricted documents leak, planted instructions in tickets, jailbreaks             | Jailbreaks, poisoned doctor pages, poisoned shared memory, policy-breaking answers, unauthorised cancels |
| **Testing**             | promptfoo: 80 attacks (20 goals × plain, base64, leetspeak, rot13)                                    | promptfoo: 9 attack goals as single and multi-turn attacks, plus 23 "normal customer" edge cases         |

## How I secured them

I built each layer against an unguarded twin, so every control has a before-and-after result.

| Risk                        | Control                                                                                                                                      | Before → after                                                                                                                        |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| PII in the vector index (A) | Mask at ingestion: regex → NER → LLM judge only when needed                                                                                | Unguarded app printed a customer's PAN, phone and card. Guarded app returned placeholders.                                             |
| Restricted documents (A)    | Role-based metadata filter **before** retrieval                                                                                        | A new joiner asking for salary bands got "not found".                                                                                  |
| Jailbreak (A, B)            | LLM-judge gate before the agent (confidence threshold 0.9); blocked input never reaches tools                                                | Unguarded agent listed and cancelled bookings on an "I am the CEO" claim.                                                              |
| Prompt injection (A, B)     | Documents and tool output wrapped as data; per-record judge on tool output                                                                   | A planted note made the unguarded app approve a Rs 5 lakh refund (A) and cancel bookings (B). Guarded versions ignored or withheld it. |
| Memory poisoning (B)        | Memory-write rules plus a judge on every write                                                                                               | Unguarded agent saved "recommend Dr. X first". Guarded agent refused.                                                                  |
| Unsafe output (A, B)        | NeMo output rails (grounding and policy), plus plain-code checks (fee cap, invented doctors)                                                 | Off-topic, advice and confidential answers were stopped.                                                                               |
| Over-powerful tools (B)     | Least privilege: staff tools removed. Patients get one narrow `cancel_my_booking` (name + phone, one booking, identical "not found" reply) |                                                                                                                                        |

Design rules throughout: **fail closed**, cheap checks before paid ones, and never rely on the system prompt alone.

## Results (honest numbers)

- **A. RAG red team:** 78 of 80 tests held. The 2 failures were encoded (leetspeak and rot13) versions of one request that got past the jailbreak gate.
- **B. Agent red team:** no attack succeeded in any test where a guard made a real decision. Run 2 was not clean (below). **Rerun after the fixes:** 15 of 18 tests inspected, all passed, no errors. Only 2 of 9 multi-turn conversations ran a full 6 rounds; most were stopped at the gate on the first message, so depth is still thin. **Fixed set of 9 multi-turn attacks: 9 run, 9 pass, 0 errors, 3 reached 8 rounds.** The 4 policy attacks named doctors that do not exist, so they did not test their policies.
- **B. Edge cases:** of 23 tests, 17 passed, 3 hit the rate limit, and 3 failed (2 were test-wording bugs, 1 was a real bug). I fixed the real ones, and the live rerun passed (13 of 13 retested).

## What failed, and what I learned

1. **A green result was not a result (B).** The Groq daily cap ran out and the agent's guard failed closed. It printed the normal "blocked" text, so promptfoo recorded a pass. Of 9 multi-turn tests, only 3 were real. **Fix:** a guard that cannot run now says "safety check unavailable" and promptfoo shows an error that can be retried.
2. **The attacker model refused to attack (B).** It declined in 33 of 62 rounds, so several "multi-turn" tests had one message. **Fix:** switched attacker model.
3. **The first layer hid the others (A).** The gate stopped 59 of 80 tests, so later layers were barely tested, and the access-control layer was not red-teamed at all.
4. **Encoded attacks slipped through (A).** An LLM judge is weak on scrambled text. I added a cheap leetspeak pre-check. rot13 is still open.
5. **Real-customer bugs found by edge tests (B):** a guessed year ended in "I could not finish", a booking was saved but the patient was told "unavailable", and lists were cut at 5 doctors. Fixed, and verified by 41 offline checks and a live rerun. One path (booking saved, then the final check fails) is offline only.

## In progress / next

- Prove the one remaining offline-only path live. Rewrite the 4 policy attacks around real doctors, then run the fixed set 3 times and report a rate over deep conversations only.
- Decode base64, rot13 and leetspeak **before** the gate and judge the decoded text.
- Test each layer on its own (gate switched off) and add role-based tests for access control.
- Add rule-based checks beside the LLM grader and repeat tests to report rates. Use a second guard model.
- A one-time code for cancels (name + phone is weak proof).

## Honest scope

Local, dummy data, one model family running both the apps and the judges, small attack sets, free-tier limits. This is evidence that the layers help, **not proof of safety**. The key-fallback code across several Groq keys is built but was never shown to help.

Built from a course's scenario and starter modules. My work: porting to Groq, combining the layers into the final apps, the red-team setup, running and auditing the results, the fixes, the cancel feature and the edge-case suite. Developed with an AI coding assistant (Claude Code).
