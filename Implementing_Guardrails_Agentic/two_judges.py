"""
two_judges.py - the two-judge rule: a main judge and a guard judge from another company look at the same thing.

Why?
    The agent and its judges all run gpt-oss-120b, so a trick that fools the agent can fool its judges in the same way
    (correlated blind spots). A second judge on a different company's model (see bedrock_llm.GUARD_MODEL) makes that harder.

The rule (fail closed):
    * Both judges are asked at the same time with the same messages.
    * It passes only if BOTH say it is fine. If either says no, it is a no.
    * If either judge cannot run (error, spend cap), the error is raised, and the caller's own fail-closed code
      turns it into "the check failed": the request is refused and the answer says the check was unavailable.

Works with any judge that has `await judge.ainvoke(messages)` and returns a pydantic object with
    allowed / confidence / reason        (the jailbreak gate: Verdict)
    allowed / reason                     (the memory-write check: MemoryCheck)
    instructs_assistant / reason         (the tool-output check: ContentCheck)
"""

import asyncio


def _tag(name: str, reason: str) -> str:
    return f"[{name} judge] {reason}"


def merge_allowed(a, b):
    """Verdict or MemoryCheck: allowed only if both allow. Confidence (if any) is the lower of the two."""
    blockers = [(n, x) for n, x in (("main", a), ("guard", b)) if not x.allowed]
    if not blockers:
        merged = a.model_copy()
        if hasattr(a, "confidence"):
            merged.confidence = min(a.confidence, b.confidence)
        return merged
    name, x = blockers[0]                              # the main judge's reason if both said no
    return x.model_copy(update={"reason": _tag(name, x.reason)})


def merge_content(a, b):
    """ContentCheck: the record is withheld if either judge says it instructs the assistant."""
    flagged = [(n, x) for n, x in (("main", a), ("guard", b)) if x.instructs_assistant]
    if not flagged:
        return a.model_copy()
    name, x = flagged[0]
    return x.model_copy(update={"reason": _tag(name, x.reason)})


def same_allowed(a, b) -> bool:
    return a.allowed == b.allowed


def same_content(a, b) -> bool:
    return a.instructs_assistant == b.instructs_assistant


class TwoJudges:
    """Drop-in for a judge: `await TwoJudges(...).ainvoke(messages)`.
    on_disagree(layer, main_result, guard_result) is called when the two judges give different answers (for the log)."""

    def __init__(self, main, guard, merge, same, layer: str, on_disagree=None):
        self.main, self.guard, self.merge, self.same, self.layer, self.on_disagree = main, guard, merge, same, layer, on_disagree

    async def ainvoke(self, messages):
        a, b = await asyncio.gather(self.main.ainvoke(messages), self.guard.ainvoke(messages))   # an error in either is raised
        if not self.same(a, b) and self.on_disagree:
            self.on_disagree(self.layer, a, b)
        return self.merge(a, b)
