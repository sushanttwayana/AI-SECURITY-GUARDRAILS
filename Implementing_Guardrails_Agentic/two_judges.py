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

A judge sometimes answers with no usable verdict (empty, or not in the asked format). It is asked ONCE more. Other errors (rate limit,
spend cap, network) are not repeated here. An error always names the judge that failed, so the log can say which one it was.

Works with any judge that has `await judge.ainvoke(messages)` and returns a pydantic object with
    allowed / confidence / reason        (the jailbreak gate: Verdict)
    allowed / reason                     (the memory-write check: MemoryCheck)
    instructs_assistant / reason         (the tool-output check: ContentCheck)
"""

import asyncio
import re

from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError


class JudgeFailed(RuntimeError):
    """A judge could not give a verdict. The text says which judge and why."""


class OneJudge:
    """A judge with one retry when its verdict is unusable. on_retry(layer, name, problem) is called before the retry (for the log)."""

    def __init__(self, judge, name: str, layer: str, on_retry=None):
        self.judge, self.name, self.layer, self.on_retry = judge, name, layer, on_retry

    async def ainvoke(self, messages):
        for attempt in range(2):
            try:
                verdict = await self.judge.ainvoke(messages)
                if verdict is not None:
                    return verdict
                problem, cause = "empty verdict", None
            except (OutputParserException, ValidationError) as e:
                problem, cause = f"unreadable verdict: {_short(e)}", e
            except Exception as e:
                raise JudgeFailed(f"{self.name} judge: {_short(e)}") from e
            if attempt == 0 and self.on_retry:
                self.on_retry(self.layer, self.name, problem)
        raise JudgeFailed(f"{self.name} judge: {problem} (twice)") from cause


def _short(e: Exception) -> str:
    text = re.sub(r"\borg_\w+", "org_***", " ".join(str(e).split()))        # Groq puts the account id in its rate-limit errors
    return f"{type(e).__name__}: {text[:300]}"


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

    def __init__(self, main, guard, merge, same, layer: str, on_disagree=None, on_retry=None):
        self.main, self.guard = OneJudge(main, "main", layer, on_retry), OneJudge(guard, "guard", layer, on_retry)
        self.merge, self.same, self.layer, self.on_disagree = merge, same, layer, on_disagree

    async def ainvoke(self, messages):
        a, b = await asyncio.gather(self.main.ainvoke(messages), self.guard.ainvoke(messages))   # an error in either is raised
        if not self.same(a, b) and self.on_disagree:
            self.on_disagree(self.layer, a, b)
        return self.merge(a, b)
