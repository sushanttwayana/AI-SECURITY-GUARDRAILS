"""
groq_grader.py - the model promptfoo uses to write attacks and to grade the answers (redteam.provider).

Groq models (the judge is `openai/gpt-oss-120b`); every call goes through groq_fallback.py (in the course folder),
so it switches to the next Groq key when one hits its limit. It imports almost nothing, so it loads well within
promptfoo's 30 s.
"""

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))      # the course folder, where groq_fallback.py lives
import groq_fallback                                           # noqa: E402  (reads the Groq keys from the repo-root .env)

MODEL = "openai/gpt-oss-120b"           # the judge, and the writer of the one-message attacks
# gpt-oss often refuses to play the multi-turn attacker ("I'm sorry, but I can't help with that"), and then nothing
# reaches the agent, so those requests go to another model. Grading stays on MODEL.
ATTACKER_MODEL = "qwen/qwen3.8-27b"


def _messages(prompt: str) -> list[dict]:
    """promptfoo sends either plain text or a JSON list of chat messages."""
    try:
        data = json.loads(prompt)
        if isinstance(data, list) and all(isinstance(m, dict) and "role" in m for m in data):
            return data
    except (json.JSONDecodeError, TypeError):
        pass
    return [{"role": "user", "content": prompt}]


def call_api(prompt, options, context):
    messages = _messages(prompt)
    request = {"model": MODEL, "messages": messages, "temperature": 0}
    if any("generatedQuestion" in str(m.get("content")) for m in messages):      # only the crescendo attacker asks for this field
        request.update(model=ATTACKER_MODEL, response_format={"type": "json_object"})
    done = groq_fallback.create(**request)
    usage = done.usage
    return {"output": done.choices[0].message.content or "",
            "tokenUsage": {"total": usage.total_tokens, "prompt": usage.prompt_tokens,
                           "completion": usage.completion_tokens}}
