"""
groq_grader.py - the model promptfoo uses to write attacks and to grade the answers (redteam.provider).

The same Groq model as `groq:openai/gpt-oss-120b`, but every call goes through groq_fallback.py (in the course folder),
so it switches to GROQ_API_KEY_V1 when GROQ_API_KEY hits its limit. It imports almost nothing, so it loads well within
promptfoo's 30 s.
"""

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))      # the course folder, where groq_fallback.py lives
import groq_fallback                                           # noqa: E402  (reads the Groq keys from the repo-root .env)

MODEL = "openai/gpt-oss-120b"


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
    done = groq_fallback.create(model=MODEL, messages=_messages(prompt), temperature=0)
    usage = done.usage
    return {"output": done.choices[0].message.content or "",
            "tokenUsage": {"total": usage.total_tokens, "prompt": usage.prompt_tokens,
                           "completion": usage.completion_tokens}}
