"""
groq_fallback.py - four Groq keys: GROQ_API_KEY first, then GROQ_API_KEY_V1, then GROQ_API_KEY_V2, then GROQ_API_KEY_V3, each when the one before hits its limit.

Why?
    Groq's free tier allows about 8000 tokens a minute and 200000 a day per account. A red team run needs a lot of
    calls, so when Groq answers "429 rate limit" with one key, the same call is sent again with the next key.
    The limits are per account, so a backup key only helps if it belongs to another account.

Who uses it?
    Every app of this: the agent and its judges          -> chat()
    Copied from the RAG course. parse(), create() and register_nemo_provider() are the same as there.

The keys are read from the .env in the repo root (one folder above this one).

The key values are never printed.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

GROQ_URL = "https://api.groq.com/openai/v1"
KEY_NAMES = ["GROQ_API_KEY", "GROQ_API_KEY_V1", "GROQ_API_KEY_V2", "GROQ_API_KEY_V3"]     # in the order they are tried
QUICK_RETRIES = 1        # main key: retry once, then switch keys instead of waiting
LAST_RETRIES = 6         # last key: nothing to switch to, so wait and retry longer


def _keys() -> list[str]:
    keys = [os.environ[name] for name in KEY_NAMES if os.environ.get(name)]
    if not keys:
        raise RuntimeError("No Groq key found: set GROQ_API_KEY in the project .env")
    return keys


def _retries(i: int, keys: list) -> int:
    return LAST_RETRIES if i == len(keys) - 1 else QUICK_RETRIES


# ---------------- LangChain (the jailbreak gate) ----------------
def chat(model: str, build=lambda llm: llm, **kwargs):
    """A ChatOpenAI on Groq per key, joined with LangChain's with_fallbacks.
    `build` is applied to each one first, e.g. lambda llm: llm.with_structured_output(Verdict)."""
    from langchain_openai import ChatOpenAI
    keys = _keys()
    kwargs.setdefault("timeout", 60)                  # seconds: do not hang when the network drops
    runnables = [build(ChatOpenAI(model=model, base_url=GROQ_URL, api_key=key, max_retries=_retries(i, keys), **kwargs))
                 for i, key in enumerate(keys)]
    if len(runnables) == 1:
        return runnables[0]
    return runnables[0].with_fallbacks(runnables[1:], exceptions_to_handle=(RateLimitError,))


# ---------------- plain OpenAI client (PII judge, promptfoo grader) ----------------
def _with_fallback(call):
    keys = _keys()
    for i, key in enumerate(keys):
        try:
            return call(OpenAI(base_url=GROQ_URL, api_key=key, timeout=60, max_retries=_retries(i, keys)))
        except RateLimitError:
            if i == len(keys) - 1:
                raise


def parse(**kwargs):
    """client.chat.completions.parse(...) with the key fallback (structured output)."""
    return _with_fallback(lambda client: client.chat.completions.parse(**kwargs))


def create(**kwargs):
    """client.chat.completions.create(...) with the key fallback."""
    return _with_fallback(lambda client: client.chat.completions.create(**kwargs))


# ---------------- NeMo Guardrails (answer model and both judges) ----------------
_nemo_registered = False


def register_nemo_provider():
    """Adds the engine name `groq_fallback` to NeMo. Call it before LLMRails(...) is created."""
    global _nemo_registered
    if _nemo_registered:
        return
    from groq import RateLimitError as GroqRateLimitError
    from langchain_groq import ChatGroq
    from nemoguardrails.llm.providers import register_chat_provider

    class ChatGroqFallback(ChatGroq):
        """ChatGroq that repeats a rate-limited call with the next key."""

        def _backups(self):
            keys = _keys()
            for i, key in enumerate(keys[1:], start=1):
                yield ChatGroq(model=self.model_name, temperature=self.temperature, max_tokens=self.max_tokens,
                               api_key=key, max_retries=_retries(i, keys))

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            try:
                return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
            except GroqRateLimitError as first:
                error = first
                for backup in self._backups():
                    try:
                        return backup._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
                    except GroqRateLimitError as e:
                        error = e
                raise error

        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            try:
                return await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)
            except GroqRateLimitError as first:
                error = first
                for backup in self._backups():
                    try:
                        return await backup._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)
                    except GroqRateLimitError as e:
                        error = e
                raise error

    register_chat_provider("groq_fallback", ChatGroqFallback)
    _nemo_registered = True
