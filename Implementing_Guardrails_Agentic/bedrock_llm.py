"""
bedrock_llm.py - AWS Bedrock as (1) the backup when every Groq key is rate limited and (2) the home of the second guard model.

Why?
    Groq's free tier runs out (100 requests a day per account on gpt-oss-120b). Instead of failing, the call is repeated on Bedrock
    with the SAME model (openai.gpt-oss-120b). The second guard model (GUARD_MODEL, a different company's model) also runs here,
    so a trick that fools the agent's model does not automatically fool the guard.

Cost control (every Bedrock call goes through it):
    * Spend is added up in llm_spend.json (next to this file, git-ignored), per month.
    * A call is refused (BudgetExceeded) once the month's spend reaches the limit. A refused call counts as "safety check could
      not run": the agent fails closed and says so (it never lets the request through).
    * Prices are listed in PRICES. A model that is not listed is refused, so no cost goes untracked.

Settings (all in the repo-root .env, already there except GUARD_MODEL, which has a default):
    AWS_BEARER_TOKEN_BEDROCK   the Bedrock API key (never printed)
    AWS_REGION                 default us-east-1
    LLM_MODEL                  the Bedrock twin of the Groq model, default openai.gpt-oss-120b
    MONTHLY_LIMIT_USD          the spend limit (default 10). BEDROCK_BUDGET_USD overrides it, e.g. 5 while testing.
    GUARD_MODEL                the second guard model, default google.gemma-3-27b-it (Google, a different company than the agent)
"""

import json
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

REGION = os.getenv("AWS_REGION", "us-east-1")
BASE_URL = os.getenv("LLM_BASE_URL", f"https://bedrock-mantle.{REGION}.api.aws/v1")
LIMIT = float(os.getenv("BEDROCK_BUDGET_USD") or os.getenv("MONTHLY_LIMIT_USD") or "10")
SPEND_FILE = Path(__file__).with_name("llm_spend.json")

# The Groq model name -> its twin on Bedrock. Only the agent's model has one; the attacker model (qwen) does not.
TWINS = {"openai/gpt-oss-120b": os.getenv("LLM_MODEL", "openai.gpt-oss-120b")}
GUARD_MODEL = os.getenv("GUARD_MODEL", "google.gemma-3-27b-it")

# USD per 1M tokens (input, output), us-east-1. From the pricing notes of this project: check them before relying on them.
PRICES = {
    "openai.gpt-oss-120b": (0.15, 0.60),
    "openai.gpt-oss-20b": (0.07, 0.30),
    # Gemma 3 27B: rounded UP from the other-region list prices ($0.24 to $0.28 in, $0.39 to $0.46 out); not checked for us-east-1.
    # Over-counting keeps the spend cap safe. (Gemma 4 is listed but is not served on this route: "isn't supported on this route".)
    "google.gemma-3-27b-it": (0.30, 0.50),
}
UNKNOWN_USAGE = (2000, 600)       # tokens charged when a reply carries no usage numbers (a safe over-estimate)

_lock = threading.Lock()


class BudgetExceeded(RuntimeError):
    """The month's Bedrock spend has reached the limit. Nothing was sent."""


def available() -> bool:
    return bool(os.environ.get("AWS_BEARER_TOKEN_BEDROCK"))


def _month() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


@contextmanager
def _spend_lock():
    """One user of the spend file at a time: threads (_lock) and other programs (an operating-system lock on llm_spend.json.lock,
    which the system releases by itself if a program crashes)."""
    with _lock, open(f"{SPEND_FILE}.lock", "a+b") as f:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)       # waits up to 10 seconds, then raises
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def spent() -> float:
    with _spend_lock():
        data = json.loads(SPEND_FILE.read_text()) if SPEND_FILE.exists() else {}
    return float(data.get(_month(), 0))


def check_limit() -> None:
    now = spent()
    if now >= LIMIT:
        raise BudgetExceeded(f"Bedrock spend ${now:.4f} has reached the limit ${LIMIT:.2f}")


def add_spend(model: str, tokens_in: int, tokens_out: int) -> float:
    price_in, price_out = PRICES[model]
    cost = (tokens_in * price_in + tokens_out * price_out) / 1e6
    with _spend_lock():
        data = json.loads(SPEND_FILE.read_text()) if SPEND_FILE.exists() else {}
        data[_month()] = round(float(data.get(_month(), 0)) + cost, 8)
        new = Path(f"{SPEND_FILE}.tmp")
        new.write_text(json.dumps(data, indent=2))
        for attempt in range(50):                               # Windows refuses the swap while e.g. a virus scanner reads the file
            try:
                os.replace(new, SPEND_FILE)                     # swapped in one step: a crash never leaves a half-written file
                break
            except PermissionError:
                if attempt == 49:
                    raise
                time.sleep(0.05)
    return cost


def _price_check(model: str) -> None:
    if model not in PRICES:
        raise ValueError(f"Add the price of {model} to PRICES in bedrock_llm.py so its cost can be tracked.")


def _tracker(model: str):
    """A LangChain callback: refuses the call over the limit, then adds up what it cost."""
    from langchain_core.callbacks import BaseCallbackHandler

    class SpendTracker(BaseCallbackHandler):
        raise_error = True          # so BudgetExceeded stops the call instead of being logged and ignored

        def on_chat_model_start(self, serialized, messages, **kwargs):
            check_limit()

        def on_llm_end(self, response, **kwargs):
            tokens_in = tokens_out = 0
            for generations in response.generations:
                for g in generations:
                    usage = getattr(getattr(g, "message", None), "usage_metadata", None) or {}
                    tokens_in += usage.get("input_tokens", 0)
                    tokens_out += usage.get("output_tokens", 0)
            if not (tokens_in or tokens_out):
                usage = (response.llm_output or {}).get("token_usage") or {}
                tokens_in, tokens_out = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
            if not (tokens_in or tokens_out):
                tokens_in, tokens_out = UNKNOWN_USAGE
            add_spend(model, tokens_in, tokens_out)

    return SpendTracker()


def chat_model(model: str, **kwargs):
    """A LangChain ChatOpenAI for one Bedrock model, with the spend cap. kwargs: temperature, max_tokens, timeout..."""
    from langchain_openai import ChatOpenAI
    _price_check(model)
    kwargs.setdefault("timeout", 60)
    kwargs.setdefault("max_retries", 1)

    class BedrockChat(ChatOpenAI):
        """Same as ChatOpenAI, but structured output uses what works for each model on Bedrock (measured):
        gpt-oss-120b: tool calling. Its JSON-schema mode puts stray text in front of the JSON, which breaks the parser.
        Gemma: JSON-schema mode AND the format written in the prompt. With tool calling it often ran to the token limit and
        returned nothing (2 of 12 usable on three normal messages; 12 of 12 this way, and much faster)."""

        def with_structured_output(self, schema, *, method=None, include_raw=False, **kw):
            from langchain_core.runnables import RunnableLambda
            gemma = model.startswith("google.gemma")
            chain = super().with_structured_output(schema, method=method or ("json_schema" if gemma else "function_calling"),
                                                   include_raw=True, **kw)
            if gemma:
                chain = RunnableLambda(lambda messages: add_format(schema, messages)) | chain
            return chain if include_raw else chain | RunnableLambda(lambda reply: read_verdict(schema, reply))

    return BedrockChat(model=model, base_url=BASE_URL, api_key=os.environ["AWS_BEARER_TOKEN_BEDROCK"],
                       callbacks=[_tracker(model)], **kwargs)


def add_format(schema, messages):
    """The same messages, with the wanted JSON described at the end of the system message (never in the untrusted message)."""
    from langchain_core.messages import SystemMessage, convert_to_messages
    example = {bool: "true or false", float: "a number from 0.0 to 1.0", str: '"one short sentence"'}
    fields = ", ".join(f'"{name}": {example[f.annotation]}' for name, f in schema.model_fields.items())
    text = f"Answer with ONLY this JSON, nothing else: {{{fields}}}"
    first, *rest = convert_to_messages(messages)
    if not isinstance(first, SystemMessage):
        return [SystemMessage(text), first, *rest]
    return [SystemMessage(f"{first.content}\n\n{text}"), *rest]


def read_verdict(schema, reply: dict):
    """The parsed answer of a structured-output call. gpt-oss-120b on Bedrock often skips the tool call and writes the same JSON as
    plain text (18 of 24 calls in our test). That is accepted only if the WHOLE text is valid JSON for the schema; else None."""
    if reply["parsing_error"]:
        raise reply["parsing_error"]
    if reply["parsed"] is not None:
        return reply["parsed"]
    try:
        return schema.model_validate_json(str(reply["raw"].content).strip())
    except ValueError:                                  # empty, or anything else than exactly that JSON
        return None


def twin(groq_model: str, **kwargs):
    """The Bedrock twin of a Groq model as a LangChain model, or None (no twin, or no Bedrock key)."""
    bedrock_model = TWINS.get(groq_model)
    if bedrock_model is None or not available():
        return None
    return chat_model(bedrock_model, **kwargs)


def guard_chat(**kwargs):
    """The second guard model (a different company's model than the agent) as a LangChain model."""
    if not available():
        raise RuntimeError("No Bedrock key (AWS_BEARER_TOKEN_BEDROCK) in the project .env, so the second guard cannot run")
    return chat_model(GUARD_MODEL, **kwargs)


def plain_call(groq_model: str, method: str, **kwargs):
    """client.chat.completions.<method>(...) on the Bedrock twin, with the spend cap (used by the plain-client fallback)."""
    from openai import OpenAI
    bedrock_model = TWINS[groq_model]
    _price_check(bedrock_model)
    check_limit()
    client = OpenAI(base_url=BASE_URL, api_key=os.environ["AWS_BEARER_TOKEN_BEDROCK"], timeout=60, max_retries=1)
    kwargs["model"] = bedrock_model
    result = getattr(client.chat.completions, method)(**kwargs)
    usage = getattr(result, "usage", None)
    add_spend(bedrock_model, *(usage.prompt_tokens, usage.completion_tokens) if usage else UNKNOWN_USAGE)
    return result
