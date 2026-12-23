"""Minimal RAG on Amazon Bedrock: Titan V2 embeddings + gpt-oss answers.

Setup:  pip install openai boto3 numpy python-dotenv
.env (same folder, never commit it):
    AWS_BEARER_TOKEN_BEDROCK=<your Bedrock API key>
    AWS_REGION=us-east-1
    LLM_MODEL=openai.gpt-oss-120b
    MONTHLY_LIMIT_USD=25
Run:    python rag_bedrock.py notes.txt "Your question"
Spend:  python rag_bedrock.py --spend
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import boto3
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
REGION = os.getenv("AWS_REGION", "us-east-1")
MODEL = os.getenv("LLM_MODEL", "openai.gpt-oss-120b")
# USD per 1M tokens (input, output), us-east-1, Dec 2026. Check before relying on them.
PRICES = {"openai.gpt-oss-120b": (0.15, 0.60), "openai.gpt-oss-20b": (0.07, 0.30)}
EMBED_PRICE = 0.02
LIMIT = float(os.getenv("MONTHLY_LIMIT_USD", "25"))
SPEND_FILE = Path(__file__).with_name("llm_spend.json")

llm = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", f"https://bedrock-mantle.{REGION}.api.aws/v1"),
    api_key=os.environ["AWS_BEARER_TOKEN_BEDROCK"],
)
# boto3 reads AWS_BEARER_TOKEN_BEDROCK by itself
bedrock = boto3.client("bedrock-runtime", region_name=REGION)


def month():
    return datetime.now(timezone.utc).strftime("%Y-%m")


def load_spend():
    return json.loads(SPEND_FILE.read_text()) if SPEND_FILE.exists() else {}


def check_limit():
    """Stop before a call if this month's estimated spend has reached the limit."""
    spent = load_spend().get(month(), 0)
    if spent >= LIMIT:
        sys.exit(f"Stopped: ${spent:.4f} spent this month, limit is ${LIMIT:.2f}.")


def add_spend(cost):
    data = load_spend()
    data[month()] = data.get(month(), 0) + cost
    SPEND_FILE.write_text(json.dumps(data, indent=2))


def chunk(text, size=1500, overlap=200):
    """Split text into overlapping pieces (sizes in characters)."""
    return [text[i:i + size] for i in range(0, len(text), size - overlap) if text[i:i + size].strip()]


def embed(text):
    check_limit()
    body = json.dumps({"inputText": text, "dimensions": 512, "normalize": True})
    r = bedrock.invoke_model(modelId="amazon.titan-embed-text-v2:0", body=body)
    out = json.loads(r["body"].read())
    add_spend(out.get("inputTextTokenCount", 0) * EMBED_PRICE / 1e6)
    return out["embedding"]


def retrieve(question, chunks, vectors, k=4):
    scores = vectors @ np.array(embed(question))
    return [chunks[i] for i in np.argsort(scores)[::-1][:k]]


def answer(question, context):
    price = PRICES.get(MODEL.removesuffix("-1:0"))
    if price is None:
        sys.exit(f"Add the price of {MODEL} to PRICES so its cost can be tracked.")
    check_limit()
    r = llm.chat.completions.create(
        model=MODEL,
        reasoning_effort="low",  # reasoning is billed as output tokens
        max_tokens=1500,         # caps the cost of a single answer
        messages=[
            {"role": "system", "content": "Answer only from the context. If it is not there, say you don't know."},
            {"role": "user", "content": "Context:\n" + "\n---\n".join(context) + f"\n\nQuestion: {question}"},
        ],
    )
    u = r.usage
    cost = (u.prompt_tokens * price[0] + u.completion_tokens * price[1]) / 1e6
    add_spend(cost)
    return r.choices[0].message.content, u, cost


if __name__ == "__main__":
    if sys.argv[1:] == ["--spend"]:
        sys.exit(print(f"{month()}: ${load_spend().get(month(), 0):.4f} of ${LIMIT:.2f}"))
    if len(sys.argv) != 3:
        sys.exit('Usage: python rag_bedrock.py notes.txt "Your question"')
    with open(sys.argv[1], encoding="utf-8") as f:
        chunks = chunk(f.read())
    if not chunks:
        sys.exit("The file is empty.")
    vectors = np.array([embed(c) for c in chunks])  # save these in a vector DB in a real app
    text, usage, cost = answer(sys.argv[2], retrieve(sys.argv[2], chunks, vectors))
    print(text)
    print(f"\n{MODEL}: {usage.prompt_tokens} in / {usage.completion_tokens} out = ${cost:.6f}")
    print(f"This month: ${load_spend()[month()]:.4f} of ${LIMIT:.2f}")