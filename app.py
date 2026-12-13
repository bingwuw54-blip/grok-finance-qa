#!/usr/bin/env python3
"""Citation-grounded QA over local documents using the Grok API.

Retrieve top-k chunks with a pure-Python TF-IDF scorer, then ask a Grok model to
answer only from those chunks and cite them as [1], [2], ...
"""

import argparse
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

import requests

API_URL = "https://api.x.ai/v1/chat/completions"
WORD_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def load_documents(docs_dir: Path) -> list[tuple[str, str]]:
    files = sorted(list(docs_dir.glob("*.md")) + list(docs_dir.glob("*.txt")))
    if not files:
        sys.exit(f"No .md or .txt documents found in {docs_dir}")
    return [(f.name, f.read_text(encoding="utf-8")) for f in files]


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
    return [c for c in chunks if c]


def build_chunks(docs: list[tuple[str, str]], size: int, overlap: int) -> list[dict]:
    chunks = []
    for name, text in docs:
        for i, chunk in enumerate(chunk_text(text, size, overlap)):
            chunks.append({"source": name, "index": i, "text": chunk})
    return chunks


def rank(chunks: list[dict], question: str, top_k: int) -> list[dict]:
    """TF-IDF cosine similarity between the question and every chunk."""
    docs_tokens = [tokenize(c["text"]) for c in chunks]
    n_docs = len(docs_tokens)
    df = Counter()
    for tokens in docs_tokens:
        df.update(set(tokens))

    def tfidf(tokens: list[str]) -> dict[str, float]:
        tf = Counter(tokens)
        return {
            term: (count / len(tokens)) * math.log((n_docs + 1) / (df[term] + 1))
            for term, count in tf.items()
        }

    q_vec = tfidf(tokenize(question))
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

    scored = []
    for chunk, tokens in zip(chunks, docs_tokens):
        if not tokens:
            continue
        d_vec = tfidf(tokens)
        d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
        score = sum(q_vec.get(t, 0.0) * w for t, w in d_vec.items()) / (q_norm * d_norm)
        scored.append({**chunk, "score": score})

    scored.sort(key=lambda c: c["score"], reverse=True)
    return scored[:top_k]


def build_prompt(question: str, contexts: list[dict]) -> list[dict]:
    blocks = "\n\n".join(
        f"[{i}] (source: {c['source']}, chunk {c['index']})\n{c['text']}"
        for i, c in enumerate(contexts, start=1)
    )
    system = (
        "You answer questions about financial documents. Use ONLY the numbered context "
        "blocks. Cite every factual claim with the block number in square brackets, e.g. "
        "[1]. If the context does not contain the answer, say so plainly. Never invent "
        "figures; keep units and periods exactly as written."
    )
    user = f"Context:\n{blocks}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def ask_grok(messages: list[dict], model: str) -> str:
    api_key = os.environ.get("XAI_API_KEY")
    if not api_key:
        sys.exit("XAI_API_KEY is not set. Export it or load it from .env first.")
    response = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": model, "messages": messages, "temperature": 0},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", default="sample_docs", help="directory with .md/.txt files")
    parser.add_argument("--question", required=True)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--model", default="grok-4.7")
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=120)
    parser.add_argument("--dry-run", action="store_true", help="skip the API call")
    args = parser.parse_args()

    docs = load_documents(Path(args.docs))
    chunks = build_chunks(docs, args.chunk_size, args.overlap)
    contexts = rank(chunks, args.question, args.top_k)

    if args.dry_run:
        for i, c in enumerate(contexts, start=1):
            print(f"[{i}] {c['source']} chunk {c['index']} score={c['score']:.3f}")
            print(c["text"][:300], "...\n")
        return

    answer = ask_grok(build_prompt(args.question, contexts), args.model)
    print("Answer:\n" + answer.strip() + "\n")
    print("Sources:")
    for i, c in enumerate(contexts, start=1):
        snippet = " ".join(c["text"].split())[:120]
        print(f"[{i}] {c['source']} (chunk {c['index']}): \"{snippet}...\"")


if __name__ == "__main__":
    main()
