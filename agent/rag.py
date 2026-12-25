"""Lightweight local RAG over data/policy.md using section chunking and TF-IDF."""

from collections import Counter
import math
from pathlib import Path
import re
from typing import Any

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent.parent / "data" / "policy.md"

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer with simple plural normalization."""
    tokens = _TOKEN_RE.findall(text.lower())
    normalized: list[str] = []
    for tok in tokens:
        if len(tok) > 3 and tok.endswith("s"):
            normalized.append(tok[:-1])
        normalized.append(tok)
    return normalized


def load_policy_chunks(policy_path: str | Path = DEFAULT_POLICY_PATH) -> list[dict[str, str]]:
    """Split a markdown policy document into section-level chunks."""
    text = Path(policy_path).read_text(encoding="utf-8")
    sections = re.split(r"(?m)^##\s+", text)

    chunks: list[dict[str, str]] = []
    for idx, section in enumerate(sections):
        cleaned = section.strip()
        if not cleaned:
            continue
        lines = cleaned.splitlines()
        title = lines[0].lstrip("#").strip()
        body = "\n".join(lines[1:]).strip()
        chunks.append(
            {
                "id": f"section-{idx}",
                "title": title,
                "content": cleaned if idx == 0 else f"## {title}\n{body}",
            }
        )
    return chunks


def search_policy(
    query: str,
    top_k: int = 3,
    policy_path: str | Path = DEFAULT_POLICY_PATH,
) -> list[dict[str, Any]]:
    """Return the top-k most relevant policy sections for a query using TF-IDF cosine similarity."""
    clean_query = query.strip()
    if not clean_query:
        return []

    chunks = load_policy_chunks(policy_path)
    if not chunks:
        return []

    doc_tokens = [_tokenize(chunk["content"]) for chunk in chunks]
    num_docs = len(doc_tokens)

    df: Counter[str] = Counter()
    for tokens in doc_tokens:
        df.update(set(tokens))

    idf = {
        term: math.log((num_docs + 1) / (freq + 1)) + 1.0
        for term, freq in df.items()
    }

    def _tfidf_vector(tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        total = len(tokens) or 1
        return {
            term: (count / total) * idf.get(term, 1.0)
            for term, count in counts.items()
            if term in idf
        }

    def _cosine(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
        if not vec_a or not vec_b:
            return 0.0
        dot = sum(val * vec_b.get(term, 0.0) for term, val in vec_a.items())
        norm_a = math.sqrt(sum(val * val for val in vec_a.values()))
        norm_b = math.sqrt(sum(val * val for val in vec_b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    query_vec = _tfidf_vector(_tokenize(clean_query))
    scored: list[tuple[float, dict[str, str]]] = []
    for chunk, tokens in zip(chunks, doc_tokens):
        score = _cosine(query_vec, _tfidf_vector(tokens))
        scored.append((score, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    results = [
        {
            "id": chunk["id"],
            "title": chunk["title"],
            "score": round(score, 4),
            "content": chunk["content"],
        }
        for score, chunk in scored[:top_k]
        if score > 0.0
    ]
    return results
