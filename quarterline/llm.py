"""One door to the model. Replies and vectors are cached, so an eval reruns without a model.

Default: a local Ollama. Set QL_BASE_URL and QL_API_KEY for any OpenAI-compatible endpoint instead.
"""
import hashlib
import json
import os
import pathlib
import sqlite3
import time
import urllib.error
import urllib.request

import numpy as np

from .data import ROOT

OLLAMA = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.getenv("QL_MODEL", "qwen3.5:4b")
EMBED_MODEL = os.getenv("QL_EMBED_MODEL", "nomic-embed-text")
EXTRACT_MODEL = os.getenv("QL_EXTRACT_MODEL", "qwen3.5:4b")  # the graph's model, also when answers are hosted
CACHE = pathlib.Path(os.getenv("QL_CACHE") or ROOT / "cache")


def _db(name):
    CACHE.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(CACHE / name, timeout=60)
    db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v BLOB)")
    return db


def _key(*parts):
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def _post(url, body, headers=None):
    request = urllib.request.Request(url, json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "User-Agent": "quarterline/1.0",  # hosted APIs refuse urllib's
                                      **(headers or {})})
    with urllib.request.urlopen(request, timeout=600) as reply:
        return json.load(reply)


def _generate(model, system, user, max_tokens, context):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    base = os.getenv("QL_BASE_URL")
    if base:
        extra = {"reasoning_effort": os.environ["QL_REASONING"]} if os.getenv("QL_REASONING") else {}
        for wait in (8, 15, 25, 0):  # a free hosted tier limits tokens per minute: wait and try again
            try:
                out = _post(base.rstrip("/") + "/chat/completions",
                            {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens, **extra},
                            {"Authorization": f"Bearer {os.environ['QL_API_KEY']}"})
                break
            except urllib.error.HTTPError as error:
                if error.code != 429 or not wait:
                    raise
                time.sleep(wait)
        return (out["choices"][0]["message"]["content"] or "", out["usage"]["prompt_tokens"],
                out["usage"]["completion_tokens"])
    out = _post(OLLAMA + "/api/chat", {
        "model": model, "messages": messages, "stream": False, "think": False, "keep_alive": "30m",
        "options": {"temperature": 0, "seed": 0, "num_ctx": context, "num_predict": max_tokens}})
    return out["message"]["content"], out.get("prompt_eval_count", 0), out.get("eval_count", 0)


def chat(system, user, max_tokens=400, context=12288, model=MODEL):
    """Return {"text", "prompt_tokens", "output_tokens", "seconds"}; seconds is from the first, real run."""
    db, key = _db("llm.sqlite"), _key(model, system, user, max_tokens)
    row = db.execute("SELECT v FROM c WHERE k=?", (key,)).fetchone()
    if row:
        db.close()
        return json.loads(row[0])
    start = time.perf_counter()
    text, prompt_tokens, output_tokens = _generate(model, system, user, max_tokens, context)
    result = {"text": text, "prompt_tokens": prompt_tokens, "output_tokens": output_tokens,
              "seconds": round(time.perf_counter() - start, 3)}
    with db:
        db.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (key, json.dumps(result)))
    db.close()
    return result


def embed(texts, query=False):
    """Unit vectors, one row per text."""
    texts = [("search_query: " if query else "search_document: ") + t for t in texts]
    db = _db("embed.sqlite")
    keys = [_key(EMBED_MODEL, t) for t in texts]
    have = {}
    for i in range(0, len(keys), 900):
        part = keys[i:i + 900]
        have.update(db.execute(f"SELECT k, v FROM c WHERE k IN ({','.join('?' * len(part))})", part))
    missing = list({k: t for k, t in zip(keys, texts) if k not in have}.items())
    for i in range(0, len(missing), 64):
        part = missing[i:i + 64]
        out = _post(OLLAMA + "/api/embed", {"model": EMBED_MODEL, "input": [t for _, t in part], "keep_alive": "30m"})
        with db:
            for (key, _), vector in zip(part, out["embeddings"]):
                vector = np.asarray(vector, np.float32)
                have[key] = (vector / (np.linalg.norm(vector) or 1)).tobytes()
                db.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (key, have[key]))
    db.close()
    return np.stack([np.frombuffer(have[k], np.float32) for k in keys])
