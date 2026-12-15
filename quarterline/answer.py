"""The four arms. Same model, same prompt, same token budget; only what gets into the context differs.

vector    embeddings over transcript chunks (the baseline the rules ask for)
filtered  chunks of the asked companies and quarters, hybrid ranking, spread over the quarters (strong baseline)
facts     the extracted figures as a flat list, no links, hybrid ranking
graph     figures reached by walking Company -> Call -> Metric in HydraDB
hybrid    half the budget to the graph's figures, the rest to the filtered text
"""
import functools
import time

from . import facts, graph, llm, parse
from .data import calls, chunks, tokens
from .rank import Index

ARMS = ("vector", "filtered", "facts", "graph", "hybrid")
SYSTEM = """You answer a question about company earnings calls using only the excerpts.
State each figure with its quarter, like "2021 Q1: 5.2%". Give nothing that was not asked, no explanation.
If the excerpts do not contain the answer, reply with exactly: unanswerable"""


def grouped(figures):
    """One excerpt per sentence, so a sentence with four figures does not use the budget four times.

    Sorted, so the same figures give the same excerpts whatever order the store returns them in.
    """
    by_sentence = {}
    for f in sorted(figures, key=lambda f: (f["ticker"], f["period"], f["sentence"], f["metric"], f["value"])):
        by_sentence.setdefault((f["ticker"], f["period"], f["sentence"]), []).append(f)
    out = []
    for same in by_sentence.values():
        said = "; ".join(f'{f["metric"]} = {f["value"]}' for f in same)
        out.append({**same[0], "figures": [[f["metric"], f["value"]] for f in same],
                    "text": f'{same[0]["label"]} | {said} | "{same[0]["sentence"]}"'})
    return out


def _item(call, text, **extra):
    return {"ticker": call.ticker, "period": call.period, "label": call.label, "url": call.url, "text": text, **extra}


@functools.cache
def chunk_index(split):
    items = [_item(c, f"[{c.label}] {text}") for c in calls(split) for text in chunks(c)]
    return items, Index([i["text"] for i in items])


@functools.cache
def fact_index(split):
    """Cached extraction, so this is the same set of figures the graph holds."""
    items = grouped([{**f, "ticker": c.ticker, "period": c.period, "label": c.label, "url": c.url}
                     for c in calls(split) for f in facts.of_text(c.text, c.label)])
    return items, Index([i["text"] for i in items])


def spread(ranked, asked):
    """Take turns between (company, quarter) pairs, asked quarters before nearby ones."""
    turn, keyed = {}, []
    for place, item in enumerate(ranked):
        pair = (item["ticker"], item["period"])
        turn[pair] = turn.get(pair, 0) + 1
        keyed.append((item["period"] not in asked, turn[pair], place, item))
    return [k[-1] for k in sorted(keyed, key=lambda k: k[:3])]


def fill(items, budget):
    chosen, used = [], 0
    for item in items:
        cost = tokens(item["text"])
        if used + cost > budget:
            break
        chosen.append(item)
        used += cost
    return chosen


async def retrieve(arm, question, split, budget, store=None):
    """The excerpts an arm puts in front of the model; None means the company is not in the filings."""
    if arm == "hybrid":
        figures = await retrieve("graph", question, split, budget // 2, store)
        if figures is None:
            return None
        left = budget - sum(tokens(x["text"]) for x in figures)
        return figures + await retrieve("filtered", question, split, left, store)
    if arm in ("vector", "facts"):
        items, index = chunk_index(split) if arm == "vector" else fact_index(split)
        order = index.rank(question, lexical=arm == "facts")
        return fill([items[i] for i in order[:400]], budget)
    query = parse.parse(question, max(c.period for c in calls(split)))
    if not query.tickers:
        return None
    wanted = set(query.periods) | set(parse.nearby(query.periods, max(c.period for c in calls(split))))
    if arm == "filtered":
        items, index = chunk_index(split)
        keep = [i for i, x in enumerate(items) if x["ticker"] in query.tickers and x["period"] in wanted]
        ranked = [items[i] for i in index.rank(question, keep)]
    else:
        items = grouped([f for t in query.tickers for f in await graph.walk(store, t, wanted)])
        ranked = [items[i] for i in Index([i["text"] for i in items]).rank(question)] if items else []
    return fill(spread(ranked, set(query.periods)), budget)


async def answer(arm, question, split="base", budget=2000, store=None, model_optional=False):
    """model_optional: the app shows the excerpts when no model can be reached; the benchmark must fail instead."""
    start = time.perf_counter()
    chosen = await retrieve(arm, question, split, budget, store)
    retrieval = time.perf_counter() - start
    if not chosen:
        return {"answer": "unanswerable", "sources": [], "seconds": round(retrieval, 3),
                "prompt_tokens": 0, "output_tokens": 0}
    chosen = sorted(chosen, key=lambda x: (x["ticker"], x["period"]))
    failed = ""
    try:
        reply = llm.chat(SYSTEM, "Excerpts:\n" + "\n".join(x["text"] for x in chosen) + f"\n\nQuestion: {question}")
    except (OSError, KeyError) as error:
        if not model_optional:
            raise
        body = error.read()[:200].decode("utf-8", "replace") if hasattr(error, "read") else ""
        failed = f"{type(error).__name__} {getattr(error, 'code', '')} {body or error}".strip()[:300]
        print("model call failed:", failed, flush=True)
        reply = {"text": "", "prompt_tokens": 0, "output_tokens": 0, "seconds": 0}
    return {"answer": reply["text"].strip(), "sources": chosen, "seconds": round(retrieval + reply["seconds"], 3),
            "prompt_tokens": reply["prompt_tokens"], "output_tokens": reply["output_tokens"],
            **({"model_error": failed} if failed else {})}
