"""Evidence retrieval on FinMultiHopQA (10-K filings): does walking the graph find the passages an answer needs?

    python -m benchmark.multihop extract          names in every passage, one model call each (cached)
    python -m benchmark.multihop build            write the graph to HydraDB
    python -m benchmark.multihop eval --split dev|test

Graph:  Company -FILED {year}-> Passage -MENTIONS-> Name
The graph arm is filtered search plus two walks: from names the question spells out to the passages that
mention them, and from the best passages through a shared name to others.
The score is code: which of the question's evidence passages are in the top k. No answering model, no judge.
"""
import argparse
import asyncio
import collections
import json
import math
import random
import re

from selfgraph import HydraDBStore, SelfGraph
from selfgraph.models import Extraction

from quarterline import graph, llm
from quarterline.data import ROOT
from quarterline.rank import Index

DATA = ROOT / "data" / "multihop"
ARMS = ("vector", "hybrid", "filtered", "graph")
PIECE = 300  # words; long passages are embedded in pieces so no arm loses their second half
SEEDS, WALK, LINK = 5, 0.25, 0.5  # chosen on the 150 dev questions, then frozen
TICKERS = re.compile(r"\b(BKNG|EMR|GOOGL?|HON|MMM|MS|NEE|NEER|FPL|SO|SCS)\b")  # case matters: "so" is a word
ALSO = {"GOOG": "GOOGL", "NEER": "NEE", "FPL": "NEE", "SCS": "SO"}
ALIASES = {
    "BKNG": r"\bbooking\b|priceline|kayak|agoda|opentable", "EMR": r"\bemerson\b", "GOOGL": r"\bgoogle|\balphabet\b|youtube|waymo",
    "HON": r"\bhoneywell\b", "MMM": r"\b3M\b", "MS": r"morgan stanley", "NEE": r"nextera|florida power",
    "SO": r"southern company|southern co\b|southern power|georgia power|alabama power|mississippi power",
}
NAMES = """You list the named things in one passage from a company's annual report.
Write one name per line, exactly as written in the passage, nothing else.
Include subsidiaries, plants, projects, products, programs, business segments, partners, regulators, laws, cases,
and defined accounting items. Leave out dates, amounts, and the words "company" and "registrant"."""


def load(name):
    return [json.loads(line) for line in (DATA / f"{name}.jsonl").open(encoding="utf-8")]


def year(passage):
    return int(re.search(r"(20\d\d)", passage["file"]).group(1))


def names_in(passage):
    reply = llm.chat(NAMES, passage["text"][:12000], max_tokens=500, context=8192, model=llm.EXTRACT_MODEL)["text"]
    flat = " ".join(passage["text"].split()).lower()
    found = {}
    for line in reply.splitlines():
        name = " ".join(line.strip(" -*`•|.\t").split())
        if 3 <= len(name) <= 80 and name.lower() in flat and re.search("[A-Za-z]", name):
            found.setdefault(re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-"), name)
    return found


class PassageExtractor:
    async def extract(self, document):
        m = document.metadata
        company, passage = "company:" + m["company"].lower(), "passage:" + m["key"]
        entities = {company: {"id": company, "type": "Company", "name": m["company"]},
                    passage: {"id": passage, "type": "Passage", "name": m["key"]}}
        relations = [{"id": "relation:filed-" + m["key"], "from_entity": company, "type": "FILED", "to_entity": passage,
                      "properties": {"year": m["year"]}}]
        for slug, name in names_in({"text": document.text}).items():
            node = "name:" + slug
            entities.setdefault(node, {"id": node, "type": "Name", "name": name})
            relations.append({"id": f"relation:{m['key']}:{slug}", "from_entity": passage, "type": "MENTIONS",
                              "to_entity": node})
        return Extraction.model_validate({"entities": list(entities.values()), "relations": relations})


def connect():
    return SelfGraph(HydraDBStore(graph.URI, auth=("neo4j", graph.TOKEN)), extractor=PassageExtractor(),
                     level="light", namespace="multihop")


async def build():
    passages = load("passages")
    async with connect() as store:
        for n, p in enumerate(passages, 1):
            await store.insert.text(p["text"].strip() or p["id"], source_id=p["id"],  # some chunks are empty in the file
                                    metadata={"key": p["id"], "company": p["company"], "year": year(p)})
            if n % 100 == 0:
                print(f"{n}/{len(passages)}", flush=True)


class Slice:
    """The passages and the indexes every arm shares."""

    def __init__(self):
        self.passages = load("passages")
        pieces, self.owner = [], []
        for i, p in enumerate(self.passages):
            words = p["text"].split()
            for start in range(0, len(words), PIECE):
                pieces.append(f'{p["company"]} {year(p)} annual report: ' + " ".join(words[start:start + PIECE]))
                self.owner.append(i)
        self.index = Index(pieces)
        self.position = {p["id"].lower(): i for i, p in enumerate(self.passages)}  # SelfGraph lowercases ids

    def rank(self, question, lexical=True, keep=None):
        """Passage positions, best first: a passage scores as its best piece."""
        allowed = None if keep is None else [j for j, i in enumerate(self.owner) if i in keep]
        order = self.index.rank(question, allowed, lexical=lexical)
        return list(dict.fromkeys(self.owner[j] for j in order))

    def scope(self, question):
        """Passages of the companies and years the question names; everything when it names neither."""
        companies = {c for c, pattern in ALIASES.items() if re.search(pattern, question, re.IGNORECASE)}
        companies |= {ALSO.get(t, t) for t in TICKERS.findall(question)}
        years = {int(y) for y in re.findall(r"\b(202[0-9])\b", question)}
        keep = {i for i, p in enumerate(self.passages) if not companies or p["company"] in companies}
        dated = {i for i in keep if year(self.passages[i]) in years}
        return dated or keep


class Walk:
    """Names and passages read from HydraDB, remembered for the run."""

    def __init__(self, store):
        self.store, self.out, self.into, self.index = store, {}, {}, None

    async def names(self, key):
        if key not in self.out:
            near = await self.store.neighbors("passage:" + key, direction="out", types=["MENTIONS"], limit=500)
            self.out[key] = [n.entity.id for n in near.neighbors]
        return self.out[key]

    async def mentioning(self, name):
        if name not in self.into:
            near = await self.store.neighbors(name, direction="in", types=["MENTIONS"], limit=500)
            self.into[name] = [n.entity.id.removeprefix("passage:") for n in near.neighbors]
        return self.into[name]

    async def said(self, question, passages):
        """Names in the graph that the question spells out, leaving out short and very common ones."""
        if self.index is None:
            self.index = collections.defaultdict(set)
            for p in passages:
                for name in await self.names(p["id"]):
                    self.index[name].add(p["id"])
        flat = " " + " ".join(re.findall(r"[a-z0-9]+", question.lower())) + " "
        return {n: keys for n, keys in self.index.items()
                if len(n) >= 9 and len(keys) <= 60 and f' {n.removeprefix("name:").replace("-", " ")} ' in flat}


def boost(ranked, reach, weight):
    """Add what the graph reached (scaled to 1) to the text ranking."""
    best = max(reach.values(), default=1)
    score = {i: 1 / (10 + place) for place, i in enumerate(ranked)}
    for i, r in reach.items():
        score[i] = score.get(i, 0) + weight * r / best / 10
    return sorted(score, key=lambda i: -score[i])


async def linked(walk, data, question, ranked, keep):
    """Question -> Name -> Passage: passages that mention a name the question spells out, rare names counting more."""
    reach = collections.defaultdict(float)
    for keys in (await walk.said(question, data.passages)).values():
        for key in keys:
            if data.position[key.lower()] in keep:
                reach[data.position[key.lower()]] += math.log(61 / len(keys))
    # one common name is weak evidence: the full weight needs a score of 3 or more
    return boost(ranked, reach, LINK * min(max(reach.values(), default=1) / 3, 1))


async def walked(walk, data, question, ranked, keep):
    """Passages one step from the best hits through a shared name, rare names counting more.

    A name the question itself says counts double. The walk adds to the ranking; it never leaves the scope.
    """
    said = question.lower()
    reach = collections.defaultdict(float)
    for place, i in enumerate(ranked[:SEEDS]):
        for name in await walk.names(data.passages[i]["id"]):
            others = await walk.mentioning(name)
            if not 1 < len(others) <= 40:
                continue
            strength = math.log(41 / len(others)) / (1 + place)
            if name.removeprefix("name:").replace("-", " ") in said:
                strength *= 2
            for other in others:
                j = data.position[other.lower()]
                if j != i and j in keep:
                    reach[j] += strength
    return boost(ranked, reach, WALK)


async def retrieve(arm, question, data, walk):
    if arm == "vector":
        return data.rank(question, lexical=False)
    if arm == "hybrid":
        return data.rank(question)
    keep = data.scope(question)
    ranked = data.rank(question, keep=keep)
    if arm == "filtered":
        return ranked
    return await walked(walk, data, question, await linked(walk, data, question, ranked, keep), keep)

def measure(ranked, gold, data):
    out = {}
    for k in (5, 10, 20):
        top = {data.passages[i]["id"] for i in ranked[:k]}
        out[f"recall@{k}"] = len(top & set(gold)) / len(gold)
        out[f"all@{k}"] = float(set(gold) <= top)
    return out


def interval(values, seed=0, rounds=10000):
    import numpy as np
    values = np.asarray(values, float)
    picks = np.random.default_rng(seed).integers(0, len(values), (rounds, len(values)))
    low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    return values.mean(), low, high


async def evaluate(args):
    data = Slice()
    ids = set(json.loads((ROOT / "benchmark" / "multihop_ids.json").read_text())[f"{args.split}_ids"])
    questions = [q for q in load("questions") if q["id"] in ids]
    if args.limit:
        questions = random.Random(0).sample(questions, args.limit)
    out = ROOT / "benchmark" / "results" / f"multihop-{args.split}.jsonl"
    rows = []
    async with connect() as store:
        walk = Walk(store)
        for n, q in enumerate(questions, 1):
            for arm in args.arms:
                ranked = await retrieve(arm, q["question"], data, walk)
                rows.append({"id": q["id"], "arm": arm, "top": [data.passages[i]["id"] for i in ranked[:20]],
                             "gold": q["gold"], **measure(ranked, q["gold"], data)})
            if n % 100 == 0:
                print(f"{n}/{len(questions)}", flush=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    keys = ["recall@5", "recall@10", "recall@20", "all@10"]
    table = [f"FinMultiHopQA slice, {args.split}: {len(questions)} questions, {len(data.passages)} passages, "
             f"seeds {SEEDS}, walk {WALK}, link {LINK}", "",
             "| arm | " + " | ".join(keys) + " |", "| --- |" + " --- |" * len(keys)]
    by_arm = {a: [r for r in rows if r["arm"] == a] for a in args.arms}
    for arm, got in by_arm.items():
        cells = []
        for key in keys:
            mean, low, high = interval([r[key] for r in got])
            cells.append(f"{mean:.3f} ({low:.3f}-{high:.3f})")
        table.append(f"| {arm} | " + " | ".join(cells) + " |")
    if "graph" in by_arm:
        for arm in args.arms:
            if arm != "graph":
                mean, low, high = interval([g["recall@10"] - o["recall@10"] for g, o in zip(by_arm["graph"], by_arm[arm])])
                table.append(f"\ngraph minus {arm}, recall@10: {mean:+.3f} ({low:+.3f} to {high:+.3f})")
    out.with_suffix(".md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print("\n".join(table))


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("step", choices=["extract", "build", "eval"])
    args.add_argument("--split", default="dev", choices=["dev", "test"])
    args.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    args.add_argument("--limit", type=int)
    args = args.parse_args()
    if args.step == "extract":
        passages = load("passages")
        for n, p in enumerate(passages, 1):
            names_in(p)
            if n % 50 == 0:
                print(f"{n}/{len(passages)}", flush=True)
    else:
        asyncio.run(build() if args.step == "build" else evaluate(args))
