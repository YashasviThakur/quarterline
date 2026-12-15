"""A frozen slice of FinMultiHopQA (10-K filings): python -m benchmark.multihop_data [test.parquet]

The dataset ships one file, its `test` split (15,600 questions), and no train split. The slice is chosen
before any system runs: 8 companies drawn with a fixed seed, every question whose evidence lies entirely in
their filings. A seeded 150 of those questions are the tuning set; the rest are scored once.
Needs pyarrow. Writes data/multihop/{passages,questions}.jsonl and benchmark/multihop_ids.json.
"""
import collections
import hashlib
import json
import random
import sys
import urllib.request

from quarterline.data import ROOT

SEED, COMPANIES, DEV = 20261215, 8, 150
URL = "https://huggingface.co/datasets/domyn/FinMultiHopQA/resolve/main/data/test-00000-of-00001.parquet"


def download():
    target = ROOT / "data" / "multihop" / "test.parquet"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        part.replace(target)
    return target


def main(source):
    import pyarrow.parquet as pq
    rows = pq.read_table(source, columns=["id", "question", "answer", "hop_count", "hops"]).to_pylist()
    company = lambda hop: hop["source_file"].split("_")[0]
    everyone = sorted({company(h) for r in rows for h in r["hops"]})
    chosen = sorted(random.Random(SEED).sample(everyone, COMPANIES))
    passages, questions = {}, []
    for row in rows:
        gold = []
        for hop in row["hops"]:
            if company(hop) not in chosen:
                continue
            key = f'{hop["source_file"]}|{hop["page_id"]}|{hop["chunk_id"]}'
            passages[key] = {"id": key, "company": company(hop), "file": hop["source_file"], "text": hop["chunk_text"]}
            gold.append(key)
        if len(gold) == len(row["hops"]):
            questions.append({"id": row["id"], "question": row["question"], "answer": row["answer"],
                              "gold": sorted(set(gold))})
    questions.sort(key=lambda q: q["id"])
    dev = {q["id"] for q in random.Random(SEED).sample(questions, DEV)}
    out = ROOT / "data" / "multihop"
    out.mkdir(parents=True, exist_ok=True)
    for name, items in (("passages", sorted(passages.values(), key=lambda p: p["id"])), ("questions", questions)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
    manifest = {"seed": SEED, "companies": chosen, "passages": len(passages), "questions": len(questions),
                "source_sha256": hashlib.sha256(open(source, "rb").read()).hexdigest(),
                "dev_ids": sorted(dev), "test_ids": sorted(q["id"] for q in questions if q["id"] not in dev)}
    (ROOT / "benchmark" / "multihop_ids.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    hops = collections.Counter(len(q["gold"]) for q in questions)
    print({k: v for k, v in manifest.items() if not k.endswith("_ids")}, "| test", len(manifest["test_ids"]),
          "| gold per question", dict(hops), "| companies in file", len(everyone))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else download())
