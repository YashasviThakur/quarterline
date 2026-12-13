"""Download the official ECT-QA corpus and specific questions into data/ (not committed)."""
import pathlib
import urllib.request

BASE = "https://raw.githubusercontent.com/hanjiale/Temporal-GraphRAG/main/ect-qa/"
FILES = ["corpus/base.jsonl.gz", "corpus/new.jsonl.gz",
         "questions/local_base.jsonl", "questions/local_new.jsonl"]
ROOT = pathlib.Path(__file__).resolve().parents[1] / "data"

for name in FILES:
    target = ROOT / name
    if target.exists():
        continue
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    urllib.request.urlretrieve(BASE + name, part)
    part.replace(target)
    print("got", name)
