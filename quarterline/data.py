"""The ECT-QA corpus: transcripts, chunks, figure sentences and questions."""
import functools
import gzip
import json
import os
import pathlib
import re
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
if (ROOT / ".env").exists():  # machine-specific paths, such as a cache on a faster disk
    for _line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        _key, _sep, _value = _line.partition("=")
        if _sep:
            os.environ.setdefault(_key.strip(), _value.strip())

FIGURE = re.compile(
    r"\$\s?\d|\d[\d,.]*\s?(%|percent|million|billion|thousand|basis points|bps|cents|barrels|stores)"
    r"|\bper (share|barrel|unit)\b|\b\d+\.\d+\b", re.I)


@dataclass(frozen=True)
class Call:
    ticker: str
    company: str
    sector: str
    year: int
    q: int
    url: str
    text: str

    @property
    def period(self):
        return period(self.year, self.q)

    @property
    def key(self):
        return f"{self.ticker.split()[0].lower()}-{self.year}q{self.q}"

    @property
    def label(self):
        return f"{self.company}, {self.year} Q{self.q}"


def period(year, q):
    """Quarters as consecutive integers, so ranges and "after" are arithmetic."""
    return int(year) * 4 + int(str(q).lstrip("qQ")) - 1


def _lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@functools.cache
def calls(split="base"):
    """Transcripts indexed for a split: base is 2020-2023, new adds 2024."""
    rows = _lines(DATA / "corpus" / "base.jsonl.gz")
    if split == "new":
        rows += _lines(DATA / "corpus" / "new.jsonl.gz")
    return tuple(sorted(
        (Call(r["stock_code"], r["company_name"], r["sector"], int(r["year"]),
              int(r["quarter"].lstrip("qQ")), r["URL"], r["cleaned_content"]) for r in rows),
        key=lambda c: (c.ticker, c.period)))


def questions(split="base"):
    return _lines(DATA / "questions" / f"local_{split}.jsonl")


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z$\"'0-9])|\n+", text) if s.strip()]


def figure_sentences(text):
    return [s for s in sentences(text) if FIGURE.search(s) and len(s) < 1500]


def chunks(call, size=220, overlap=30):
    words = call.text.split()
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), size - overlap)]


def tokens(text):
    """Rough token count, used only to fill a budget; reported counts come from the model."""
    # the model reads every digit and punctuation mark as its own token, so words alone undercount figure tables
    return int(len(re.findall(r"\d|[A-Za-z]+|[^\sA-Za-z\d]", text)) * 1.1) + 1
